//! Phase 14 (Sub-Issue #94), Phase 16, & Phase 21 (Sub-Issue #163):
//! Zero-allocation C-ABI / FFI bridge for real LLM decoders.
//!
//! Exposes `extern "C"` handles and sampling-loop functions for `llama.cpp`, `vLLM`,
//! and `Babelea-Minidora`:
//! - [`babelea_draft_propose`]: sub-microsecond model-free speculative continuation draft
//!   tree builder backed by [`crate::serialize::draft_tree`].
//! - [`babelea_mtp_graft_propose`]: zero-allocation two-stage MTP × Babelea lookahead
//!   tree-grafting proposer emitting topologically ordered draft nodes plus split
//!   128-bit `(lo, hi)` causal tree-attention ancestor masks.
//! - [`babelea_dfa_vocab_mask`]: 25,000-byte (`3,125 x u64`) allowed-vocabulary bitmask
//!   DFA backed by [`crate::serialize::dfa_mask`].
//!
//! All FFI entry points enforce strict fail-closed null-pointer, zero-length, and
//! buffer-capacity checks, write directly into caller-owned fixed buffers without
//! heap allocation on the hot path, and wrap execution in [`std::panic::catch_unwind`]
//! so no Rust panic can ever unwind across the C ABI boundary.

use crate::fact::{TokenBlock, TokenId};
use crate::serialize::dfa_mask::{
    DfaState, GroundedDecodingDfa, GroundedSpanInput, VocabBitmask200k, VOCAB_200K_BYTES,
    VOCAB_200K_SIZE, VOCAB_200K_WORDS,
};
use crate::serialize::draft_tree::{
    build_continuation_draft_tree_into, build_projected_continuation_draft_tree_into,
    ContinuationDraftTree, DraftTreeArena, DraftTreeConfig, ModalityProjectionRule,
    ModalityVocabProjection, MAX_DRAFT_BRANCH, MAX_DRAFT_DEPTH, MAX_PROJECTION_RULES,
    MAX_SUFFIX_TOKENS, MAX_TREE_NODES, MIN_SUFFIX_TOKENS,
};
use crate::tokenizer::{
    O200kTokenizer, PluggableBpeTokenizer, Tokenizer, CL100K_DELIMITER, O200K_DELIMITER,
};
use std::borrow::Cow;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::OnceLock;

/// Operation succeeded.
pub const BABELEA_OK: i32 = 0;
/// A required pointer argument was null.
pub const BABELEA_ERR_NULL_PTR: i32 = -1;
/// A required length or capacity argument was zero or invalid.
pub const BABELEA_ERR_INVALID_LEN: i32 = -2;
/// Caller-provided output buffer is too small for the result (fail-closed, zero partial writes).
pub const BABELEA_ERR_BUFFER_TOO_SMALL: i32 = -3;
/// Invalid [`DfaState`] discriminant passed across FFI.
pub const BABELEA_ERR_INVALID_STATE: i32 = -4;
/// Invalid UTF-8 byte sequence in span metadata.
pub const BABELEA_ERR_INVALID_UTF8: i32 = -5;
/// Internal arena or handle capacity limit exceeded.
pub const BABELEA_ERR_CAPACITY_EXCEEDED: i32 = -6;
/// An unexpected panic was caught at the FFI boundary.
pub const BABELEA_ERR_INTERNAL_PANIC: i32 = -7;
/// A token ID was unmapped by the active [`BabeleaProjectionHandle`] (fail-closed).
pub const BABELEA_ERR_UNMAPPED_TOKEN: i32 = -8;

/// Maximum number of contiguous modality projection rules per [`BabeleaProjectionHandle`].
pub const BABELEA_MAX_PROJECTION_RULES: usize = MAX_PROJECTION_RULES;

/// Number of `u64` words in a 200k vocabulary bitmask (`3125`).
pub const BABELEA_VOCAB_200K_WORDS: usize = VOCAB_200K_WORDS;
/// Vocabulary size covered by the bitmask (`200,000`).
pub const BABELEA_VOCAB_200K_SIZE: usize = VOCAB_200K_SIZE;
/// Byte size of the 200k vocabulary bitmask (`25,000`).
pub const BABELEA_VOCAB_200K_BYTES: usize = VOCAB_200K_BYTES;
/// Maximum number of nodes emitted in a single continuation draft tree (`128`).
pub const BABELEA_MAX_TREE_NODES: usize = MAX_TREE_NODES;

/// Maximum number of lookahead tokens per [`BabeleaMtpBranch`] (`4`).
pub const BABELEA_MTP_BRANCH_MAX_TOKENS: usize = 4;
/// Fixed stack capacity of prioritized MTP branches considered per graft call (`32`).
pub const BABELEA_MAX_MTP_BRANCHES: usize = 32;
/// Sentinel `source_fact_ord` assigned to draft nodes proposed solely by an MTP branch (`0xFFFF`).
pub const BABELEA_MTP_SOURCE_FACT_ORD: u16 = u16::MAX;

/// Draft node origin tag: direct suffix match in [`DraftTreeArena`].
pub const GRAFT_NODE_ORIGIN_ARENA: u8 = 0;
/// Draft node origin tag: Multi-Token Prediction (MTP) lookahead branch seed.
pub const GRAFT_NODE_ORIGIN_MTP: u8 = 1;
/// Draft node origin tag: evidence arena continuation grafted onto an MTP lookahead tip.
pub const GRAFT_NODE_ORIGIN_GRAFTED: u8 = 2;

/// DFA state: unconstrained prose outside factual slots.
pub const BABELEA_DFA_FREE_PROSE: u32 = 0;
/// DFA state: constrained span citation tag slot (`#s0`, `[#s1]`, ...).
pub const BABELEA_DFA_SPAN_TAG_CITATION: u32 = 1;
/// DFA state: verbatim evidence quote slot.
pub const BABELEA_DFA_VERBATIM_QUOTE: u32 = 2;
/// DFA state: grounded numeric, unit, date, or technical identifier slot.
pub const BABELEA_DFA_GROUNDED_NUMERIC_OR_IDENTIFIER: u32 = 3;

/// Tokenizer profile for [`babelea_dfa_handle_new_bounded`]: OpenAI `o200k_base`
/// (delimiter `199_999`; requires `decoder_vocab_size >= 200_000`).
pub const BABELEA_TOKENIZER_O200K: u32 = 0;
/// Tokenizer profile for [`babelea_dfa_handle_new_bounded`]: OpenAI `cl100k_base`
/// (delimiter `100_257`; requires `100_258 <= decoder_vocab_size <= 199_999`).
pub const BABELEA_TOKENIZER_CL100K: u32 = 1;

/// C-ABI configuration for [`babelea_draft_propose`] and [`babelea_mtp_graft_propose`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BabeleaDraftConfig {
    /// Minimum suffix length (`2..=8`).
    pub min_suffix_len: u32,
    /// Maximum suffix length (`min_suffix_len..=8`).
    pub max_suffix_len: u32,
    /// Maximum continuation depth (`1..=16`).
    pub max_depth: u32,
    /// Maximum branching factor per node (`1..=4`).
    pub max_branch: u32,
    /// Maximum total nodes emitted (`1..=128`).
    pub max_nodes: u32,
}

impl Default for BabeleaDraftConfig {
    fn default() -> Self {
        let d = DraftTreeConfig::default();
        Self {
            min_suffix_len: d.min_suffix_len as u32,
            max_suffix_len: d.max_suffix_len as u32,
            max_depth: d.max_depth as u32,
            max_branch: d.max_branch as u32,
            max_nodes: d.max_nodes as u32,
        }
    }
}

impl From<BabeleaDraftConfig> for DraftTreeConfig {
    #[inline]
    fn from(c: BabeleaDraftConfig) -> Self {
        DraftTreeConfig::default()
            .with_suffix_window(c.min_suffix_len as usize, c.max_suffix_len as usize)
            .with_max_depth(c.max_depth as usize)
            .with_max_branch(c.max_branch as usize)
            .with_max_nodes(c.max_nodes as usize)
    }
}

/// C-ABI representation of one candidate draft continuation tree node.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BabeleaDraftNode {
    /// Candidate BPE token ID.
    pub token: u32,
    /// Parent index in the output array, or `-1` for depth-1 root children.
    pub parent: i16,
    /// 1-based continuation depth (`1..=16`).
    pub depth: u8,
    /// Reserved alignment padding (always `0`).
    pub reserved: u8,
    /// Number of matching evidence occurrences supporting this prefix path.
    pub support_count: u16,
    /// 0-based ordinal of the primary supporting evidence fact (or [`BABELEA_MTP_SOURCE_FACT_ORD`]).
    pub source_fact_ord: u16,
}

/// C-ABI representation of one Multi-Token Prediction (MTP) lookahead branch (`1..=4` tokens)
/// passed to [`babelea_mtp_graft_propose`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BabeleaMtpBranch {
    /// Candidate lookahead BPE token IDs (`tokens[0..len]`).
    pub tokens: [u32; BABELEA_MTP_BRANCH_MAX_TOKENS],
    /// Number of active tokens in `tokens` (`1..=4`).
    pub len: u8,
    /// Reserved alignment byte (conventionally `0`).
    pub reserved: u8,
    /// Unsigned fixed-point (`Q8.8`) confidence score from the MTP head (higher = higher priority).
    pub score_q8: u16,
}

impl BabeleaMtpBranch {
    /// Build a validated [`BabeleaMtpBranch`] from a `1..=4` token slice and `Q8.8` score.
    #[inline]
    pub fn from_slice(tokens: &[u32], score_q8: u16) -> Option<Self> {
        if tokens.is_empty() || tokens.len() > BABELEA_MTP_BRANCH_MAX_TOKENS {
            return None;
        }
        let mut arr = [0u32; BABELEA_MTP_BRANCH_MAX_TOKENS];
        arr[..tokens.len()].copy_from_slice(tokens);
        Some(Self {
            tokens: arr,
            len: tokens.len() as u8,
            reserved: 0,
            score_q8,
        })
    }

    /// Return the active token slice (`1..=4` tokens), or `None` if `len` is invalid (`0` or `> 4`).
    #[inline]
    pub fn active_tokens(&self) -> Option<&[u32]> {
        let l = self.len as usize;
        if l == 0 || l > BABELEA_MTP_BRANCH_MAX_TOKENS {
            None
        } else {
            Some(&self.tokens[..l])
        }
    }
}

/// Stack-resident result of two-stage MTP × Babelea lookahead tree grafting (`0` heap allocations).
#[derive(Clone, Debug)]
pub struct GraftedDraftTree {
    nodes: [BabeleaDraftNode; BABELEA_MAX_TREE_NODES],
    causal_mask_lo: [u64; BABELEA_MAX_TREE_NODES],
    causal_mask_hi: [u64; BABELEA_MAX_TREE_NODES],
    origins: [u8; BABELEA_MAX_TREE_NODES],
    len: u16,
    arena_matched_suffix_len: u8,
    max_depth_reached: u8,
    mtp_seed_nodes: u16,
    grafted_lookahead_nodes: u16,
}

impl Default for GraftedDraftTree {
    fn default() -> Self {
        Self::empty()
    }
}

impl GraftedDraftTree {
    /// Construct an empty stack-resident grafted draft tree with zero heap allocations.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            nodes: [BabeleaDraftNode {
                token: 0,
                parent: -1,
                depth: 0,
                reserved: 0,
                support_count: 0,
                source_fact_ord: 0,
            }; BABELEA_MAX_TREE_NODES],
            causal_mask_lo: [0u64; BABELEA_MAX_TREE_NODES],
            causal_mask_hi: [0u64; BABELEA_MAX_TREE_NODES],
            origins: [GRAFT_NODE_ORIGIN_ARENA; BABELEA_MAX_TREE_NODES],
            len: 0,
            arena_matched_suffix_len: 0,
            max_depth_reached: 0,
            mtp_seed_nodes: 0,
            grafted_lookahead_nodes: 0,
        }
    }

    /// Reset the tree in O(1) time without zeroing unused capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
        self.arena_matched_suffix_len = 0;
        self.max_depth_reached = 0;
        self.mtp_seed_nodes = 0;
        self.grafted_lookahead_nodes = 0;
    }

    /// Number of active nodes in the grafted tree (`0..=128`).
    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    /// True if zero draft nodes were emitted.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Active slice of topologically ordered [`BabeleaDraftNode`] entries.
    #[inline]
    pub fn nodes(&self) -> &[BabeleaDraftNode] {
        &self.nodes[..self.len as usize]
    }

    /// Low 64-bit words (`nodes 0..63`) of each active node's 128-bit causal ancestor mask.
    #[inline]
    pub fn causal_mask_lo(&self) -> &[u64] {
        &self.causal_mask_lo[..self.len as usize]
    }

    /// High 64-bit words (`nodes 64..127`) of each active node's 128-bit causal ancestor mask.
    #[inline]
    pub fn causal_mask_hi(&self) -> &[u64] {
        &self.causal_mask_hi[..self.len as usize]
    }

    /// Combined 128-bit causal ancestor bitmask for `node_idx` (`0` if out of bounds).
    #[inline]
    pub fn causal_mask_u128(&self, node_idx: usize) -> u128 {
        if node_idx >= self.len() {
            return 0;
        }
        (self.causal_mask_lo[node_idx] as u128) | ((self.causal_mask_hi[node_idx] as u128) << 64)
    }

    /// Per-node origin tags ([`GRAFT_NODE_ORIGIN_ARENA`], [`GRAFT_NODE_ORIGIN_MTP`],
    /// [`GRAFT_NODE_ORIGIN_GRAFTED`]).
    #[inline]
    pub fn origins(&self) -> &[u8] {
        &self.origins[..self.len as usize]
    }

    /// Longest suffix length (`2..=8`, or `0`) matched in [`DraftTreeArena`] (direct or lookahead).
    #[inline]
    pub fn arena_matched_suffix_len(&self) -> usize {
        self.arena_matched_suffix_len as usize
    }

    /// Maximum 1-based depth reached across all active nodes.
    #[inline]
    pub fn max_depth_reached(&self) -> usize {
        self.max_depth_reached as usize
    }

    /// Count of nodes newly introduced directly by MTP lookahead seeds.
    #[inline]
    pub fn mtp_seed_nodes(&self) -> usize {
        self.mtp_seed_nodes as usize
    }

    /// Count of nodes newly grafted onto MTP lookahead tips from [`DraftTreeArena`].
    #[inline]
    pub fn grafted_lookahead_nodes(&self) -> usize {
        self.grafted_lookahead_nodes as usize
    }
}

struct GraftTreeBuilder<'a> {
    out: &'a mut GraftedDraftTree,
    first_child: [i16; BABELEA_MAX_TREE_NODES + 1],
    next_sibling: [i16; BABELEA_MAX_TREE_NODES],
    child_count: [u8; BABELEA_MAX_TREE_NODES + 1],
    max_depth: usize,
    max_branch: usize,
    max_nodes: usize,
}

impl<'a> GraftTreeBuilder<'a> {
    #[inline]
    fn new(
        out: &'a mut GraftedDraftTree,
        max_depth: usize,
        max_branch: usize,
        max_nodes: usize,
    ) -> Self {
        out.clear();
        Self {
            out,
            first_child: [-1i16; BABELEA_MAX_TREE_NODES + 1],
            next_sibling: [-1i16; BABELEA_MAX_TREE_NODES],
            child_count: [0u8; BABELEA_MAX_TREE_NODES + 1],
            max_depth,
            max_branch,
            max_nodes,
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn insert_or_merge_child(
        &mut self,
        parent: i16,
        token: u32,
        depth: u8,
        support_add: u16,
        source_fact_ord: u16,
        origin: u8,
        root_branch_limit: usize,
    ) -> Option<usize> {
        if (depth as usize) == 0 || (depth as usize) > self.max_depth {
            return None;
        }
        let p_slot = if parent < 0 {
            BABELEA_MAX_TREE_NODES
        } else {
            let pu = parent as usize;
            if pu >= self.out.len() {
                return None;
            }
            pu
        };

        let mut ci = self.first_child[p_slot];
        while ci >= 0 {
            let idx = ci as usize;
            if self.out.nodes[idx].token == token {
                self.out.nodes[idx].support_count = self.out.nodes[idx]
                    .support_count
                    .saturating_add(support_add.max(1));
                if self.out.nodes[idx].source_fact_ord == BABELEA_MTP_SOURCE_FACT_ORD
                    && source_fact_ord != BABELEA_MTP_SOURCE_FACT_ORD
                {
                    self.out.nodes[idx].source_fact_ord = source_fact_ord;
                }
                return Some(idx);
            }
            ci = self.next_sibling[idx];
        }

        let effective_branch_cap = if parent < 0 {
            root_branch_limit.min(self.max_branch)
        } else {
            self.max_branch
        };
        if (self.child_count[p_slot] as usize) >= effective_branch_cap
            || self.out.len() >= self.max_nodes
        {
            return None;
        }

        let idx = self.out.len();
        self.out.nodes[idx] = BabeleaDraftNode {
            token,
            parent,
            depth,
            reserved: 0,
            support_count: support_add.max(1),
            source_fact_ord,
        };
        let (mut lo, mut hi) = if parent < 0 {
            (0u64, 0u64)
        } else {
            let pu = parent as usize;
            (self.out.causal_mask_lo[pu], self.out.causal_mask_hi[pu])
        };
        if idx < 64 {
            lo |= 1u64 << idx;
        } else {
            hi |= 1u64 << (idx - 64);
        }
        self.out.causal_mask_lo[idx] = lo;
        self.out.causal_mask_hi[idx] = hi;
        self.out.origins[idx] = origin;

        if self.first_child[p_slot] < 0 {
            self.first_child[p_slot] = idx as i16;
        } else {
            let mut tail = self.first_child[p_slot] as usize;
            while self.next_sibling[tail] >= 0 {
                tail = self.next_sibling[tail] as usize;
            }
            self.next_sibling[tail] = idx as i16;
        }
        self.child_count[p_slot] += 1;
        self.out.len += 1;
        if depth > self.out.max_depth_reached {
            self.out.max_depth_reached = depth;
        }
        match origin {
            GRAFT_NODE_ORIGIN_MTP => {
                self.out.mtp_seed_nodes = self.out.mtp_seed_nodes.saturating_add(1);
            }
            GRAFT_NODE_ORIGIN_GRAFTED => {
                self.out.grafted_lookahead_nodes =
                    self.out.grafted_lookahead_nodes.saturating_add(1);
            }
            _ => {}
        }
        Some(idx)
    }
}

/// Lossless greedy tree-verification oracle over a slice of [`BabeleaDraftNode`] entries:
/// walks from `parent = -1` matching `oracle_continuation` step-by-step and returns the
/// number of consecutively accepted draft tokens.
pub fn verify_greedy_grafted_continuation(
    nodes: &[BabeleaDraftNode],
    oracle_continuation: &[TokenId],
) -> usize {
    if nodes.is_empty() || oracle_continuation.is_empty() {
        return 0;
    }
    let mut cur_parent: i16 = -1;
    let mut accepted = 0usize;
    for &target_tok in oracle_continuation {
        let mut next_parent: Option<i16> = None;
        for (idx, node) in nodes.iter().enumerate() {
            if node.parent == cur_parent && node.token == target_tok {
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

/// Zero-heap-allocation two-stage MTP × Babelea lookahead tree-grafting builder.
///
/// Fails closed with [`BABELEA_ERR_INVALID_LEN`] if `prefix_tokens` is empty or any entry in
/// `mtp_branches` has `len == 0` or `len > 4`.
pub fn build_mtp_grafted_draft_tree_into(
    arena: &DraftTreeArena,
    prefix_tokens: &[TokenId],
    mtp_branches: &[BabeleaMtpBranch],
    raw_cfg: &DraftTreeConfig,
    out: &mut GraftedDraftTree,
) -> Result<(), i32> {
    out.clear();
    if prefix_tokens.is_empty() {
        return Err(BABELEA_ERR_INVALID_LEN);
    }

    let mut top_mtp = [(BabeleaMtpBranch::default(), 0usize); BABELEA_MAX_MTP_BRANCHES];
    let mut top_len = 0usize;
    for (idx, &branch) in mtp_branches.iter().enumerate() {
        if branch.len == 0 || (branch.len as usize) > BABELEA_MTP_BRANCH_MAX_TOKENS {
            return Err(BABELEA_ERR_INVALID_LEN);
        }
        if top_len < BABELEA_MAX_MTP_BRANCHES {
            let mut pos = top_len;
            while pos > 0 && top_mtp[pos - 1].0.score_q8 < branch.score_q8 {
                top_mtp[pos] = top_mtp[pos - 1];
                pos -= 1;
            }
            top_mtp[pos] = (branch, idx);
            top_len += 1;
        } else if branch.score_q8 > top_mtp[top_len - 1].0.score_q8 {
            let mut pos = top_len - 1;
            while pos > 0 && top_mtp[pos - 1].0.score_q8 < branch.score_q8 {
                top_mtp[pos] = top_mtp[pos - 1];
                pos -= 1;
            }
            top_mtp[pos] = (branch, idx);
        }
    }

    let min_suffix_len = raw_cfg
        .min_suffix_len
        .clamp(MIN_SUFFIX_TOKENS, MAX_SUFFIX_TOKENS);
    let max_suffix_len = raw_cfg.max_suffix_len.clamp(min_suffix_len, MAX_SUFFIX_TOKENS);
    let max_depth = raw_cfg.max_depth.clamp(1, MAX_DRAFT_DEPTH);
    let max_branch = raw_cfg.max_branch.clamp(1, MAX_DRAFT_BRANCH);
    let max_nodes = raw_cfg.max_nodes.clamp(1, BABELEA_MAX_TREE_NODES);

    let base_cfg = DraftTreeConfig::default()
        .with_suffix_window(min_suffix_len, max_suffix_len)
        .with_max_depth(max_depth)
        .with_max_branch(max_branch)
        .with_max_nodes(max_nodes);

    let mut scratch = ContinuationDraftTree::empty();
    build_continuation_draft_tree_into(arena, prefix_tokens, &base_cfg, &mut scratch);
    let initial_matched = scratch.matched_suffix_len() as u8;

    let mut builder = GraftTreeBuilder::new(out, max_depth, max_branch, max_nodes);
    builder.out.arena_matched_suffix_len = initial_matched;

    let stage1_root_limit = if top_len > 0 && max_branch >= 2 {
        max_branch - 1
    } else {
        max_branch
    };

    let mut stage1_arena_roots = [0u32; MAX_DRAFT_BRANCH];
    let mut stage1_arena_root_len = 0usize;
    for snode in scratch.nodes() {
        if snode.parent < 0 {
            let already = stage1_arena_roots[..stage1_arena_root_len].contains(&snode.token);
            if !already && stage1_arena_root_len < stage1_root_limit {
                stage1_arena_roots[stage1_arena_root_len] = snode.token;
                stage1_arena_root_len += 1;
            }
        }
    }

    let mut distinct_mtp_roots = [0u32; BABELEA_MAX_MTP_BRANCHES];
    let mut distinct_mtp_root_count = 0usize;
    for &(branch, _) in top_mtp.iter().take(top_len) {
        let rtok = branch.tokens[0];
        if stage1_arena_roots[..stage1_arena_root_len].contains(&rtok) {
            continue;
        }
        if !distinct_mtp_roots[..distinct_mtp_root_count].contains(&rtok) {
            distinct_mtp_roots[distinct_mtp_root_count] = rtok;
            distinct_mtp_root_count += 1;
        }
    }

    let avail_root_slots = max_branch.saturating_sub(stage1_arena_root_len);
    let reserved_mtp_root_count = distinct_mtp_root_count
        .min(avail_root_slots)
        .min(max_nodes.saturating_sub(stage1_arena_root_len));
    let stage1_node_cap = max_nodes.saturating_sub(reserved_mtp_root_count);

    builder.max_nodes = stage1_node_cap;
    let mut stage1_map = [-1i16; BABELEA_MAX_TREE_NODES];
    if stage1_node_cap >= scratch.len() {
        for (si, snode) in scratch.nodes().iter().enumerate() {
            let target_parent = if snode.parent < 0 {
                -1
            } else {
                let mp = stage1_map[snode.parent as usize];
                if mp < 0 {
                    continue;
                }
                mp
            };
            if let Some(ins) = builder.insert_or_merge_child(
                target_parent,
                snode.token,
                snode.depth,
                snode.support_count,
                snode.source_fact_ord,
                GRAFT_NODE_ORIGIN_ARENA,
                stage1_root_limit,
            ) {
                stage1_map[si] = ins as i16;
            }
        }
    } else {
        for (si, snode) in scratch.nodes().iter().enumerate() {
            if snode.parent >= 0 {
                continue;
            }
            if let Some(ins) = builder.insert_or_merge_child(
                -1,
                snode.token,
                snode.depth,
                snode.support_count,
                snode.source_fact_ord,
                GRAFT_NODE_ORIGIN_ARENA,
                stage1_root_limit,
            ) {
                stage1_map[si] = ins as i16;
            }
        }
        for (si, snode) in scratch.nodes().iter().enumerate() {
            if snode.parent < 0 || stage1_map[si] >= 0 {
                continue;
            }
            let mp = stage1_map[snode.parent as usize];
            if mp < 0 {
                continue;
            }
            if let Some(ins) = builder.insert_or_merge_child(
                mp,
                snode.token,
                snode.depth,
                snode.support_count,
                snode.source_fact_ord,
                GRAFT_NODE_ORIGIN_ARENA,
                stage1_root_limit,
            ) {
                stage1_map[si] = ins as i16;
            }
        }
    }
    builder.max_nodes = max_nodes;

    let mut branch_anchors =
        [[-1i16; BABELEA_MTP_BRANCH_MAX_TOKENS]; BABELEA_MAX_MTP_BRANCHES];
    for b_idx in 0..top_len {
        let branch = top_mtp[b_idx].0;
        let blen = branch.len as usize;
        let support = (branch.score_q8 >> 6).max(1);
        let mut cur_parent: i16 = -1;
        let slots = branch_anchors[b_idx].iter_mut().zip(&branch.tokens);
        for (step, (anchor, &token)) in slots.enumerate().take(blen) {
            let depth = (step + 1) as u8;
            if (depth as usize) > max_depth {
                break;
            }
            match builder.insert_or_merge_child(
                cur_parent,
                token,
                depth,
                support,
                BABELEA_MTP_SOURCE_FACT_ORD,
                GRAFT_NODE_ORIGIN_MTP,
                max_branch,
            ) {
                Some(ins) => {
                    *anchor = ins as i16;
                    cur_parent = ins as i16;
                }
                None => break,
            }
        }
    }

    if builder.out.len() < max_nodes
        && (stage1_root_limit < max_branch || stage1_node_cap < scratch.len())
    {
        for (si, snode) in scratch.nodes().iter().enumerate() {
            if stage1_map[si] >= 0 {
                continue;
            }
            let target_parent = if snode.parent < 0 {
                -1
            } else {
                let mp = stage1_map[snode.parent as usize];
                if mp < 0 {
                    continue;
                }
                mp
            };
            if let Some(ins) = builder.insert_or_merge_child(
                target_parent,
                snode.token,
                snode.depth,
                snode.support_count,
                snode.source_fact_ord,
                GRAFT_NODE_ORIGIN_ARENA,
                max_branch,
            ) {
                stage1_map[si] = ins as i16;
            }
        }
    }

    let tail_take = prefix_tokens.len().min(MAX_SUFFIX_TOKENS);
    let tail_start = prefix_tokens.len() - tail_take;
    let mut lookahead_buf = [0u32; MAX_SUFFIX_TOKENS + BABELEA_MTP_BRANCH_MAX_TOKENS];
    lookahead_buf[..tail_take].copy_from_slice(&prefix_tokens[tail_start..]);

    for b_idx in 0..top_len {
        if builder.out.len() >= max_nodes {
            break;
        }
        let branch = top_mtp[b_idx].0;
        let blen = branch.len as usize;
        lookahead_buf[tail_take..tail_take + blen].copy_from_slice(&branch.tokens[..blen]);

        let mut k = blen;
        while k >= 1 {
            let anchor = branch_anchors[b_idx][k - 1];
            let cur_k = k;
            k -= 1;
            if anchor < 0 || cur_k >= max_depth || builder.out.len() >= max_nodes {
                continue;
            }
            let look_len = tail_take + cur_k;
            if look_len < min_suffix_len {
                continue;
            }
            let rem_depth = max_depth - cur_k;
            let rem_nodes = (max_nodes - builder.out.len()).max(1);
            let graft_cfg = DraftTreeConfig::default()
                .with_suffix_window(min_suffix_len, max_suffix_len)
                .with_max_depth(rem_depth)
                .with_max_branch(max_branch)
                .with_max_nodes(rem_nodes);

            build_continuation_draft_tree_into(
                arena,
                &lookahead_buf[..look_len],
                &graft_cfg,
                &mut scratch,
            );
            if scratch.is_empty() {
                continue;
            }
            let matched = scratch.matched_suffix_len() as u8;
            if matched > builder.out.arena_matched_suffix_len {
                builder.out.arena_matched_suffix_len = matched;
            }

            let mut graft_map = [-1i16; BABELEA_MAX_TREE_NODES];
            for (gi, gnode) in scratch.nodes().iter().enumerate() {
                let target_parent = if gnode.parent < 0 {
                    anchor
                } else {
                    let gp = graft_map[gnode.parent as usize];
                    if gp < 0 {
                        continue;
                    }
                    gp
                };
                let target_depth = (cur_k as u8).saturating_add(gnode.depth);
                if let Some(ins) = builder.insert_or_merge_child(
                    target_parent,
                    gnode.token,
                    target_depth,
                    gnode.support_count,
                    gnode.source_fact_ord,
                    GRAFT_NODE_ORIGIN_GRAFTED,
                    max_branch,
                ) {
                    graft_map[gi] = ins as i16;
                }
            }
        }
    }

    Ok(())
}

/// C-ABI descriptor for one grounded evidence span passed to [`babelea_dfa_handle_new`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BabeleaSpanInput {
    /// Pointer to UTF-8 span identifier bytes (e.g. `"#s0"`).
    pub span_id_ptr: *const u8,
    /// Byte length of `span_id_ptr`.
    pub span_id_len: usize,
    /// Pointer to pre-encoded BPE `u32` token IDs for this span.
    pub tokens_ptr: *const u32,
    /// Number of `u32` tokens in `tokens_ptr`.
    pub tokens_len: usize,
    /// Pointer to UTF-8 verbatim text bytes for this span.
    pub verbatim_ptr: *const u8,
    /// Byte length of `verbatim_ptr`.
    pub verbatim_len: usize,
}

/// Opaque FFI handle owning a [`DraftTreeArena`] for speculative draft tree proposals.
pub struct BabeleaDraftHandle {
    arena: DraftTreeArena,
}

impl BabeleaDraftHandle {
    /// Construct a handle directly from an existing [`DraftTreeArena`].
    pub fn from_arena(arena: DraftTreeArena) -> Self {
        Self { arena }
    }

    /// Borrow the inner [`DraftTreeArena`].
    pub fn arena(&self) -> &DraftTreeArena {
        &self.arena
    }
}

/// Opaque FFI handle owning a pre-indexed [`GroundedDecodingDfa`].
pub struct BabeleaDfaHandle {
    dfa: GroundedDecodingDfa,
}

impl BabeleaDfaHandle {
    /// Construct a handle directly from an existing [`GroundedDecodingDfa`].
    pub fn from_dfa(dfa: GroundedDecodingDfa) -> Self {
        Self { dfa }
    }

    /// Borrow the inner [`GroundedDecodingDfa`].
    pub fn dfa(&self) -> &GroundedDecodingDfa {
        &self.dfa
    }
}

fn shared_o200k_tokenizer() -> Option<&'static O200kTokenizer> {
    static TOK: OnceLock<Option<O200kTokenizer>> = OnceLock::new();
    TOK.get_or_init(O200kTokenizer::try_new).as_ref()
}

enum FfiCl100kTokenizer {
    Pluggable(Box<PluggableBpeTokenizer>),
    #[cfg(not(feature = "tiktoken"))]
    Fallback,
}

impl Tokenizer for FfiCl100kTokenizer {
    fn id(&self) -> &str {
        match self {
            Self::Pluggable(t) => t.id(),
            #[cfg(not(feature = "tiktoken"))]
            Self::Fallback => "cl100k_base:bvocab-fallback",
        }
    }

    fn encode_fact(&self, text: &str) -> TokenBlock {
        TokenBlock {
            tokens: self.encode_text(text),
        }
    }

    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        match self {
            Self::Pluggable(t) => t.encode_text(text),
            #[cfg(not(feature = "tiktoken"))]
            Self::Fallback => crate::tokenizer::zero_dep_bijective::encode_cl100k(text),
        }
    }

    fn decode(&self, tokens: &[TokenId]) -> String {
        match self {
            Self::Pluggable(t) => t.decode(tokens),
            #[cfg(not(feature = "tiktoken"))]
            Self::Fallback => crate::tokenizer::zero_dep_bijective::decode_cl100k(tokens),
        }
    }

    fn delimiter(&self) -> TokenId {
        match self {
            Self::Pluggable(t) => t.delimiter(),
            #[cfg(not(feature = "tiktoken"))]
            Self::Fallback => CL100K_DELIMITER,
        }
    }
}

fn shared_cl100k_tokenizer() -> Option<&'static FfiCl100kTokenizer> {
    static TOK: OnceLock<Option<FfiCl100kTokenizer>> = OnceLock::new();
    TOK.get_or_init(|| {
        if let Ok(t) = PluggableBpeTokenizer::cl100k_base() {
            return Some(FfiCl100kTokenizer::Pluggable(Box::new(t)));
        }
        #[cfg(not(feature = "tiktoken"))]
        {
            Some(FfiCl100kTokenizer::Fallback)
        }
        #[cfg(feature = "tiktoken")]
        {
            None
        }
    })
    .as_ref()
}

unsafe fn parse_ffi_spans(
    spans: *const BabeleaSpanInput,
    spans_len: usize,
) -> Option<Vec<GroundedSpanInput>> {
    if spans.is_null() || spans_len == 0 || exceeds_max_slice_len::<BabeleaSpanInput>(spans_len) {
        return None;
    }
    let raw_spans = unsafe { &*input_slice(spans, spans_len) };
    let mut rust_spans = Vec::with_capacity(spans_len);
    for s in raw_spans {
        if s.span_id_ptr.is_null()
            || s.tokens_ptr.is_null()
            || s.verbatim_ptr.is_null()
            || s.span_id_len == 0
            || s.tokens_len == 0
            || s.verbatim_len == 0
            || exceeds_max_slice_len::<u8>(s.span_id_len)
            || exceeds_max_slice_len::<u32>(s.tokens_len)
            || exceeds_max_slice_len::<u8>(s.verbatim_len)
        {
            return None;
        }
        let sid_bytes = unsafe { slice::from_raw_parts(s.span_id_ptr, s.span_id_len) };
        let tok_slice = unsafe { &*input_slice(s.tokens_ptr, s.tokens_len) };
        let text_bytes = unsafe { slice::from_raw_parts(s.verbatim_ptr, s.verbatim_len) };

        let sid_str = std::str::from_utf8(sid_bytes).ok()?;
        let text_str = std::str::from_utf8(text_bytes).ok()?;
        rust_spans.push(GroundedSpanInput::new(sid_str, tok_slice.to_vec(), text_str));
    }
    Some(rust_spans)
}

#[inline]
fn decode_dfa_state(raw: u32) -> Option<DfaState> {
    match raw {
        BABELEA_DFA_FREE_PROSE => Some(DfaState::FreeProse),
        BABELEA_DFA_SPAN_TAG_CITATION => Some(DfaState::SpanTagCitation),
        BABELEA_DFA_VERBATIM_QUOTE => Some(DfaState::VerbatimQuote),
        BABELEA_DFA_GROUNDED_NUMERIC_OR_IDENTIFIER => Some(DfaState::GroundedNumericOrIdentifier),
        _ => None,
    }
}

/// The `len` values at `ptr`, copied when `ptr` is not aligned for `T`.
///
/// # Safety
/// `ptr` must be non-null and point to `len` initialized values that outlive `'a`.
#[inline]
unsafe fn input_slice<'a, T: Copy>(ptr: *const T, len: usize) -> Cow<'a, [T]> {
    if ptr.is_aligned() {
        Cow::Borrowed(unsafe { slice::from_raw_parts(ptr, len) })
    } else {
        Cow::Owned((0..len).map(|i| unsafe { ptr.add(i).read_unaligned() }).collect())
    }
}

#[inline]
fn exceeds_max_slice_len<T>(len: usize) -> bool {
    len > (isize::MAX as usize) / std::mem::size_of::<T>()
}

/// Allocate a new empty [`BabeleaDraftHandle`].
///
/// The caller owns the returned pointer and must release it with [`babelea_draft_handle_free`].
/// Returns null if an unexpected internal panic occurs.
#[no_mangle]
pub extern "C" fn babelea_draft_handle_new() -> *mut BabeleaDraftHandle {
    catch_unwind(|| {
        Box::into_raw(Box::new(BabeleaDraftHandle {
            arena: DraftTreeArena::new(),
        }))
    })
    .unwrap_or(std::ptr::null_mut())
}

/// Free a [`BabeleaDraftHandle`] previously returned by [`babelea_draft_handle_new`].
///
/// Passing a null pointer is a safe no-op.
///
/// # Safety
/// `handle` must be either null or a valid, non-freed pointer returned by
/// [`babelea_draft_handle_new`], and must not be accessed concurrently or used after freeing.
#[no_mangle]
pub unsafe extern "C" fn babelea_draft_handle_free(handle: *mut BabeleaDraftHandle) {
    if handle.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(unsafe { Box::from_raw(handle) });
    }));
}

/// Clear all indexed facts from a [`BabeleaDraftHandle`] without deallocating internal tables.
///
/// # Safety
/// `handle` must be null or a valid, uniquely-accessible pointer returned by
/// [`babelea_draft_handle_new`].
#[no_mangle]
pub unsafe extern "C" fn babelea_draft_handle_clear(handle: *mut BabeleaDraftHandle) -> i32 {
    if handle.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let h = unsafe { &mut *handle };
        h.arena.clear();
        BABELEA_OK
    }))
    .unwrap_or(BABELEA_ERR_INTERNAL_PANIC)
}

/// Index a pre-tokenized evidence fact slice into a [`BabeleaDraftHandle`].
///
/// Returns [`BABELEA_OK`] on success, or a negative error code on null pointers,
/// zero length, or capacity overflow.
///
/// # Safety
/// - `handle` must be null or a valid, uniquely-accessible pointer returned by
///   [`babelea_draft_handle_new`].
/// - When `tokens` is non-null and `len > 0`, `tokens` must point to at least `len`
///   properly aligned, initialized `u32` values.
#[no_mangle]
pub unsafe extern "C" fn babelea_draft_handle_push_fact(
    handle: *mut BabeleaDraftHandle,
    tokens: *const u32,
    len: usize,
) -> i32 {
    if handle.is_null() || tokens.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    if len == 0 || exceeds_max_slice_len::<u32>(len) {
        return BABELEA_ERR_INVALID_LEN;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let h = unsafe { &mut *handle };
        let toks = unsafe { &*input_slice(tokens, len) };
        match h.arena.push_fact_tokens(toks) {
            Some(_) => BABELEA_OK,
            None => BABELEA_ERR_CAPACITY_EXCEEDED,
        }
    }))
    .unwrap_or(BABELEA_ERR_INTERNAL_PANIC)
}

/// Propose a speculative continuation draft tree directly into a caller-owned fixed buffer
/// with zero heap allocations.
///
/// If `cfg` is null, [`DraftTreeConfig::default`] is used.
/// If the generated tree exceeds `out_capacity`, this function fails closed with
/// [`BABELEA_ERR_BUFFER_TOO_SMALL`] and writes `*out_written = 0` without writing past
/// `out_nodes`.
///
/// # Safety
/// - `handle` must be null or a valid pointer to a [`BabeleaDraftHandle`].
/// - `prefix_tokens` must be null or point to `prefix_len` initialized `u32` values.
/// - `cfg` must be null or point to a valid [`BabeleaDraftConfig`].
/// - `out_nodes` must be null or point to writable storage for `out_capacity`
///   [`BabeleaDraftNode`] elements.
/// - `out_written` must be null or point to a valid writable `usize`.
#[no_mangle]
pub unsafe extern "C" fn babelea_draft_propose(
    handle: *const BabeleaDraftHandle,
    prefix_tokens: *const u32,
    prefix_len: usize,
    cfg: *const BabeleaDraftConfig,
    out_nodes: *mut BabeleaDraftNode,
    out_capacity: usize,
    out_written: *mut usize,
) -> i32 {
    if out_written.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    unsafe {
        out_written.write_unaligned(0);
    }
    if handle.is_null() || prefix_tokens.is_null() || out_nodes.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    if prefix_len == 0
        || out_capacity == 0
        || exceeds_max_slice_len::<u32>(prefix_len)
        || exceeds_max_slice_len::<BabeleaDraftNode>(out_capacity)
    {
        return BABELEA_ERR_INVALID_LEN;
    }

    catch_unwind(AssertUnwindSafe(|| {
        let h = unsafe { &*handle };
        let prefix = unsafe { &*input_slice(prefix_tokens, prefix_len) };
        let rust_cfg = if cfg.is_null() {
            DraftTreeConfig::default()
        } else {
            DraftTreeConfig::from(unsafe { cfg.read_unaligned() })
        };

        let mut tree = ContinuationDraftTree::empty();
        build_continuation_draft_tree_into(&h.arena, prefix, &rust_cfg, &mut tree);

        let count = tree.len();
        if count > out_capacity {
            return BABELEA_ERR_BUFFER_TOO_SMALL;
        }

        for (i, src) in tree.nodes().iter().enumerate() {
            let node = BabeleaDraftNode {
                token: src.token,
                parent: src.parent,
                depth: src.depth,
                reserved: 0,
                support_count: src.support_count,
                source_fact_ord: src.source_fact_ord,
            };
            unsafe {
                out_nodes.add(i).write_unaligned(node);
            }
        }
        unsafe {
            out_written.write_unaligned(count);
        }
        BABELEA_OK
    }))
    .unwrap_or(BABELEA_ERR_INTERNAL_PANIC)
}

/// Propose a two-stage MTP × Babelea lookahead-grafted speculative continuation draft tree
/// and optional 128-bit `(lo, hi)` causal ancestor bitmasks directly into caller-owned fixed
/// buffers with zero heap allocations.
///
/// - Pass `cfg == null` to use [`DraftTreeConfig::default`].
/// - Pass `mtp_branches == null` with `mtp_branches_len == 0` for pure arena continuation;
///   if `mtp_branches_len > 0` and `mtp_branches == null`, fails closed with
///   [`BABELEA_ERR_NULL_PTR`].
/// - Every branch in `mtp_branches` must have `1 <= len <= 4`; otherwise fails closed with
///   [`BABELEA_ERR_INVALID_LEN`] and zero partial writes.
/// - `out_causal_mask_lo` and `out_causal_mask_hi` are independently optional nullable output
///   arrays. When non-null, entry `i` receives bits `0..63` (`lo`) and/or bits `64..127` (`hi`)
///   of node `i`'s 128-bit causal ancestor mask (`bit j == 1` iff node `j` lies on the
///   root-to-`i` path, inclusive).
/// - Fails closed with [`BABELEA_ERR_BUFFER_TOO_SMALL`] (leaving `*out_written = 0` and zero
///   partial writes) whenever the generated tree exceeds `out_capacity`.
///
/// # Safety
/// - `handle` must be null or a valid pointer to a [`BabeleaDraftHandle`].
/// - `prefix_tokens` must be null or point to `prefix_len` initialized `u32` values.
/// - When `mtp_branches_len > 0` and `mtp_branches` is non-null, `mtp_branches` must point to
///   `mtp_branches_len` initialized [`BabeleaMtpBranch`] structs.
/// - `cfg` must be null or point to a valid [`BabeleaDraftConfig`].
/// - `out_nodes` must be null or point to writable storage for `out_capacity`
///   [`BabeleaDraftNode`] elements.
/// - When non-null, `out_causal_mask_lo` and `out_causal_mask_hi` must each point to writable
///   storage for at least `out_capacity` `u64` words.
/// - `out_written` must be null or point to a valid writable `usize`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn babelea_mtp_graft_propose(
    handle: *const BabeleaDraftHandle,
    prefix_tokens: *const u32,
    prefix_len: usize,
    mtp_branches: *const BabeleaMtpBranch,
    mtp_branches_len: usize,
    cfg: *const BabeleaDraftConfig,
    out_nodes: *mut BabeleaDraftNode,
    out_causal_mask_lo: *mut u64,
    out_causal_mask_hi: *mut u64,
    out_capacity: usize,
    out_written: *mut usize,
) -> i32 {
    if out_written.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    unsafe {
        out_written.write_unaligned(0);
    }
    if handle.is_null() || prefix_tokens.is_null() || out_nodes.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    if mtp_branches_len > 0 && mtp_branches.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    if prefix_len == 0
        || out_capacity == 0
        || exceeds_max_slice_len::<u32>(prefix_len)
        || exceeds_max_slice_len::<BabeleaMtpBranch>(mtp_branches_len)
        || exceeds_max_slice_len::<BabeleaDraftNode>(out_capacity)
        || (!out_causal_mask_lo.is_null() && exceeds_max_slice_len::<u64>(out_capacity))
        || (!out_causal_mask_hi.is_null() && exceeds_max_slice_len::<u64>(out_capacity))
    {
        return BABELEA_ERR_INVALID_LEN;
    }

    catch_unwind(AssertUnwindSafe(|| {
        let h = unsafe { &*handle };
        let prefix = unsafe { &*input_slice(prefix_tokens, prefix_len) };
        let branches: &[BabeleaMtpBranch] = if mtp_branches_len == 0 {
            &[]
        } else {
            unsafe { &*input_slice(mtp_branches, mtp_branches_len) }
        };
        let rust_cfg = if cfg.is_null() {
            DraftTreeConfig::default()
        } else {
            DraftTreeConfig::from(unsafe { cfg.read_unaligned() })
        };

        let mut grafted = GraftedDraftTree::empty();
        if let Err(code) =
            build_mtp_grafted_draft_tree_into(&h.arena, prefix, branches, &rust_cfg, &mut grafted)
        {
            return code;
        }

        let count = grafted.len();
        if count > out_capacity {
            return BABELEA_ERR_BUFFER_TOO_SMALL;
        }

        let nodes_slice = grafted.nodes();
        let lo_slice = grafted.causal_mask_lo();
        let hi_slice = grafted.causal_mask_hi();

        for i in 0..count {
            unsafe {
                out_nodes.add(i).write_unaligned(nodes_slice[i]);
                if !out_causal_mask_lo.is_null() {
                    out_causal_mask_lo.add(i).write_unaligned(lo_slice[i]);
                }
                if !out_causal_mask_hi.is_null() {
                    out_causal_mask_hi.add(i).write_unaligned(hi_slice[i]);
                }
            }
        }
        unsafe {
            out_written.write_unaligned(count);
        }
        BABELEA_OK
    }))
    .unwrap_or(BABELEA_ERR_INTERNAL_PANIC)
}

/// Build a [`BabeleaDfaHandle`] from an array of [`BabeleaSpanInput`] descriptors using
/// the built-in `o200k_base` BPE tokenizer.
///
/// Fails closed and returns null if `spans` is null, `spans_len == 0`, any span has null
/// pointers or zero length, or any UTF-8 string is invalid.
///
/// # Safety
/// - When `spans` is non-null and `spans_len > 0`, `spans` must point to `spans_len`
///   initialized [`BabeleaSpanInput`] structs whose inner pointers are valid for their
///   respective lengths.
#[no_mangle]
pub unsafe extern "C" fn babelea_dfa_handle_new(
    spans: *const BabeleaSpanInput,
    spans_len: usize,
) -> *mut BabeleaDfaHandle {
    if spans.is_null() || spans_len == 0 || exceeds_max_slice_len::<BabeleaSpanInput>(spans_len) {
        return std::ptr::null_mut();
    }
    catch_unwind(AssertUnwindSafe(|| {
        let Some(tok) = shared_o200k_tokenizer() else {
            return std::ptr::null_mut();
        };
        let raw_spans = unsafe { &*input_slice(spans, spans_len) };
        let mut rust_spans = Vec::with_capacity(spans_len);
        for s in raw_spans {
            if s.span_id_ptr.is_null()
                || s.tokens_ptr.is_null()
                || s.verbatim_ptr.is_null()
                || s.span_id_len == 0
                || s.tokens_len == 0
                || s.verbatim_len == 0
                || exceeds_max_slice_len::<u8>(s.span_id_len)
                || exceeds_max_slice_len::<u32>(s.tokens_len)
                || exceeds_max_slice_len::<u8>(s.verbatim_len)
            {
                return std::ptr::null_mut();
            }
            let sid_bytes = unsafe { slice::from_raw_parts(s.span_id_ptr, s.span_id_len) };
            let tok_slice = unsafe { &*input_slice(s.tokens_ptr, s.tokens_len) };
            let text_bytes = unsafe { slice::from_raw_parts(s.verbatim_ptr, s.verbatim_len) };

            let Ok(sid_str) = std::str::from_utf8(sid_bytes) else {
                return std::ptr::null_mut();
            };
            let Ok(text_str) = std::str::from_utf8(text_bytes) else {
                return std::ptr::null_mut();
            };
            rust_spans.push(GroundedSpanInput::new(sid_str, tok_slice.to_vec(), text_str));
        }

        let dfa = GroundedDecodingDfa::build(tok, &rust_spans);
        Box::into_raw(Box::new(BabeleaDfaHandle { dfa }))
    }))
    .unwrap_or(std::ptr::null_mut())
}

/// Free a [`BabeleaDfaHandle`] previously returned by [`babelea_dfa_handle_new`].
///
/// Passing a null pointer is a safe no-op.
///
/// # Safety
/// `handle` must be either null or a valid, non-freed pointer returned by
/// [`babelea_dfa_handle_new`], and must not be accessed concurrently or used after freeing.
#[no_mangle]
pub unsafe extern "C" fn babelea_dfa_handle_free(handle: *mut BabeleaDfaHandle) {
    if handle.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(unsafe { Box::from_raw(handle) });
    }));
}

/// Populate a caller-owned 25,000-byte (`3,125 x u64`) allowed-vocabulary bitmask for the
/// given DFA `state` and `recent_tokens` with zero heap allocations.
///
/// `out_words_len` must be at least [`BABELEA_VOCAB_200K_WORDS`] (`3,125`); otherwise this
/// function fails closed with [`BABELEA_ERR_BUFFER_TOO_SMALL`] without touching
/// `out_mask_words`.
///
/// # Safety
/// - `handle` must be null or a valid pointer to a [`BabeleaDfaHandle`].
/// - When `recent_len > 0`, `recent_tokens` must be non-null and point to `recent_len`
///   initialized `u32` values.
/// - `out_mask_words` must be null or point to writable storage for at least `out_words_len`
///   `u64` words.
#[no_mangle]
pub unsafe extern "C" fn babelea_dfa_vocab_mask(
    handle: *const BabeleaDfaHandle,
    state: u32,
    recent_tokens: *const u32,
    recent_len: usize,
    out_mask_words: *mut u64,
    out_words_len: usize,
) -> i32 {
    if handle.is_null() || out_mask_words.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    if recent_len > 0 && recent_tokens.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    if exceeds_max_slice_len::<u32>(recent_len) || exceeds_max_slice_len::<u64>(out_words_len) {
        return BABELEA_ERR_INVALID_LEN;
    }
    if out_words_len < VOCAB_200K_WORDS {
        return BABELEA_ERR_BUFFER_TOO_SMALL;
    }
    let Some(dfa_state) = decode_dfa_state(state) else {
        return BABELEA_ERR_INVALID_STATE;
    };

    catch_unwind(AssertUnwindSafe(|| {
        let h = unsafe { &*handle };
        let recent = if recent_len == 0 {
            &[]
        } else {
            unsafe { &*input_slice(recent_tokens, recent_len) }
        };

        if (out_mask_words as usize) % std::mem::align_of::<VocabBitmask200k>() == 0 {
            unsafe {
                std::ptr::write_bytes(out_mask_words, 0, VOCAB_200K_WORDS);
                let out_mask = &mut *(out_mask_words as *mut VocabBitmask200k);
                h.dfa
                    .compute_allowed_vocab_bitmask(dfa_state, recent, out_mask);
            }
        } else {
            let mut stack_mask = VocabBitmask200k::new_empty();
            h.dfa
                .compute_allowed_vocab_bitmask(dfa_state, recent, &mut stack_mask);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    stack_mask.words.as_ptr().cast::<u8>(),
                    out_mask_words.cast::<u8>(),
                    VOCAB_200K_BYTES,
                );
            }
        }
        BABELEA_OK
    }))
    .unwrap_or(BABELEA_ERR_INTERNAL_PANIC)
}

/// C-ABI contiguous range mapping rule between Babelea `u24` modality IDs and native
/// multimodal decoder VQ token IDs.
pub type BabeleaProjectionRule = ModalityProjectionRule;

/// Opaque FFI handle owning a [`ModalityVocabProjection`] for `< 10µs` multimodal
/// speculative continuation draft tree projection.
pub struct BabeleaProjectionHandle {
    projection: ModalityVocabProjection,
}

impl BabeleaProjectionHandle {
    /// Borrow the inner [`ModalityVocabProjection`].
    pub fn projection(&self) -> &ModalityVocabProjection {
        &self.projection
    }
}

/// Allocate a [`BabeleaProjectionHandle`] with identity text passthrough `< text_passthrough_limit`
/// and `rules_len` (`0..=16`) validated non-overlapping [`BabeleaProjectionRule`] entries.
///
/// Fails closed and returns null if `rules_len > BABELEA_MAX_PROJECTION_RULES`, `rules` is null
/// when `rules_len > 0`, or any rule is invalid or overlapping.
///
/// # Safety
/// - When `rules_len > 0`, `rules` must be non-null and point to `rules_len` initialized
///   [`BabeleaProjectionRule`] structs.
#[no_mangle]
pub unsafe extern "C" fn babelea_projection_handle_new(
    text_passthrough_limit: u32,
    rules: *const BabeleaProjectionRule,
    rules_len: usize,
) -> *mut BabeleaProjectionHandle {
    if rules_len > MAX_PROJECTION_RULES {
        return std::ptr::null_mut();
    }
    if rules_len > 0 && rules.is_null() {
        return std::ptr::null_mut();
    }
    catch_unwind(AssertUnwindSafe(|| {
        let mut proj = ModalityVocabProjection::new(text_passthrough_limit);
        if rules_len > 0 {
            let slice = unsafe { &*input_slice(rules, rules_len) };
            for &r in slice {
                if !proj.add_rule(r) {
                    return std::ptr::null_mut();
                }
            }
        }
        Box::into_raw(Box::new(BabeleaProjectionHandle { projection: proj }))
    }))
    .unwrap_or(std::ptr::null_mut())
}

/// Free a [`BabeleaProjectionHandle`] previously returned by [`babelea_projection_handle_new`].
///
/// # Safety
/// `handle` must be null or a valid, non-freed pointer returned by
/// [`babelea_projection_handle_new`].
#[no_mangle]
pub unsafe extern "C" fn babelea_projection_handle_free(handle: *mut BabeleaProjectionHandle) {
    if handle.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(unsafe { Box::from_raw(handle) });
    }));
}

/// Project one Babelea `u24` token ID to a native multimodal decoder token ID in O(1).
///
/// Returns [`BABELEA_OK`] on success or [`BABELEA_ERR_UNMAPPED_TOKEN`] if unmapped.
///
/// # Safety
/// - `handle` must be null or a valid pointer to a [`BabeleaProjectionHandle`].
/// - `out_decoder_token` must be null or a valid writable pointer to `u32`.
#[no_mangle]
pub unsafe extern "C" fn babelea_projection_to_decoder(
    handle: *const BabeleaProjectionHandle,
    babelea_token: u32,
    out_decoder_token: *mut u32,
) -> i32 {
    if handle.is_null() || out_decoder_token.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let h = unsafe { &*handle };
        match h.projection.to_decoder(babelea_token) {
            Some(tok) => {
                unsafe {
                    out_decoder_token.write_unaligned(tok);
                }
                BABELEA_OK
            }
            None => BABELEA_ERR_UNMAPPED_TOKEN,
        }
    }))
    .unwrap_or(BABELEA_ERR_INTERNAL_PANIC)
}

/// Inverse-project one native multimodal decoder token ID to a Babelea `u24` token ID in O(1).
///
/// Returns [`BABELEA_OK`] on success or [`BABELEA_ERR_UNMAPPED_TOKEN`] if unmapped.
///
/// # Safety
/// - `handle` must be null or a valid pointer to a [`BabeleaProjectionHandle`].
/// - `out_babelea_token` must be null or a valid writable pointer to `u32`.
#[no_mangle]
pub unsafe extern "C" fn babelea_projection_from_decoder(
    handle: *const BabeleaProjectionHandle,
    decoder_token: u32,
    out_babelea_token: *mut u32,
) -> i32 {
    if handle.is_null() || out_babelea_token.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let h = unsafe { &*handle };
        match h.projection.from_decoder(decoder_token) {
            Some(tok) => {
                unsafe {
                    out_babelea_token.write_unaligned(tok);
                }
                BABELEA_OK
            }
            None => BABELEA_ERR_UNMAPPED_TOKEN,
        }
    }))
    .unwrap_or(BABELEA_ERR_INTERNAL_PANIC)
}

/// Propose a projected multimodal speculative continuation draft tree directly into a
/// caller-owned fixed buffer with zero heap allocations (`< 10µs`).
///
/// Incoming `decoder_prefix_tokens` are inverse-projected via `projection`, matched against
/// `handle`'s `u24` arena, and projected back to native decoder token IDs (pruning unmapped
/// subtrees fail-closed).
///
/// # Safety
/// - `handle` must be null or a valid [`BabeleaDraftHandle`].
/// - `projection` must be null or a valid [`BabeleaProjectionHandle`].
/// - `decoder_prefix_tokens` must be null or point to `prefix_len` initialized `u32` values.
/// - `cfg` must be null or point to a valid [`BabeleaDraftConfig`].
/// - `out_nodes` must be null or point to writable storage for `out_capacity` [`BabeleaDraftNode`]s.
/// - `out_written` must be null or point to a valid writable `usize`.
#[no_mangle]
pub unsafe extern "C" fn babelea_draft_propose_projected(
    handle: *const BabeleaDraftHandle,
    projection: *const BabeleaProjectionHandle,
    decoder_prefix_tokens: *const u32,
    prefix_len: usize,
    cfg: *const BabeleaDraftConfig,
    out_nodes: *mut BabeleaDraftNode,
    out_capacity: usize,
    out_written: *mut usize,
) -> i32 {
    if out_written.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    unsafe {
        out_written.write_unaligned(0);
    }
    if handle.is_null()
        || projection.is_null()
        || decoder_prefix_tokens.is_null()
        || out_nodes.is_null()
    {
        return BABELEA_ERR_NULL_PTR;
    }
    if prefix_len == 0
        || out_capacity == 0
        || exceeds_max_slice_len::<u32>(prefix_len)
        || exceeds_max_slice_len::<BabeleaDraftNode>(out_capacity)
    {
        return BABELEA_ERR_INVALID_LEN;
    }

    catch_unwind(AssertUnwindSafe(|| {
        let h = unsafe { &*handle };
        let p = unsafe { &*projection };
        let prefix = unsafe { &*input_slice(decoder_prefix_tokens, prefix_len) };
        let rust_cfg = if cfg.is_null() {
            DraftTreeConfig::default()
        } else {
            DraftTreeConfig::from(unsafe { cfg.read_unaligned() })
        };

        let mut tree = ContinuationDraftTree::empty();
        build_projected_continuation_draft_tree_into(
            &h.arena,
            prefix,
            &p.projection,
            &rust_cfg,
            &mut tree,
        );

        let count = tree.len();
        if count > out_capacity {
            return BABELEA_ERR_BUFFER_TOO_SMALL;
        }

        for (i, src) in tree.nodes().iter().enumerate() {
            let node = BabeleaDraftNode {
                token: src.token,
                parent: src.parent,
                depth: src.depth,
                reserved: 0,
                support_count: src.support_count,
                source_fact_ord: src.source_fact_ord,
            };
            unsafe {
                out_nodes.add(i).write_unaligned(node);
            }
        }
        unsafe {
            out_written.write_unaligned(count);
        }
        BABELEA_OK
    }))
    .unwrap_or(BABELEA_ERR_INTERNAL_PANIC)
}

/// Build a [`BabeleaDfaHandle`] with an explicit `tokenizer_profile`
/// ([`BABELEA_TOKENIZER_O200K`] or [`BABELEA_TOKENIZER_CL100K`]) and matching
/// `decoder_vocab_size` ceiling (e.g., `200_019` for `o200k_base` or `100_277` for
/// `cl100k_base`), enforcing fail-closed suppression for any token ID `>= decoder_vocab_size`
/// (including upper `u24` multimodal tokens) and matching delimiter suppression.
///
/// Fails closed and returns null if `tokenizer_profile` is unknown or `decoder_vocab_size`
/// does not match the selected tokenizer profile.
///
/// # Safety
/// Same safety contract as [`babelea_dfa_handle_new`].
#[no_mangle]
pub unsafe extern "C" fn babelea_dfa_handle_new_bounded(
    spans: *const BabeleaSpanInput,
    spans_len: usize,
    tokenizer_profile: u32,
    decoder_vocab_size: usize,
) -> *mut BabeleaDfaHandle {
    catch_unwind(AssertUnwindSafe(|| {
        let rust_spans = match unsafe { parse_ffi_spans(spans, spans_len) } {
            Some(v) => v,
            None => return std::ptr::null_mut(),
        };
        let dfa = match tokenizer_profile {
            BABELEA_TOKENIZER_O200K => {
                if decoder_vocab_size <= (O200K_DELIMITER as usize) {
                    return std::ptr::null_mut();
                }
                let Some(tok) = shared_o200k_tokenizer() else {
                    return std::ptr::null_mut();
                };
                GroundedDecodingDfa::build(tok, &rust_spans)
                    .with_decoder_vocab_size(decoder_vocab_size)
            }
            BABELEA_TOKENIZER_CL100K => {
                if decoder_vocab_size <= (CL100K_DELIMITER as usize)
                    || decoder_vocab_size > (O200K_DELIMITER as usize)
                {
                    return std::ptr::null_mut();
                }
                let Some(tok) = shared_cl100k_tokenizer() else {
                    return std::ptr::null_mut();
                };
                GroundedDecodingDfa::build(tok, &rust_spans)
                    .with_decoder_vocab_size(decoder_vocab_size)
            }
            _ => return std::ptr::null_mut(),
        };
        Box::into_raw(Box::new(BabeleaDfaHandle { dfa }))
    }))
    .unwrap_or(std::ptr::null_mut())
}

/// Compute and sign a Phase 22 Uketori L3 consumer delivery witness HMAC-SHA256
/// hex digest (64 lowercase ASCII hex bytes + trailing NUL = 65 bytes).
///
/// # Safety
/// - `hmac_key` must be valid for `hmac_key_len` bytes when non-null.
/// - `adapter_id`, `request_id`, and `tokenizer_id` must be valid NUL-terminated C strings.
/// - `accepted_tokens` may be null only when `accepted_tokens_len == 0`.
/// - `out_hex_buf` must be writable for at least `out_hex_capacity` bytes.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn babelea_uketori_sign_l3_witness(
    hmac_key: *const u8,
    hmac_key_len: usize,
    adapter_id: *const std::os::raw::c_char,
    request_id: *const std::os::raw::c_char,
    attempt: u64,
    tokenizer_id: *const std::os::raw::c_char,
    accepted_tokens: *const u32,
    accepted_tokens_len: usize,
    accepted_byte_len: usize,
    server_truncated: u32,
    permission_epoch: u64,
    context_epoch: u64,
    out_hex_buf: *mut u8,
    out_hex_capacity: usize,
) -> i32 {
    if hmac_key.is_null()
        || adapter_id.is_null()
        || request_id.is_null()
        || tokenizer_id.is_null()
        || out_hex_buf.is_null()
        || (accepted_tokens_len > 0 && accepted_tokens.is_null())
    {
        return BABELEA_ERR_NULL_PTR;
    }
    if hmac_key_len < 16
        || attempt == 0
        || exceeds_max_slice_len::<u8>(hmac_key_len)
        || exceeds_max_slice_len::<u32>(accepted_tokens_len)
        || exceeds_max_slice_len::<u8>(out_hex_capacity)
    {
        return BABELEA_ERR_INVALID_LEN;
    }
    if out_hex_capacity < 65 {
        return BABELEA_ERR_BUFFER_TOO_SMALL;
    }

    catch_unwind(AssertUnwindSafe(|| {
        let key_slice = unsafe { slice::from_raw_parts(hmac_key, hmac_key_len) };
        let Ok(adapter_str) = (unsafe { std::ffi::CStr::from_ptr(adapter_id) }).to_str() else {
            return BABELEA_ERR_INVALID_UTF8;
        };
        let Ok(request_str) = (unsafe { std::ffi::CStr::from_ptr(request_id) }).to_str() else {
            return BABELEA_ERR_INVALID_UTF8;
        };
        let Ok(tokenizer_str) = (unsafe { std::ffi::CStr::from_ptr(tokenizer_id) }).to_str() else {
            return BABELEA_ERR_INVALID_UTF8;
        };
        let tokens_slice: &[u32] = if accepted_tokens_len == 0 {
            &[]
        } else {
            unsafe { &*input_slice(accepted_tokens, accepted_tokens_len) }
        };

        if adapter_str.is_empty() || request_str.is_empty() || tokenizer_str.is_empty() {
            return BABELEA_ERR_INVALID_LEN;
        }
        let token_digest =
            crate::uketori::crypto_digest::compute_token_digest(tokenizer_str, tokens_slice);
        let att = crate::uketori::types::ConsumerAttestation {
            adapter_id: adapter_str.to_string(),
            request_id: request_str.to_string(),
            attempt,
            assurance: crate::uketori::types::AssuranceLevel::L3Admitted,
            tokenizer_id: tokenizer_str.to_string(),
            accepted_token_digest: token_digest,
            accepted_token_count: accepted_tokens_len,
            accepted_byte_len,
            server_truncated: server_truncated != 0,
            permission_epoch,
            context_epoch,
            witness_digest: String::new(),
        };
        let witness_hex =
            crate::uketori::crypto_digest::compute_l3_hmac_witness(key_slice, &att);
        let witness_bytes = witness_hex.as_bytes();
        if witness_bytes.len() != 64 {
            return BABELEA_ERR_INVALID_LEN;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(witness_bytes.as_ptr(), out_hex_buf, 64);
            *out_hex_buf.add(64) = 0u8;
        }
        BABELEA_OK
    }))
    .unwrap_or(BABELEA_ERR_INTERNAL_PANIC)
}
