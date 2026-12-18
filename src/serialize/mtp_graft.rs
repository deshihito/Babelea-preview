//! Phase 20 (SW6, Issue #160): `MTP × Babelea` Dual-Drafter Tree Grafting Synthesizer
//! & 128-bit Causal Tree-Attention Mask Generator.
//!
//! Combines short-horizon neural Multi-Token Prediction (MTP) lookahead branches
//! (`1..=4` tokens emitted from hidden states) with Babelea's model-free long-range
//! suffix continuation drafter (`DraftTreeArena` or any pluggable infinite-context
//! [`SuffixContinuationSource`]) into a single topologically ordered [`GraftedDraftTree`]
//! (`<= 128` nodes) ready for one-pass parallel tree-attention verification.
//!
//! ## Three Cooperative Modes
//! 1. **Direct Suffix Dominance & Fallback Threshold (`tau_score_q16`)**:
//!    Queries the suffix source on `prefix_tokens`. When suffix match quality meets or
//!    exceeds `tau_score_q16`, allocates primary node budget to long-range suffix
//!    continuations while retaining top MTP branches as deduplicated root siblings.
//!    When suffix match misses or falls below `tau_score_q16` (free-form prose),
//!    preserves 100% of valid MTP branches with zero wasted nodes.
//! 2. **Lookahead Tree Grafting (LoopFill-style)**:
//!    Virtually appends the first `k in {1, 2}` tokens of high-confidence MTP branches
//!    (`[prefix_tokens, mtp[0..k]]`) inside a fixed stack buffer, queries the suffix
//!    source on that extended prefix, and grafts the discovered long-range identifier or
//!    signature continuation subtree directly underneath the MTP lookahead node while
//!    deduplicating shared `(parent, token)` edges.
//! 3. **Modality Boundary Guard (`ModalityPlane`)**:
//!    Enforces `u24` [`ModalityPlane`] transition invariants so unframed discrete
//!    multimodal tokens (`0x10_0000..=0xEF_FFFF`) or invalid sentinels are never
//!    illegally grafted onto mid-word text BPE tokens (`0x00_0000..=0x0F_FFFF`) unless
//!    explicitly permitted via [`ModalityGuardPolicy::AllowUnframedCrossModality`].
//!
//! ## Zero-Allocation & Determinism Guarantees
//! - Zero external crates, zero heap allocations on the synthesis hot path, and pure
//!   fixed-point Q16 integer arithmetic (`65_536 == 1.0`) for bit-exact determinism across
//!   `x86_64`, `aarch64`, and `wasm32-unknown-unknown` (MSRV 1.85).
//! - Every node `idx` in [`GraftedDraftTree`] strictly obeys `node.parent < idx as i16`,
//!   enabling $O(N)$ single-pass construction of 128-bit causal ancestor masks
//!   (`mask[i] = mask[parent] | (1u128 << i)`) for `llama.cpp`, `vLLM`, and `SGLang`
//!   tree-attention kernels.

use crate::fact::TokenId;
pub use crate::serialize::draft_tree::MAX_TREE_NODES;
use crate::serialize::draft_tree::{
    build_continuation_draft_tree_into, build_projected_continuation_draft_tree_into,
    ContinuationDraftTree, DraftNode, DraftTreeArena, DraftTreeConfig, ModalityProjectionRule,
    ModalityVocabProjection, MAX_DRAFT_BRANCH, MAX_DRAFT_DEPTH, MAX_PROJECTION_RULES,
};
use crate::tokenizer::acoustic_rvq::{AUDIO_FINGERPRINT_BASE, AUDIO_RVQ_END};
use crate::tokenizer::multimodal::{
    ModalityPlane, AUDIO_END, AUDIO_START, BBOX_ANCHOR, BSRC_MEDIA_ANCHOR_BASE,
    BSRC_MEDIA_ANCHOR_END, BSRC_MEDIA_REF, EXTERNAL_VQ_BASE, EXTERNAL_VQ_END, EXT_VQ_END,
    EXT_VQ_START, IMG_END, IMG_ROW, IMG_START, MODALITY_SENTINEL, SERIES_END, SERIES_START,
    TIMESERIES_SHAPELET_BASE, TIMESERIES_SHAPELET_END, U24_TOKEN_MAX, VISUAL_PATCH_BASE,
    VISUAL_PATCH_END, VOXEL_END, VOXEL_START,
};
use crate::tokenizer::spatial_morton::{
    BBOX_MORTON_BASE, POINT2D_MORTON_END, VOXEL3D_MORTON_BASE, VOXEL3D_MORTON_END,
};

/// Maximum number of short MTP branches evaluated per synthesis step (`1..=8`).
pub const MAX_MTP_BRANCHES: usize = 8;

/// Maximum token length of a single [`MtpLookaheadBranch`] (`1..=4`).
pub const MAX_MTP_LOOKAHEAD_TOKENS: usize = 4;

/// Maximum MTP lookahead prefix length `k` (`1..=2`) appended for LoopFill-style grafting.
pub const MAX_GRAFT_LOOKAHEAD_K: usize = 2;

/// Stack scratch capacity for `[prefix_tail, mtp[0..k]]` virtual suffix queries.
pub const PREFIX_SCRATCH_CAP: usize = 64;

/// Hard ceiling on total root-to-leaf depth in [`GraftedDraftTree`].
pub const MAX_TOTAL_GRAFT_DEPTH: usize = 32;

/// Hard ceiling on outgoing branches at any node in [`GraftedDraftTree`].
pub const MAX_GRAFT_BRANCH_DEGREE: usize = 16;

/// `1.0` in unsigned Q16 fixed-point representation (`2^16 = 65_536`).
pub const Q16_ONE: u32 = 65_536;

/// Default Q16 threshold (`0.375` = `24_576`) separating Direct Suffix Dominance from
/// free-form prose MTP fallback.
pub const DEFAULT_TAU_SCORE_Q16: u32 = 24_576;

/// Default minimum MTP branch confidence in Q16 (`0.25` = `16_384`) required before
/// issuing virtual lookahead suffix queries on that branch.
pub const DEFAULT_MIN_MTP_GRAFT_CONFIDENCE_Q16: u32 = 16_384;

/// Conditional continuation base probability in Q16 (`0.90` = `58_982`) assigned to
/// deterministic multi-token suffix chains after their anchor token matches.
const INTERNAL_SUFFIX_STEP_BASE_Q16: u32 = 58_982;

/// Sentinel `source_fact_ord` marking nodes that originated purely from neural MTP heads.
pub const MTP_ONLY_FACT_ORD: u16 = u16::MAX;

// ============================================================================
// MTP Input Branch Representation
// ============================================================================

/// One short speculative branch (`1..=4` tokens) emitted by the model's built-in
/// Multi-Token Prediction (MTP) heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpLookaheadBranch {
    /// Speculative lookahead token IDs (`tokens[0..len]`).
    pub tokens: [TokenId; MAX_MTP_LOOKAHEAD_TOKENS],
    /// Number of valid tokens in [`Self::tokens`] (`0..=4`; valid branches have `1..=4`).
    pub len: u8,
    /// Aggregate branch confidence in Q16 fixed-point (`0..=65_536`, where `65_536 == 1.0`).
    pub confidence_q16: u32,
    /// Per-step conditional token confidences in Q16 (`0..=65_536`).
    pub step_confidences_q16: [u32; MAX_MTP_LOOKAHEAD_TOKENS],
}

impl Default for MtpLookaheadBranch {
    #[inline]
    fn default() -> Self {
        Self {
            tokens: [0; MAX_MTP_LOOKAHEAD_TOKENS],
            len: 0,
            confidence_q16: 0,
            step_confidences_q16: [0; MAX_MTP_LOOKAHEAD_TOKENS],
        }
    }
}

impl MtpLookaheadBranch {
    /// Construct an [`MtpLookaheadBranch`] clamping `tokens` to `MAX_MTP_LOOKAHEAD_TOKENS` (`4`)
    /// and `confidence_q16` to `0..=Q16_ONE`.
    #[inline]
    pub fn new(tokens: &[TokenId], confidence_q16: u32) -> Self {
        let take = tokens.len().min(MAX_MTP_LOOKAHEAD_TOKENS);
        let conf = confidence_q16.min(Q16_ONE);
        let mut arr = [0u32; MAX_MTP_LOOKAHEAD_TOKENS];
        let mut steps = [0u32; MAX_MTP_LOOKAHEAD_TOKENS];
        let mut i = 0;
        while i < take {
            arr[i] = tokens[i];
            steps[i] = conf;
            i += 1;
        }
        Self {
            tokens: arr,
            len: take as u8,
            confidence_q16: conf,
            step_confidences_q16: steps,
        }
    }

    /// Strict constructor returning `None` if `tokens` is empty or exceeds
    /// [`MAX_MTP_LOOKAHEAD_TOKENS`] (`4`).
    #[inline]
    pub fn try_new(tokens: &[TokenId], confidence_q16: u32) -> Option<Self> {
        if tokens.is_empty() || tokens.len() > MAX_MTP_LOOKAHEAD_TOKENS {
            return None;
        }
        Some(Self::new(tokens, confidence_q16))
    }

    /// Override per-step conditional confidences in Q16 (`0..=65_536`).
    #[inline]
    pub fn with_step_confidences(mut self, step_confidences_q16: &[u32]) -> Self {
        let n = (self.len as usize)
            .min(MAX_MTP_LOOKAHEAD_TOKENS)
            .min(step_confidences_q16.len());
        let mut i = 0;
        while i < n {
            self.step_confidences_q16[i] = step_confidences_q16[i].min(Q16_ONE);
            i += 1;
        }
        self
    }

    /// Active lookahead token slice (`1..=4` tokens when [`Self::is_valid`]).
    #[inline]
    pub fn tokens(&self) -> &[TokenId] {
        let n = (self.len as usize).min(MAX_MTP_LOOKAHEAD_TOKENS);
        &self.tokens[..n]
    }

    /// Number of lookahead tokens in this branch.
    #[inline]
    pub const fn len(&self) -> usize {
        if (self.len as usize) <= MAX_MTP_LOOKAHEAD_TOKENS {
            self.len as usize
        } else {
            MAX_MTP_LOOKAHEAD_TOKENS
        }
    }

    /// True if this branch carries zero tokens.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// True if `1 <= len <= MAX_MTP_LOOKAHEAD_TOKENS`.
    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.len >= 1 && (self.len as usize) <= MAX_MTP_LOOKAHEAD_TOKENS
    }

    /// Conditional Q16 confidence for token position `step` (`0..len`).
    #[inline]
    pub const fn step_confidence_q16(&self, step: usize) -> u32 {
        if step < MAX_MTP_LOOKAHEAD_TOKENS {
            let s = self.step_confidences_q16[step];
            if s <= Q16_ONE {
                s
            } else {
                Q16_ONE
            }
        } else {
            0
        }
    }
}

// ============================================================================
// Modality Boundary Guard (`ModalityPlane`)
// ============================================================================

/// Cross-modality transition policy enforced when inserting or grafting candidate edges.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ModalityGuardPolicy {
    /// Default policy: permits intra-plane transitions (`TextBpe -> TextBpe`, etc.) and
    /// properly framed transitions through matching [`ModalityPlane::FramingMediaAnchor`]
    /// start/end tags, while blocking all unframed cross-plane jumps (e.g., grafting raw
    /// visual patch or audio RVQ tokens onto mid-word text BPE tokens).
    #[default]
    FramedOnly,
    /// Strictly requires every edge `prev_tok -> next_tok` to remain in the exact same
    /// [`ModalityPlane`], blocking even framed modality transitions.
    StrictSamePlane,
    /// Explicitly opt-in permissive mode allowing transitions across any valid non-sentinel
    /// `u24` planes (`0x00_0000..=0xFF_FFFE`). Sentinel (`0xFF_FFFF`) and out-of-range
    /// IDs (`> 0xFF_FFFF`) remain blocked.
    AllowUnframedCrossModality,
}

/// Classify a [`TokenId`] into its `u24` [`ModalityPlane`], returning `None` if `tok > 0xFF_FFFF`
/// or `tok == MODALITY_SENTINEL` (`0xFF_FFFF`).
#[inline]
pub const fn classify_modality_plane(tok: TokenId) -> Option<ModalityPlane> {
    if tok > U24_TOKEN_MAX || tok == MODALITY_SENTINEL {
        None
    } else {
        ModalityPlane::classify(tok)
    }
}

/// True iff `tok` is a valid non-sentinel `u24` token (`0x00_0000..=0xFF_FFFE`).
#[inline]
pub const fn is_valid_draft_token(tok: TokenId) -> bool {
    tok <= U24_TOKEN_MAX && tok != MODALITY_SENTINEL
}

#[inline]
const fn is_opening_or_standalone_framing(tok: TokenId) -> bool {
    matches!(
        tok,
        IMG_START
            | AUDIO_START
            | BBOX_ANCHOR
            | VOXEL_START
            | SERIES_START
            | EXT_VQ_START
            | BSRC_MEDIA_REF
    ) || (tok >= BSRC_MEDIA_ANCHOR_BASE && tok <= BSRC_MEDIA_ANCHOR_END)
}

#[inline]
const fn is_closing_or_standalone_framing(tok: TokenId) -> bool {
    matches!(
        tok,
        IMG_END | AUDIO_END | VOXEL_END | SERIES_END | EXT_VQ_END | BSRC_MEDIA_REF
    ) || (tok >= BSRC_MEDIA_ANCHOR_BASE && tok <= BSRC_MEDIA_ANCHOR_END)
}

#[inline]
const fn is_legal_framing_to_content(frame_tok: TokenId, content_tok: TokenId) -> bool {
    match frame_tok {
        IMG_START | IMG_ROW => content_tok >= VISUAL_PATCH_BASE && content_tok <= VISUAL_PATCH_END,
        BBOX_ANCHOR => content_tok >= BBOX_MORTON_BASE && content_tok <= POINT2D_MORTON_END,
        AUDIO_START => content_tok >= AUDIO_FINGERPRINT_BASE && content_tok <= AUDIO_RVQ_END,
        VOXEL_START => content_tok >= VOXEL3D_MORTON_BASE && content_tok <= VOXEL3D_MORTON_END,
        SERIES_START => {
            content_tok >= TIMESERIES_SHAPELET_BASE && content_tok <= TIMESERIES_SHAPELET_END
        }
        EXT_VQ_START => content_tok >= EXTERNAL_VQ_BASE && content_tok <= EXTERNAL_VQ_END,
        _ => false,
    }
}

#[inline]
const fn is_legal_content_to_framing(content_tok: TokenId, frame_tok: TokenId) -> bool {
    if content_tok >= VISUAL_PATCH_BASE && content_tok <= VISUAL_PATCH_END {
        matches!(frame_tok, IMG_ROW | IMG_END)
    } else if content_tok >= BBOX_MORTON_BASE && content_tok <= POINT2D_MORTON_END {
        matches!(frame_tok, BBOX_ANCHOR | IMG_END) || is_closing_or_standalone_framing(frame_tok)
    } else if content_tok >= AUDIO_FINGERPRINT_BASE && content_tok <= AUDIO_RVQ_END {
        frame_tok == AUDIO_END
    } else if content_tok >= VOXEL3D_MORTON_BASE && content_tok <= VOXEL3D_MORTON_END {
        frame_tok == VOXEL_END
    } else if content_tok >= TIMESERIES_SHAPELET_BASE && content_tok <= TIMESERIES_SHAPELET_END {
        frame_tok == SERIES_END
    } else if content_tok >= EXTERNAL_VQ_BASE && content_tok <= EXTERNAL_VQ_END {
        frame_tok == EXT_VQ_END
    } else {
        false
    }
}

/// Evaluate whether transitioning from `prev_tok` to `next_tok` obeys `policy`.
#[inline]
pub const fn is_legal_modality_transition(
    prev_tok: TokenId,
    next_tok: TokenId,
    policy: ModalityGuardPolicy,
) -> bool {
    let Some(p_prev) = classify_modality_plane(prev_tok) else {
        return false;
    };
    let Some(p_next) = classify_modality_plane(next_tok) else {
        return false;
    };

    match policy {
        ModalityGuardPolicy::AllowUnframedCrossModality => true,
        ModalityGuardPolicy::StrictSamePlane => p_prev as u8 == p_next as u8,
        ModalityGuardPolicy::FramedOnly => {
            if p_prev as u8 == p_next as u8 {
                return true;
            }
            match (p_prev, p_next) {
                (ModalityPlane::TextBpe, ModalityPlane::FramingMediaAnchor) => {
                    is_opening_or_standalone_framing(next_tok)
                }
                (ModalityPlane::FramingMediaAnchor, ModalityPlane::TextBpe) => {
                    is_closing_or_standalone_framing(prev_tok)
                }
                (
                    ModalityPlane::FramingMediaAnchor,
                    ModalityPlane::VisualSpatial
                    | ModalityPlane::AudioRvq
                    | ModalityPlane::GeometryTimeSeries
                    | ModalityPlane::ExternalVqSlots,
                ) => is_legal_framing_to_content(prev_tok, next_tok),
                (
                    ModalityPlane::VisualSpatial
                    | ModalityPlane::AudioRvq
                    | ModalityPlane::GeometryTimeSeries
                    | ModalityPlane::ExternalVqSlots,
                    ModalityPlane::FramingMediaAnchor,
                ) => is_legal_content_to_framing(prev_tok, next_tok),
                // Block all unframed cross-plane jumps (`TextBpe <-> MultimodalContent` and
                // `MultimodalContent(A) <-> MultimodalContent(B)`).
                _ => false,
            }
        }
    }
}

/// Resolve a token ID (either already in canonical Babelea `u24` space, or in a native
/// multimodal decoder's projected vocabulary space) into its canonical Babelea `u24` [`TokenId`].
///
/// When `projection` is `Some(proj)`, delegates to [`ModalityVocabProjection::from_decoder`],
/// returning `None` fail-closed for unmapped non-text decoder token IDs (`>= text_passthrough_limit`
/// with no matching [`crate::serialize::draft_tree::ModalityProjectionRule`]).
#[inline]
pub fn resolve_projected_babelea_token(
    tok: TokenId,
    projection: Option<&ModalityVocabProjection>,
) -> Option<TokenId> {
    match projection {
        Some(proj) => proj.from_decoder(tok),
        None => Some(tok),
    }
}

const MAX_CANONICAL_PROJECTION_SEGMENTS: usize = MAX_PROJECTION_RULES + 1;

#[inline]
fn canonicalize_vocab_projection_segments(
    proj: &ModalityVocabProjection,
    out: &mut [ModalityProjectionRule; MAX_CANONICAL_PROJECTION_SEGMENTS],
) -> usize {
    let mut n = 0usize;
    let passthrough = proj.text_passthrough_limit();
    if passthrough > 0 {
        out[0] = ModalityProjectionRule::new(0, 0, passthrough);
        n = 1;
    }
    for &rule in proj.rules() {
        if !rule.is_valid() || n >= MAX_CANONICAL_PROJECTION_SEGMENTS {
            continue;
        }
        let mut pos = n;
        while pos > 0 && out[pos - 1].babelea_start > rule.babelea_start {
            out[pos] = out[pos - 1];
            pos -= 1;
        }
        out[pos] = rule;
        n += 1;
    }

    if n <= 1 {
        return n;
    }

    let mut write = 0usize;
    let mut read = 1usize;
    while read < n {
        let prev = out[write];
        let cur = out[read];
        let contiguous_babelea =
            prev.babelea_start.checked_add(prev.len) == Some(cur.babelea_start);
        let contiguous_decoder =
            prev.decoder_start.checked_add(prev.len) == Some(cur.decoder_start);
        if contiguous_babelea && contiguous_decoder {
            if let Some(merged_len) = prev.len.checked_add(cur.len) {
                out[write].len = merged_len;
                read += 1;
                continue;
            }
        }
        write += 1;
        out[write] = cur;
        read += 1;
    }
    write + 1
}

/// Compare two [`ModalityVocabProjection`] tables by their effective bidirectional token-mapping
/// semantics (`to_decoder` / `from_decoder` across all `u32` token IDs), independent of the order
/// in which disjoint [`ModalityProjectionRule`] entries were added (or whether contiguous linear
/// spans were added as split vs merged rules).
#[inline]
pub fn vocab_projections_equivalent(
    a: &ModalityVocabProjection,
    b: &ModalityVocabProjection,
) -> bool {
    if a == b {
        return true;
    }
    let mut segs_a = [ModalityProjectionRule::new(0, 0, 0); MAX_CANONICAL_PROJECTION_SEGMENTS];
    let mut segs_b = [ModalityProjectionRule::new(0, 0, 0); MAX_CANONICAL_PROJECTION_SEGMENTS];
    let len_a = canonicalize_vocab_projection_segments(a, &mut segs_a);
    let len_b = canonicalize_vocab_projection_segments(b, &mut segs_b);
    len_a == len_b && segs_a[..len_a] == segs_b[..len_b]
}

/// Classify a token ID into its canonical Babelea `u24` [`ModalityPlane`], applying inverse
/// [`ModalityVocabProjection`] first whenever `projection` is active.
#[inline]
pub fn classify_projected_modality_plane(
    tok: TokenId,
    projection: Option<&ModalityVocabProjection>,
) -> Option<ModalityPlane> {
    let babelea_tok = resolve_projected_babelea_token(tok, projection)?;
    classify_modality_plane(babelea_tok)
}

/// Evaluate whether transitioning from `prev_tok` to `next_tok` obeys `policy`, reverse-mapping
/// both tokens through `projection` into canonical Babelea `u24` space first when `projection`
/// is `Some`.
///
/// Fails closed (`false`) if either token is unmapped in `projection`, exceeds [`U24_TOKEN_MAX`],
/// or equals [`MODALITY_SENTINEL`].
#[inline]
pub fn is_legal_projected_modality_transition(
    prev_tok: TokenId,
    next_tok: TokenId,
    policy: ModalityGuardPolicy,
    projection: Option<&ModalityVocabProjection>,
) -> bool {
    let Some(b_prev) = resolve_projected_babelea_token(prev_tok, projection) else {
        return false;
    };
    let Some(b_next) = resolve_projected_babelea_token(next_tok, projection) else {
        return false;
    };
    is_legal_modality_transition(b_prev, b_next, policy)
}

#[inline]
fn is_legal_projected_edge(
    context_prev_tok: Option<TokenId>,
    next_tok: TokenId,
    policy: ModalityGuardPolicy,
    projection: Option<&ModalityVocabProjection>,
) -> bool {
    match context_prev_tok {
        Some(prev) => is_legal_projected_modality_transition(prev, next_tok, policy, projection),
        None => {
            let Some(b_next) = resolve_projected_babelea_token(next_tok, projection) else {
                return false;
            };
            let Some(plane) = classify_modality_plane(b_next) else {
                return false;
            };
            match policy {
                ModalityGuardPolicy::FramedOnly => {
                    matches!(plane, ModalityPlane::TextBpe)
                        || (matches!(plane, ModalityPlane::FramingMediaAnchor)
                            && is_opening_or_standalone_framing(b_next))
                }
                ModalityGuardPolicy::StrictSamePlane
                | ModalityGuardPolicy::AllowUnframedCrossModality => true,
            }
        }
    }
}

// ============================================================================
// Pluggable Suffix Continuation Source & Zero-Alloc Proposal Buffer
// ============================================================================

/// Resource bounds passed to [`SuffixContinuationSource::propose_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuffixQueryLimits {
    /// Maximum continuation depth requested (`1..=MAX_TOTAL_GRAFT_DEPTH`).
    pub max_depth: usize,
    /// Maximum branching factor per node (`1..=MAX_GRAFT_BRANCH_DEGREE`).
    pub max_branch: usize,
    /// Maximum candidate nodes requested (`1..=MAX_TREE_NODES`).
    pub max_nodes: usize,
}

/// Caller-owned, fixed-capacity stack buffer populated by a [`SuffixContinuationSource`].
///
/// Mirrors [`ContinuationDraftTree`] node layout while exposing zero-allocation node/chain
/// builders so both Babelea's built-in [`DraftTreeArena`] and external infinite-context
/// FM-index / suffix-automaton drafters can emit candidate subtrees without heap allocations.
#[derive(Clone, Debug)]
pub struct SuffixProposalBuf {
    nodes: [DraftNode; MAX_TREE_NODES],
    len: u16,
    matched_suffix_len: u8,
    score_q16: u32,
}

impl Default for SuffixProposalBuf {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl SuffixProposalBuf {
    /// Construct an empty stack-resident suffix proposal buffer.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            nodes: [DraftNode {
                token: 0,
                parent: -1,
                depth: 0,
                support_count: 0,
                source_fact_ord: 0,
            }; MAX_TREE_NODES],
            len: 0,
            matched_suffix_len: 0,
            score_q16: 0,
        }
    }

    /// Reset the proposal buffer in $O(1)$ time.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
        self.matched_suffix_len = 0;
        self.score_q16 = 0;
    }

    /// Record matched suffix length (`tokens`) and Q16 match quality score (`0..=65_536`).
    #[inline]
    pub fn set_match_meta(&mut self, matched_suffix_len: u8, score_q16: u32) {
        self.matched_suffix_len = matched_suffix_len;
        self.score_q16 = score_q16;
    }

    /// Active slice of proposed continuation nodes in topological order (`parent < idx as i16`).
    #[inline]
    pub fn nodes(&self) -> &[DraftNode] {
        &self.nodes[..self.len as usize]
    }

    /// Number of active candidate nodes in this proposal.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// True if no candidate nodes were proposed.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Matched suffix length reported by the source (`0` on miss).
    #[inline]
    pub const fn matched_suffix_len(&self) -> usize {
        self.matched_suffix_len as usize
    }

    /// Match quality score in Q16 fixed-point (`65_536 == 1.0`).
    #[inline]
    pub const fn score_q16(&self) -> u32 {
        self.score_q16
    }

    /// Append one topologically ordered [`DraftNode`], enforcing `parent == -1` or
    /// `0 <= parent < self.len()` and normalizing `depth` from its parent.
    ///
    /// Returns `Some(node_index)` on success, or `None` if full or `node.parent` is invalid.
    #[inline]
    pub fn push_node(&mut self, mut node: DraftNode) -> Option<u16> {
        let cur_len = self.len as usize;
        if cur_len >= MAX_TREE_NODES
            || node.parent < -1
            || (node.parent as isize) >= (cur_len as isize)
        {
            return None;
        }
        let depth = if node.parent < 0 {
            1u8
        } else {
            self.nodes[node.parent as usize].depth.saturating_add(1)
        };
        node.depth = depth;
        if node.support_count == 0 {
            node.support_count = 1;
        }
        self.nodes[cur_len] = node;
        self.len += 1;
        Some(cur_len as u16)
    }

    /// Append or deduplicate a contiguous token chain starting under `start_parent` (`-1` for root),
    /// returning the final node index reached.
    pub fn push_chain(
        &mut self,
        start_parent: i16,
        tokens: &[TokenId],
        support_count: u16,
        source_fact_ord: u16,
    ) -> Option<i16> {
        if start_parent < -1 || (start_parent as isize) >= (self.len as isize) || tokens.is_empty()
        {
            return None;
        }
        let weight = support_count.max(1);
        let mut cur_parent = start_parent;
        for &tok in tokens {
            let mut found: Option<usize> = None;
            let active_len = self.len as usize;
            let start_scan = if cur_parent < 0 {
                0
            } else {
                (cur_parent as usize) + 1
            };
            let mut i = start_scan;
            while i < active_len {
                if self.nodes[i].parent == cur_parent && self.nodes[i].token == tok {
                    found = Some(i);
                    break;
                }
                i += 1;
            }
            if let Some(existing) = found {
                self.nodes[existing].support_count =
                    self.nodes[existing].support_count.saturating_add(weight);
                if source_fact_ord < self.nodes[existing].source_fact_ord {
                    self.nodes[existing].source_fact_ord = source_fact_ord;
                }
                cur_parent = existing as i16;
            } else {
                let idx = self.push_node(DraftNode {
                    token: tok,
                    parent: cur_parent,
                    depth: 0,
                    support_count: weight,
                    source_fact_ord,
                })?;
                cur_parent = idx as i16;
            }
        }
        Some(cur_parent)
    }

    /// Copy an existing [`ContinuationDraftTree`] directly into this stack buffer.
    #[inline]
    pub fn copy_from_continuation_tree(&mut self, tree: &ContinuationDraftTree, score_q16: u32) {
        let src = tree.nodes();
        let n = src.len().min(MAX_TREE_NODES);
        self.nodes[..n].copy_from_slice(&src[..n]);
        self.len = n as u16;
        self.matched_suffix_len = tree.matched_suffix_len().min(u8::MAX as usize) as u8;
        self.score_q16 = if n == 0 { 0 } else { score_q16 };
    }
}

/// Pluggable zero-allocation suffix continuation source queried by [`MtpGraftSynthesizer`].
pub trait SuffixContinuationSource {
    /// Query `query_prefix` and populate `out` in-place with topologically ordered continuations
    /// and a Q16 match quality score (`out.score_q16()`).
    fn propose_into(
        &self,
        query_prefix: &[TokenId],
        limits: SuffixQueryLimits,
        out: &mut SuffixProposalBuf,
    );

    /// Optional [`ModalityVocabProjection`] pinned on this source (`None` when unprojected or
    /// operating directly in canonical Babelea `u24` token space).
    #[inline]
    fn vocab_projection(&self) -> Option<&ModalityVocabProjection> {
        None
    }

    /// Authoritative [`ModalityVocabProjection`] active on this source, if any.
    ///
    /// Reconciled with [`MtpGraftSynthesizer::vocab_projection`] prior to Stage-1 suffix lookup so
    /// suffix retrieval and [`ModalityPlane`] boundary verification always share one authoritative
    /// vocabulary mapping.
    #[inline]
    fn active_vocab_projection(&self) -> Option<&ModalityVocabProjection> {
        self.vocab_projection()
    }

    /// True when this source stores canonical Babelea `u24` tokens internally and can project
    /// continuations dynamically through a synthesizer-supplied [`ModalityVocabProjection`]
    /// (e.g. unprojected [`DraftTreeArena`] or [`ArenaSuffixSource`]).
    #[inline]
    fn supports_projection_override(&self) -> bool {
        false
    }

    /// True if a wrapped/composite source holds conflicting internal [`ModalityVocabProjection`]
    /// tables.
    #[inline]
    fn has_conflicting_vocab_projection(&self) -> bool {
        false
    }

    /// Projection-aware query entry point invoked by [`MtpGraftSynthesizer`] with the reconciled
    /// authoritative [`ModalityVocabProjection`] for the synthesis step.
    #[inline]
    fn propose_with_projection_into(
        &self,
        query_prefix: &[TokenId],
        projection: Option<&ModalityVocabProjection>,
        limits: SuffixQueryLimits,
        out: &mut SuffixProposalBuf,
    ) {
        let own_proj = self
            .active_vocab_projection()
            .or_else(|| self.vocab_projection());
        if let (Some(src_proj), Some(req_proj)) = (own_proj, projection) {
            if !vocab_projections_equivalent(src_proj, req_proj) {
                out.clear();
                return;
            }
        }
        self.propose_into(query_prefix, limits, out);
    }
}

/// Alias for [`SuffixContinuationSource`].
pub use SuffixContinuationSource as SuffixDraftSource;

/// Compute a deterministic Q16 match quality score (`0..=65_536`) for a [`ContinuationDraftTree`]
/// produced by [`DraftTreeArena`].
///
/// Combines matched suffix length (`2..=8` tokens), continuation depth (`1..=16`), and
/// root evidence support frequency using pure integer arithmetic:
/// - `matched_suffix_len == 0` or empty tree -> `0`
/// - Base score by suffix match length: `2 -> 28_672 (0.4375)`, `3 -> 40_960 (0.625)`,
///   `4 -> 49_152 (0.75)`, `>= 5 -> 55_296 (0.84375)`
/// - Continuation depth bonus: `min(max_depth_reached, 8) * 1_024` (up to `+8_192`)
/// - Evidence support bonus: `min(max_root_support, 4) * 512` (up to `+2_048`)
#[inline]
pub fn compute_arena_match_score_q16(tree: &ContinuationDraftTree) -> u32 {
    if tree.is_empty() || tree.matched_suffix_len() == 0 {
        return 0;
    }
    let base: u32 = match tree.matched_suffix_len() {
        0 | 1 => 16_384,
        2 => 28_672,
        3 => 40_960,
        4 => 49_152,
        _ => 55_296,
    };
    let depth_bonus = (tree.max_depth_reached().min(8) as u32) * 1_024;
    let mut max_root_support = 0u16;
    for node in tree.nodes() {
        if node.parent == -1 && node.support_count > max_root_support {
            max_root_support = node.support_count;
        }
    }
    let support_bonus = (max_root_support.min(4) as u32) * 512;
    base.saturating_add(depth_bonus)
        .saturating_add(support_bonus)
        .min(Q16_ONE)
}

/// Built-in zero-allocation adapter bridging Babelea's [`DraftTreeArena`] directly into
/// [`SuffixContinuationSource`].
#[derive(Clone, Copy, Debug)]
pub struct ArenaSuffixSource<'a> {
    arena: &'a DraftTreeArena,
    base_cfg: DraftTreeConfig,
    projection: Option<&'a ModalityVocabProjection>,
}

impl<'a> ArenaSuffixSource<'a> {
    /// Wrap a [`DraftTreeArena`] with default [`DraftTreeConfig`].
    #[inline]
    pub fn new(arena: &'a DraftTreeArena) -> Self {
        Self {
            arena,
            base_cfg: DraftTreeConfig::default().with_max_nodes(MAX_TREE_NODES),
            projection: None,
        }
    }

    /// Override base [`DraftTreeConfig`] (e.g. custom `min_suffix_len..=max_suffix_len`).
    #[inline]
    pub const fn with_draft_config(mut self, cfg: DraftTreeConfig) -> Self {
        self.base_cfg = cfg;
        self
    }

    /// Attach an optional [`ModalityVocabProjection`] for native multimodal decoder vocabularies.
    #[inline]
    pub const fn with_projection(mut self, projection: &'a ModalityVocabProjection) -> Self {
        self.projection = Some(projection);
        self
    }

    /// Underlying [`DraftTreeArena`] reference.
    #[inline]
    pub const fn arena(&self) -> &'a DraftTreeArena {
        self.arena
    }

    /// Base [`DraftTreeConfig`] upper bounds enforced on every arena query.
    #[inline]
    pub const fn draft_config(&self) -> &DraftTreeConfig {
        &self.base_cfg
    }

    /// Attached [`ModalityVocabProjection`], if configured.
    #[inline]
    pub const fn projection(&self) -> Option<&'a ModalityVocabProjection> {
        self.projection
    }

    fn propose_core(
        &self,
        query_prefix: &[TokenId],
        fallback_projection: Option<&ModalityVocabProjection>,
        limits: SuffixQueryLimits,
        out: &mut SuffixProposalBuf,
    ) {
        out.clear();
        if limits.max_nodes == 0 || limits.max_depth == 0 || limits.max_branch == 0 {
            return;
        }
        let base_depth = self.base_cfg.max_depth.clamp(1, MAX_DRAFT_DEPTH);
        let base_branch = self.base_cfg.max_branch.clamp(1, MAX_DRAFT_BRANCH);
        let base_nodes = self.base_cfg.max_nodes.clamp(1, MAX_TREE_NODES);
        let cfg = self
            .base_cfg
            .with_max_depth(limits.max_depth.min(base_depth))
            .with_max_branch(limits.max_branch.min(base_branch))
            .with_max_nodes(limits.max_nodes.min(base_nodes));

        if let (Some(src_proj), Some(req_proj)) = (self.projection, fallback_projection) {
            if !vocab_projections_equivalent(src_proj, req_proj) {
                return;
            }
        }

        let mut tmp_tree = ContinuationDraftTree::empty();
        match self.projection.or(fallback_projection) {
            Some(proj) => build_projected_continuation_draft_tree_into(
                self.arena,
                query_prefix,
                proj,
                &cfg,
                &mut tmp_tree,
            ),
            None => {
                build_continuation_draft_tree_into(self.arena, query_prefix, &cfg, &mut tmp_tree)
            }
        }
        let score_q16 = compute_arena_match_score_q16(&tmp_tree);
        out.copy_from_continuation_tree(&tmp_tree, score_q16);
    }
}

impl SuffixContinuationSource for ArenaSuffixSource<'_> {
    #[inline]
    fn propose_into(
        &self,
        query_prefix: &[TokenId],
        limits: SuffixQueryLimits,
        out: &mut SuffixProposalBuf,
    ) {
        self.propose_core(query_prefix, None, limits, out);
    }

    #[inline]
    fn vocab_projection(&self) -> Option<&ModalityVocabProjection> {
        self.projection
    }

    #[inline]
    fn active_vocab_projection(&self) -> Option<&ModalityVocabProjection> {
        self.projection
    }

    #[inline]
    fn supports_projection_override(&self) -> bool {
        self.projection.is_none()
    }

    #[inline]
    fn propose_with_projection_into(
        &self,
        query_prefix: &[TokenId],
        projection: Option<&ModalityVocabProjection>,
        limits: SuffixQueryLimits,
        out: &mut SuffixProposalBuf,
    ) {
        self.propose_core(query_prefix, projection, limits, out);
    }
}

/// Zero-allocation wrapper pairing any decoder-space [`SuffixContinuationSource`] (such as a
/// custom closure or external FM-index drafter) with a [`ModalityVocabProjection`] so
/// [`MtpGraftSynthesizer`] evaluates [`ModalityPlane`] guards in canonical Babelea `u24` space.
#[derive(Clone, Copy, Debug)]
pub struct ProjectedSuffixSource<'a, S: ?Sized> {
    source: &'a S,
    projection: &'a ModalityVocabProjection,
}

impl<'a, S: ?Sized> ProjectedSuffixSource<'a, S> {
    /// Pair `source` (operating in native decoder token IDs) with `projection`.
    #[inline]
    pub const fn new(source: &'a S, projection: &'a ModalityVocabProjection) -> Self {
        Self { source, projection }
    }

    /// Underlying suffix continuation source.
    #[inline]
    pub const fn source(&self) -> &'a S {
        self.source
    }

    /// Attached [`ModalityVocabProjection`].
    #[inline]
    pub const fn projection(&self) -> &'a ModalityVocabProjection {
        self.projection
    }
}

impl<S: SuffixContinuationSource + ?Sized> SuffixContinuationSource
    for ProjectedSuffixSource<'_, S>
{
    #[inline]
    fn propose_into(
        &self,
        query_prefix: &[TokenId],
        limits: SuffixQueryLimits,
        out: &mut SuffixProposalBuf,
    ) {
        if self.has_conflicting_vocab_projection() {
            out.clear();
            return;
        }
        self.source
            .propose_with_projection_into(query_prefix, Some(self.projection), limits, out);
    }

    #[inline]
    fn vocab_projection(&self) -> Option<&ModalityVocabProjection> {
        Some(self.projection)
    }

    #[inline]
    fn active_vocab_projection(&self) -> Option<&ModalityVocabProjection> {
        Some(self.projection)
    }

    #[inline]
    fn supports_projection_override(&self) -> bool {
        false
    }

    #[inline]
    fn has_conflicting_vocab_projection(&self) -> bool {
        if self.source.has_conflicting_vocab_projection() {
            return true;
        }
        let inner_proj = self
            .source
            .active_vocab_projection()
            .or_else(|| self.source.vocab_projection());
        match inner_proj {
            Some(inner) => !vocab_projections_equivalent(inner, self.projection),
            None => false,
        }
    }

    #[inline]
    fn propose_with_projection_into(
        &self,
        query_prefix: &[TokenId],
        projection: Option<&ModalityVocabProjection>,
        limits: SuffixQueryLimits,
        out: &mut SuffixProposalBuf,
    ) {
        if self.has_conflicting_vocab_projection() {
            out.clear();
            return;
        }
        if let Some(req_proj) = projection {
            if !vocab_projections_equivalent(req_proj, self.projection) {
                out.clear();
                return;
            }
        }
        self.source
            .propose_with_projection_into(query_prefix, Some(self.projection), limits, out);
    }
}

/// Direct [`SuffixContinuationSource`] implementation for [`DraftTreeArena`] using default
/// [`DraftTreeConfig`] settings, allowing `&arena` to be passed directly to [`MtpGraftSynthesizer`].
impl SuffixContinuationSource for DraftTreeArena {
    #[inline]
    fn propose_into(
        &self,
        query_prefix: &[TokenId],
        limits: SuffixQueryLimits,
        out: &mut SuffixProposalBuf,
    ) {
        ArenaSuffixSource::new(self).propose_into(query_prefix, limits, out);
    }

    #[inline]
    fn supports_projection_override(&self) -> bool {
        true
    }

    #[inline]
    fn propose_with_projection_into(
        &self,
        query_prefix: &[TokenId],
        projection: Option<&ModalityVocabProjection>,
        limits: SuffixQueryLimits,
        out: &mut SuffixProposalBuf,
    ) {
        ArenaSuffixSource::new(self).propose_with_projection_into(
            query_prefix,
            projection,
            limits,
            out,
        );
    }
}

/// Blanket adapter allowing any zero-allocation callback/closure
/// `Fn(&[TokenId], SuffixQueryLimits, &mut SuffixProposalBuf)` to act as a custom
/// infinite-context [`SuffixContinuationSource`].
impl<F> SuffixContinuationSource for F
where
    F: Fn(&[TokenId], SuffixQueryLimits, &mut SuffixProposalBuf),
{
    #[inline]
    fn propose_into(
        &self,
        query_prefix: &[TokenId],
        limits: SuffixQueryLimits,
        out: &mut SuffixProposalBuf,
    ) {
        (self)(query_prefix, limits, out);
    }
}

// ============================================================================
// Configuration & Diagnostics
// ============================================================================

/// Tuning parameters for [`MtpGraftSynthesizer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpGraftConfig {
    /// Minimum Q16 suffix match score (`0..=65_536`) required to activate Direct Suffix Dominance
    /// on `prefix_tokens`. Below this threshold, synthesis routes to free-form MTP fallback.
    pub tau_score_q16: u32,
    /// Minimum Q16 suffix match score required to accept a Lookahead Tree Graft subtree under
    /// `[prefix_tokens, mtp[0..k]]`.
    pub graft_tau_score_q16: u32,
    /// Minimum Q16 confidence required on an [`MtpLookaheadBranch`] before probing lookahead
    /// suffix grafting on its prefix tokens.
    pub min_mtp_graft_confidence_q16: u32,
    /// Hard total node budget in [`GraftedDraftTree`] (`1..=128`).
    pub max_nodes: usize,
    /// Hard total root-to-leaf continuation depth (`1..=32`).
    pub max_total_depth: usize,
    /// Maximum outgoing children at the virtual root (`parent == -1`, `1..=16`).
    pub max_root_branch: usize,
    /// Maximum outgoing children at any internal node (`parent >= 0`, `1..=16`).
    pub max_internal_branch: usize,
    /// Maximum MTP prefix length `k` (`1..=2`) appended during LoopFill-style lookahead grafting.
    pub max_graft_lookahead_k: usize,
    /// Maximum number of top-confidence MTP branches probed for lookahead grafting (`0..=8`).
    pub max_grafted_mtp_branches: usize,
    /// Number of top MTP branches guaranteed reserved root-sibling budget during Direct Suffix
    /// Dominance (`0..=8`).
    pub dominant_mtp_keep_branches: usize,
    /// Enable LoopFill-style `[prefix_tokens, mtp[0..k]]` lookahead tree grafting.
    pub enable_lookahead_grafting: bool,
    /// When `true`, probes all `k in 1..=max_graft_lookahead_k` even after a deeper `k` hits;
    /// when `false` (default), probes from `min(branch.len, max_k)` down to `1` and stops at
    /// the most specific hitting `k` for each branch.
    pub graft_all_lookahead_prefixes: bool,
    /// Cross-modality transition guard policy (`ModalityPlane`).
    pub modality_guard: ModalityGuardPolicy,
}

impl Default for MtpGraftConfig {
    #[inline]
    fn default() -> Self {
        Self {
            tau_score_q16: DEFAULT_TAU_SCORE_Q16,
            graft_tau_score_q16: DEFAULT_TAU_SCORE_Q16,
            min_mtp_graft_confidence_q16: DEFAULT_MIN_MTP_GRAFT_CONFIDENCE_Q16,
            max_nodes: MAX_TREE_NODES,
            max_total_depth: 20,
            max_root_branch: 12,
            max_internal_branch: MAX_MTP_BRANCHES,
            max_graft_lookahead_k: MAX_GRAFT_LOOKAHEAD_K,
            max_grafted_mtp_branches: 4,
            dominant_mtp_keep_branches: 4,
            enable_lookahead_grafting: true,
            graft_all_lookahead_prefixes: false,
            modality_guard: ModalityGuardPolicy::FramedOnly,
        }
    }
}

impl MtpGraftConfig {
    /// Set both `tau_score_q16` and `graft_tau_score_q16` to `tau_q16`.
    #[inline]
    pub const fn with_tau_score_q16(mut self, tau_q16: u32) -> Self {
        self.tau_score_q16 = tau_q16;
        self.graft_tau_score_q16 = tau_q16;
        self
    }

    /// Override `graft_tau_score_q16` independently from direct suffix `tau_score_q16`.
    #[inline]
    pub const fn with_graft_tau_score_q16(mut self, graft_tau_q16: u32) -> Self {
        self.graft_tau_score_q16 = graft_tau_q16;
        self
    }

    /// Set minimum MTP branch confidence required to probe lookahead grafting.
    #[inline]
    pub const fn with_min_mtp_graft_confidence_q16(mut self, min_conf_q16: u32) -> Self {
        self.min_mtp_graft_confidence_q16 = min_conf_q16;
        self
    }

    /// Set maximum total nodes (`1..=128`).
    #[inline]
    pub fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = max_nodes.clamp(1, MAX_TREE_NODES);
        self
    }

    /// Set maximum root-to-leaf continuation depth (`1..=32`).
    #[inline]
    pub fn with_max_total_depth(mut self, max_depth: usize) -> Self {
        self.max_total_depth = max_depth.clamp(1, MAX_TOTAL_GRAFT_DEPTH);
        self
    }

    /// Set maximum outgoing children at the virtual root (`1..=16`).
    #[inline]
    pub fn with_max_root_branch(mut self, max_root_branch: usize) -> Self {
        self.max_root_branch = max_root_branch.clamp(1, MAX_GRAFT_BRANCH_DEGREE);
        self
    }

    /// Set maximum outgoing children at internal nodes (`1..=16`).
    #[inline]
    pub fn with_max_internal_branch(mut self, max_internal_branch: usize) -> Self {
        self.max_internal_branch = max_internal_branch.clamp(1, MAX_GRAFT_BRANCH_DEGREE);
        self
    }

    /// Set maximum MTP lookahead prefix length `k` (`1..=2`) used for virtual suffix queries.
    #[inline]
    pub fn with_max_graft_lookahead_k(mut self, k: usize) -> Self {
        self.max_graft_lookahead_k = k.clamp(1, MAX_GRAFT_LOOKAHEAD_K);
        self
    }

    /// Set maximum top MTP branches probed for lookahead grafting (`0..=8`).
    #[inline]
    pub fn with_max_grafted_mtp_branches(mut self, count: usize) -> Self {
        self.max_grafted_mtp_branches = count.min(MAX_MTP_BRANCHES);
        self
    }

    /// Set number of top MTP sibling branches reserved budget during Direct Suffix Dominance.
    #[inline]
    pub fn with_dominant_mtp_keep_branches(mut self, count: usize) -> Self {
        self.dominant_mtp_keep_branches = count.min(MAX_MTP_BRANCHES);
        self
    }

    /// Toggle LoopFill-style lookahead tree grafting.
    #[inline]
    pub const fn with_lookahead_grafting(mut self, enabled: bool) -> Self {
        self.enable_lookahead_grafting = enabled;
        self
    }

    /// Toggle probing all `k in 1..=max_graft_lookahead_k` vs stopping on most specific hit.
    #[inline]
    pub const fn with_graft_all_lookahead_prefixes(mut self, all: bool) -> Self {
        self.graft_all_lookahead_prefixes = all;
        self
    }

    /// Set [`ModalityGuardPolicy`].
    #[inline]
    pub const fn with_modality_guard(mut self, policy: ModalityGuardPolicy) -> Self {
        self.modality_guard = policy;
        self
    }

    /// Convenience toggle switching between [`ModalityGuardPolicy::AllowUnframedCrossModality`]
    /// (`true`) and [`ModalityGuardPolicy::FramedOnly`] (`false`).
    #[inline]
    pub const fn with_allow_unframed_cross_modality(mut self, allow: bool) -> Self {
        self.modality_guard = if allow {
            ModalityGuardPolicy::AllowUnframedCrossModality
        } else {
            ModalityGuardPolicy::FramedOnly
        };
        self
    }

    #[inline]
    fn sanitized(self) -> Self {
        Self {
            tau_score_q16: self.tau_score_q16,
            graft_tau_score_q16: self.graft_tau_score_q16,
            min_mtp_graft_confidence_q16: self.min_mtp_graft_confidence_q16,
            max_nodes: self.max_nodes.clamp(1, MAX_TREE_NODES),
            max_total_depth: self.max_total_depth.clamp(1, MAX_TOTAL_GRAFT_DEPTH),
            max_root_branch: self.max_root_branch.clamp(1, MAX_GRAFT_BRANCH_DEGREE),
            max_internal_branch: self.max_internal_branch.clamp(1, MAX_GRAFT_BRANCH_DEGREE),
            max_graft_lookahead_k: self.max_graft_lookahead_k.clamp(1, MAX_GRAFT_LOOKAHEAD_K),
            max_grafted_mtp_branches: self.max_grafted_mtp_branches.min(MAX_MTP_BRANCHES),
            dominant_mtp_keep_branches: self.dominant_mtp_keep_branches.min(MAX_MTP_BRANCHES),
            enable_lookahead_grafting: self.enable_lookahead_grafting,
            graft_all_lookahead_prefixes: self.graft_all_lookahead_prefixes,
            modality_guard: self.modality_guard,
        }
    }
}

/// Provenance tag recording which drafter(s) contributed a node in [`GraftedDraftTree`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DraftNodeOrigin {
    /// Emitted solely by a neural [`MtpLookaheadBranch`].
    #[default]
    MtpBranch = 0,
    /// Emitted directly by [`SuffixContinuationSource`] on `prefix_tokens`.
    DirectSuffix = 1,
    /// Emitted by Lookahead Tree Grafting underneath `[prefix_tokens, mtp[0..k]]`.
    GraftedSuffix = 2,
    /// Deduplicated node confirmed by BOTH an [`MtpLookaheadBranch`] and a suffix continuation.
    MergedMtpAndSuffix = 3,
}

/// Active routing decision executed by [`MtpGraftSynthesizer`] for a synthesis step.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GraftRoutingMode {
    /// Neither MTP nor suffix source emitted any valid tokens.
    #[default]
    Empty = 0,
    /// Direct suffix missed or fell below `tau_score_q16`; pure MTP fallback tree preserved.
    MtpFallbackOnly = 1,
    /// Direct suffix missed or fell below `tau_score_q16`, and `>= 1` MTP branch grafted a
    /// long-range suffix continuation subtree.
    MtpWithLookaheadGraft = 2,
    /// Direct suffix met/exceeded `tau_score_q16` and dominated primary budget alongside
    /// deduplicated top MTP sibling branches.
    DirectSuffixDominant = 3,
    /// Both Direct Suffix Dominance and Lookahead Tree Grafting contributed nodes.
    DirectSuffixAndLookaheadGraft = 4,
}

/// Per-step telemetry recorded inside [`GraftedDraftTree`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraftSynthesisStats {
    /// Cooperative routing mode selected for this tree.
    pub routing_mode: GraftRoutingMode,
    /// Q16 score returned by the direct `prefix_tokens` suffix query (`0` on miss).
    pub direct_suffix_score_q16: u32,
    /// Matched suffix length on the direct `prefix_tokens` query (`0` on miss).
    pub direct_suffix_matched_len: u8,
    /// Number of valid MTP branches accepted for synthesis (`0..=8`).
    pub mtp_branches_accepted: u8,
    /// Number of newly allocated nodes originating from MTP branches.
    pub mtp_nodes_emitted: u16,
    /// Number of newly allocated nodes originating from direct suffix dominance.
    pub direct_suffix_nodes_emitted: u16,
    /// Number of newly allocated nodes grafted underneath MTP lookahead prefixes.
    pub grafted_nodes_emitted: u16,
    /// Number of distinct MTP branches that successfully grafted `>= 1` suffix continuation node.
    pub grafted_branch_count: u8,
    /// Number of shared `(parent, token)` edges merged instead of duplicating nodes.
    pub deduplicated_edges: u16,
    /// Number of candidate edges rejected by the [`ModalityPlane`] boundary guard.
    pub modality_blocked_edges: u16,
    /// Number of virtual `[prefix_tokens, mtp[0..k]]` lookahead suffix queries issued.
    pub lookahead_queries_issued: u8,
}

/// Structural invariant violation reported by [`compute_causal_attention_masks`] or
/// [`GraftedDraftTree::validate_invariants`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraftMaskError {
    /// Input slice exceeded [`MAX_TREE_NODES`] (`128`).
    ExceedsMaxNodes { count: usize },
    /// `node.parent` violated `parent >= -1 && parent < idx as i16` (non-topological or cyclic).
    NonTopologicalParent { node_idx: usize, parent: i16 },
    /// `node.depth` did not match `1` (root child) or `nodes[parent].depth + 1`.
    InvalidDepth {
        node_idx: usize,
        expected: u8,
        actual: u8,
    },
    /// Stored 128-bit causal mask at `node_idx` disagreed with `mask[parent] | (1u128 << node_idx)`.
    MaskMismatch {
        node_idx: usize,
        expected: u128,
        actual: u128,
    },
    /// Unused mask slot `node_idx >= len` was non-zero.
    NonZeroTrailingMask { node_idx: usize, actual: u128 },
    /// Duplicate `(parent, token)` sibling edge detected under the same parent.
    DuplicateSiblingEdge {
        parent: i16,
        first_idx: usize,
        duplicate_idx: usize,
        token: TokenId,
    },
}

/// Pre-synthesis validation error returned by [`MtpGraftSynthesizer::try_synthesize`],
/// [`MtpGraftSynthesizer::try_synthesize_into`], and
/// [`MtpGraftSynthesizer::try_synthesize_with_scratch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpGraftError {
    /// [`MtpGraftSynthesizer`] and [`SuffixContinuationSource`] were configured with
    /// conflicting [`ModalityVocabProjection`] mappings (or a wrapped source hierarchy
    /// contained disagreeing projections).
    ConflictingVocabProjection,
}

impl core::fmt::Display for MtpGraftError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ConflictingVocabProjection => f.write_str(
                "conflicting ModalityVocabProjection between MtpGraftSynthesizer and SuffixContinuationSource",
            ),
        }
    }
}

/// Validate strict topological ordering (`node.parent < idx as i16`), acyclic depths, and
/// compute in $O(N)$ the 128-bit causal tree-attention ancestor bitmasks for `nodes`:
///
/// `out_masks[i] = (if parent < 0 { 0 } else { out_masks[parent] }) | (1u128 << i)`
///
/// Trailing entries `out_masks[nodes.len()..MAX_TREE_NODES]` are zeroed so GPU/SIMD kernels
/// reading the full 128-row mask block never observe stale bits.
pub fn compute_causal_attention_masks(
    nodes: &[DraftNode],
    out_masks: &mut [u128; MAX_TREE_NODES],
) -> Result<usize, GraftMaskError> {
    let n = nodes.len();
    if n > MAX_TREE_NODES {
        return Err(GraftMaskError::ExceedsMaxNodes { count: n });
    }
    let mut i = 0;
    while i < n {
        let node = &nodes[i];
        if node.parent < -1 || (node.parent as isize) >= (i as isize) {
            return Err(GraftMaskError::NonTopologicalParent {
                node_idx: i,
                parent: node.parent,
            });
        }
        let expected_depth = if node.parent < 0 {
            1u8
        } else {
            nodes[node.parent as usize].depth.saturating_add(1)
        };
        if node.depth != expected_depth {
            return Err(GraftMaskError::InvalidDepth {
                node_idx: i,
                expected: expected_depth,
                actual: node.depth,
            });
        }
        let self_bit = 1u128 << i;
        out_masks[i] = if node.parent < 0 {
            self_bit
        } else {
            out_masks[node.parent as usize] | self_bit
        };
        i += 1;
    }
    while i < MAX_TREE_NODES {
        out_masks[i] = 0;
        i += 1;
    }
    Ok(n)
}

// ============================================================================
// Unified Grafted Draft Tree (`<= 128` Nodes + 128-bit Causal Masks)
// ============================================================================

/// Zero-heap-allocation unified `MTP × Babelea` speculative draft tree (`<= 128` nodes)
/// with precomputed 128-bit causal tree-attention ancestor masks.
#[derive(Clone, Debug)]
pub struct GraftedDraftTree {
    nodes: [DraftNode; MAX_TREE_NODES],
    origins: [DraftNodeOrigin; MAX_TREE_NODES],
    step_probs_q16: [u32; MAX_TREE_NODES],
    causal_masks: [u128; MAX_TREE_NODES],
    first_child: [i16; MAX_TREE_NODES + 1],
    next_sibling: [i16; MAX_TREE_NODES],
    child_count: [u8; MAX_TREE_NODES + 1],
    len: u16,
    max_depth_reached: u8,
    stats: GraftSynthesisStats,
}

impl Default for GraftedDraftTree {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl PartialEq for GraftedDraftTree {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len
            && self.max_depth_reached == other.max_depth_reached
            && self.stats == other.stats
            && self.nodes() == other.nodes()
            && self.origins() == other.origins()
            && self.step_probs_q16() == other.step_probs_q16()
            && self.causal_masks() == other.causal_masks()
    }
}

impl Eq for GraftedDraftTree {}

impl GraftedDraftTree {
    /// Construct an empty stack-resident [`GraftedDraftTree`] with zero heap allocations.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            nodes: [DraftNode {
                token: 0,
                parent: -1,
                depth: 0,
                support_count: 0,
                source_fact_ord: 0,
            }; MAX_TREE_NODES],
            origins: [DraftNodeOrigin::MtpBranch; MAX_TREE_NODES],
            step_probs_q16: [0; MAX_TREE_NODES],
            causal_masks: [0; MAX_TREE_NODES],
            first_child: [-1; MAX_TREE_NODES + 1],
            next_sibling: [-1; MAX_TREE_NODES],
            child_count: [0; MAX_TREE_NODES + 1],
            len: 0,
            max_depth_reached: 0,
            stats: GraftSynthesisStats {
                routing_mode: GraftRoutingMode::Empty,
                direct_suffix_score_q16: 0,
                direct_suffix_matched_len: 0,
                mtp_branches_accepted: 0,
                mtp_nodes_emitted: 0,
                direct_suffix_nodes_emitted: 0,
                grafted_nodes_emitted: 0,
                grafted_branch_count: 0,
                deduplicated_edges: 0,
                modality_blocked_edges: 0,
                lookahead_queries_issued: 0,
            },
        }
    }

    /// Reset the tree in $O(\text{prev\_len})$ time, keeping unused causal mask entries zeroed.
    #[inline]
    pub fn clear(&mut self) {
        let prev = self.len as usize;
        let mut i = 0;
        while i < prev {
            self.causal_masks[i] = 0;
            self.first_child[i] = -1;
            self.next_sibling[i] = -1;
            self.child_count[i] = 0;
            i += 1;
        }
        self.first_child[MAX_TREE_NODES] = -1;
        self.child_count[MAX_TREE_NODES] = 0;
        self.len = 0;
        self.max_depth_reached = 0;
        self.stats = GraftSynthesisStats::default();
    }

    /// Active topologically ordered [`DraftNode`] slice (`0..len`), directly compatible with
    /// [`ContinuationDraftTree::nodes`].
    #[inline]
    pub fn nodes(&self) -> &[DraftNode] {
        &self.nodes[..self.len as usize]
    }

    /// Provenance tags parallel to [`Self::nodes`].
    #[inline]
    pub fn origins(&self) -> &[DraftNodeOrigin] {
        &self.origins[..self.len as usize]
    }

    /// Provenance tag of `node_idx`, or `None` if `node_idx >= len`.
    #[inline]
    pub fn node_origin(&self, node_idx: usize) -> Option<DraftNodeOrigin> {
        if node_idx < (self.len as usize) {
            Some(self.origins[node_idx])
        } else {
            None
        }
    }

    /// Conditional step acceptance probability estimates in Q16 parallel to [`Self::nodes`].
    #[inline]
    pub fn step_probs_q16(&self) -> &[u32] {
        &self.step_probs_q16[..self.len as usize]
    }

    /// Active slice of 128-bit causal tree-attention masks (`&[u128]` of length `self.len()`).
    #[inline]
    pub fn causal_masks(&self) -> &[u128] {
        &self.causal_masks[..self.len as usize]
    }

    /// Full 128-row causal tree-attention mask buffer (`&[u128; 128]`, zero-padded past `len`)
    /// ready for `llama.cpp` / `vLLM` / `SGLang` verification kernels.
    #[inline]
    pub const fn causal_masks_full(&self) -> &[u128; MAX_TREE_NODES] {
        &self.causal_masks
    }

    /// $O(1)$ lookup of the 128-bit causal ancestor mask for `node_idx` (`0` if out of bounds).
    ///
    /// Bit `j` is `1` iff node `j` lies on the root-to-`node_idx` path (inclusive).
    #[inline]
    pub const fn attention_ancestor_mask(&self, node_idx: usize) -> u128 {
        if node_idx < (self.len as usize) {
            self.causal_masks[node_idx]
        } else {
            0
        }
    }

    /// Number of candidate nodes in the synthesized draft tree (`0..=128`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// True if the synthesized draft tree has zero candidate nodes.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Maximum 1-based continuation depth reached across all emitted nodes.
    #[inline]
    pub const fn max_depth_reached(&self) -> usize {
        self.max_depth_reached as usize
    }

    /// Cooperative routing decision executed to produce this tree.
    #[inline]
    pub const fn routing_mode(&self) -> GraftRoutingMode {
        self.stats.routing_mode
    }

    /// Detailed synthesis & grafting telemetry for this tree.
    #[inline]
    pub const fn stats(&self) -> &GraftSynthesisStats {
        &self.stats
    }

    /// Iterate `(node_index, &DraftNode)` for direct children of `parent_idx` (`-1` for root).
    pub fn children_of(&self, parent_idx: i16) -> impl Iterator<Item = (usize, &DraftNode)> {
        self.nodes()
            .iter()
            .enumerate()
            .filter(move |(_, n)| n.parent == parent_idx)
    }

    /// Reconstruct the root-to-`node_idx` token sequence into a caller-provided stack buffer,
    /// returning the path length (`0` if `node_idx >= self.len()`).
    pub fn extract_path_tokens(
        &self,
        node_idx: usize,
        out_buf: &mut [TokenId; MAX_TOTAL_GRAFT_DEPTH],
    ) -> usize {
        if node_idx >= (self.len as usize) {
            return 0;
        }
        let depth = self.nodes[node_idx].depth as usize;
        if depth == 0 || depth > MAX_TOTAL_GRAFT_DEPTH {
            return 0;
        }
        let mut cur = node_idx as i16;
        let mut pos = depth;
        while cur >= 0 && pos > 0 {
            pos -= 1;
            let idx = cur as usize;
            out_buf[pos] = self.nodes[idx].token;
            cur = self.nodes[idx].parent;
        }
        depth
    }

    /// Lossless greedy tree-verification oracle identical to
    /// [`ContinuationDraftTree::verify_greedy_continuation`]: walks the draft tree from
    /// `parent = -1` matching `oracle_continuation` token-by-token and returns the number
    /// of consecutively accepted draft tokens.
    pub fn verify_greedy_continuation(&self, oracle_continuation: &[TokenId]) -> usize {
        let active = self.nodes();
        if active.is_empty() || oracle_continuation.is_empty() {
            return 0;
        }
        let mut cur_parent: i16 = -1;
        let mut accepted = 0usize;
        for &target_tok in oracle_continuation {
            let p_slot = if cur_parent < 0 {
                MAX_TREE_NODES
            } else {
                cur_parent as usize
            };
            let mut ci = self.first_child[p_slot];
            let mut next_parent: Option<i16> = None;
            while ci >= 0 {
                let idx = ci as usize;
                if active[idx].token == target_tok {
                    next_parent = Some(ci);
                    break;
                }
                ci = self.next_sibling[idx];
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

    /// Compute the expected number of accepted speculative draft tokens in Q16 fixed-point
    /// (`65_536 == 1.0` expected token) over the entire tree in $O(N)$ time with zero floats.
    ///
    /// Sibling conditional step probabilities under each parent are normalized whenever their
    /// sum exceeds `1.0` (`Q16_ONE`) so mutually exclusive next-token branches form a valid
    /// sub-probability distribution before accumulating cumulative root-to-node acceptance
    /// probabilities $\sum_i \prod_{u \in \text{anc}(i)} p(u \mid \text{parent}(u))$.
    pub fn expected_accepted_tokens_q16(&self) -> u32 {
        let n = self.len as usize;
        if n == 0 {
            return 0;
        }
        let mut child_prob_sum = [0u64; MAX_TREE_NODES + 1];
        let mut i = 0;
        while i < n {
            let p_slot = if self.nodes[i].parent < 0 {
                MAX_TREE_NODES
            } else {
                self.nodes[i].parent as usize
            };
            child_prob_sum[p_slot] += self.step_probs_q16[i] as u64;
            i += 1;
        }

        let mut path_prob_q16 = [0u32; MAX_TREE_NODES];
        let mut total_expected_q16: u64 = 0;
        let mut idx = 0;
        while idx < n {
            let parent = self.nodes[idx].parent;
            let (p_slot, parent_path_q16) = if parent < 0 {
                (MAX_TREE_NODES, Q16_ONE as u64)
            } else {
                (parent as usize, path_prob_q16[parent as usize] as u64)
            };
            let raw_step = self.step_probs_q16[idx] as u64;
            let sum_siblings = child_prob_sum[p_slot];
            let norm_step_q16 = if sum_siblings > (Q16_ONE as u64) {
                (raw_step * (Q16_ONE as u64)) / sum_siblings
            } else {
                raw_step
            };
            let node_path = ((parent_path_q16 * norm_step_q16) >> 16) as u32;
            path_prob_q16[idx] = node_path;
            total_expected_q16 = total_expected_q16.saturating_add(node_path as u64);
            idx += 1;
        }
        total_expected_q16.min(u32::MAX as u64) as u32
    }

    /// Audit all topological, depth, uniqueness, and 128-bit causal attention mask invariants.
    pub fn validate_invariants(&self) -> Result<(), GraftMaskError> {
        let n = self.len as usize;
        if n > MAX_TREE_NODES {
            return Err(GraftMaskError::ExceedsMaxNodes { count: n });
        }
        let mut expected_masks = [0u128; MAX_TREE_NODES];
        compute_causal_attention_masks(self.nodes(), &mut expected_masks)?;

        let mut i = 0;
        while i < n {
            if self.causal_masks[i] != expected_masks[i] {
                return Err(GraftMaskError::MaskMismatch {
                    node_idx: i,
                    expected: expected_masks[i],
                    actual: self.causal_masks[i],
                });
            }
            // Verify sibling `(parent, token)` uniqueness.
            let mut j = 0;
            while j < i {
                if self.nodes[j].parent == self.nodes[i].parent
                    && self.nodes[j].token == self.nodes[i].token
                {
                    return Err(GraftMaskError::DuplicateSiblingEdge {
                        parent: self.nodes[i].parent,
                        first_idx: j,
                        duplicate_idx: i,
                        token: self.nodes[i].token,
                    });
                }
                j += 1;
            }
            i += 1;
        }
        while i < MAX_TREE_NODES {
            if self.causal_masks[i] != 0 {
                return Err(GraftMaskError::NonZeroTrailingMask {
                    node_idx: i,
                    actual: self.causal_masks[i],
                });
            }
            i += 1;
        }
        Ok(())
    }

    #[inline]
    fn find_existing_child(&self, parent_idx: i16, token: TokenId) -> Option<usize> {
        let p_slot = if parent_idx < 0 {
            MAX_TREE_NODES
        } else {
            parent_idx as usize
        };
        let mut ci = self.first_child[p_slot];
        while ci >= 0 {
            let idx = ci as usize;
            if self.nodes[idx].token == token {
                return Some(idx);
            }
            ci = self.next_sibling[idx];
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn insert_or_merge_child(
        &mut self,
        parent_idx: i16,
        context_prev_tok: Option<TokenId>,
        token: TokenId,
        support_count: u16,
        source_fact_ord: u16,
        origin: DraftNodeOrigin,
        step_prob_q16: u32,
        cfg: &MtpGraftConfig,
        vocab_projection: Option<&ModalityVocabProjection>,
        hard_node_cap: usize,
    ) -> Option<usize> {
        // 1) Modality boundary guard (`ModalityPlane`) & valid non-sentinel `u24` check
        //    (reverse-mapped to canonical Babelea `u24` space when `vocab_projection` is active).
        let modality_ok = is_legal_projected_edge(
            context_prev_tok,
            token,
            cfg.modality_guard,
            vocab_projection,
        );
        if !modality_ok {
            self.stats.modality_blocked_edges = self.stats.modality_blocked_edges.saturating_add(1);
            return None;
        }

        // 2) Topological & depth guard (`parent_idx < self.len as i16`).
        let cur_len = self.len as usize;
        if parent_idx < -1 || (parent_idx as isize) >= (cur_len as isize) {
            return None;
        }
        let new_depth = if parent_idx < 0 {
            1u8
        } else {
            self.nodes[parent_idx as usize].depth.saturating_add(1)
        };
        if (new_depth as usize) > cfg.max_total_depth {
            return None;
        }

        // 3) O(degree) sibling scan for `(parent_idx, token)` edge deduplication.
        let p_slot = if parent_idx < 0 {
            MAX_TREE_NODES
        } else {
            parent_idx as usize
        };
        let mut ci = self.first_child[p_slot];
        while ci >= 0 {
            let idx = ci as usize;
            if self.nodes[idx].token == token {
                self.stats.deduplicated_edges = self.stats.deduplicated_edges.saturating_add(1);
                if origin != DraftNodeOrigin::MtpBranch {
                    self.nodes[idx].support_count = self.nodes[idx]
                        .support_count
                        .saturating_add(support_count.max(1));
                    if source_fact_ord < self.nodes[idx].source_fact_ord {
                        self.nodes[idx].source_fact_ord = source_fact_ord;
                    }
                }
                let prev_origin = self.origins[idx];
                if (prev_origin == DraftNodeOrigin::MtpBranch
                    && origin != DraftNodeOrigin::MtpBranch)
                    || (prev_origin != DraftNodeOrigin::MtpBranch
                        && origin == DraftNodeOrigin::MtpBranch)
                {
                    self.origins[idx] = DraftNodeOrigin::MergedMtpAndSuffix;
                }
                let clamped_prob = step_prob_q16.min(Q16_ONE);
                if clamped_prob > self.step_probs_q16[idx] {
                    self.step_probs_q16[idx] = clamped_prob;
                }
                return Some(idx);
            }
            ci = self.next_sibling[idx];
        }

        // 4) Budget & branching degree caps for newly allocated nodes.
        let max_branch = if parent_idx < 0 {
            cfg.max_root_branch
        } else {
            cfg.max_internal_branch
        };
        if cur_len >= hard_node_cap.min(cfg.max_nodes)
            || (self.child_count[p_slot] as usize) >= max_branch
        {
            return None;
        }

        // 5) Emit topologically ordered node + O(1) 128-bit causal tree-attention mask.
        let new_idx = cur_len;
        self.nodes[new_idx] = DraftNode {
            token,
            parent: parent_idx,
            depth: new_depth,
            support_count: if origin == DraftNodeOrigin::MtpBranch {
                support_count
            } else {
                support_count.max(1)
            },
            source_fact_ord,
        };
        self.origins[new_idx] = origin;
        self.step_probs_q16[new_idx] = step_prob_q16.min(Q16_ONE);

        let self_bit = 1u128 << new_idx;
        self.causal_masks[new_idx] = if parent_idx < 0 {
            self_bit
        } else {
            self.causal_masks[parent_idx as usize] | self_bit
        };

        if self.first_child[p_slot] < 0 {
            self.first_child[p_slot] = new_idx as i16;
        } else {
            let mut tail = self.first_child[p_slot] as usize;
            while self.next_sibling[tail] >= 0 {
                tail = self.next_sibling[tail] as usize;
            }
            self.next_sibling[tail] = new_idx as i16;
        }
        self.child_count[p_slot] += 1;
        self.len += 1;
        if new_depth > self.max_depth_reached {
            self.max_depth_reached = new_depth;
        }

        match origin {
            DraftNodeOrigin::MtpBranch => {
                self.stats.mtp_nodes_emitted = self.stats.mtp_nodes_emitted.saturating_add(1);
            }
            DraftNodeOrigin::DirectSuffix => {
                self.stats.direct_suffix_nodes_emitted =
                    self.stats.direct_suffix_nodes_emitted.saturating_add(1);
            }
            DraftNodeOrigin::GraftedSuffix => {
                self.stats.grafted_nodes_emitted =
                    self.stats.grafted_nodes_emitted.saturating_add(1);
            }
            DraftNodeOrigin::MergedMtpAndSuffix => {}
        }

        Some(new_idx)
    }

    /// Graft an entire [`SuffixProposalBuf`] underneath `anchor_parent` (`-1` for direct root
    /// suffix tree, or `>= 0` for an MTP lookahead node), returning how many nodes were newly
    /// inserted or deduplicated.
    #[allow(clippy::too_many_arguments)]
    fn graft_proposal_subtree(
        &mut self,
        anchor_parent: i16,
        root_prev_tok: Option<TokenId>,
        proposal: &SuffixProposalBuf,
        origin: DraftNodeOrigin,
        cfg: &MtpGraftConfig,
        vocab_projection: Option<&ModalityVocabProjection>,
        hard_node_cap: usize,
        mut root_reservation: Option<RootBranchReservation<'_>>,
        local_to_tree: &mut [i16; MAX_TREE_NODES],
    ) -> usize {
        let p_nodes = proposal.nodes();
        let m = p_nodes.len();
        if m == 0 {
            return 0;
        }

        // Precompute local sibling support totals for empirical step probability attribution.
        let mut sibling_support_sum = [0u32; MAX_TREE_NODES + 1];
        let mut idx = 0;
        while idx < m {
            let lp = p_nodes[idx].parent;
            if lp >= -1 && (lp as isize) < (idx as isize) {
                let slot = if lp < 0 { MAX_TREE_NODES } else { lp as usize };
                sibling_support_sum[slot] = sibling_support_sum[slot]
                    .saturating_add(p_nodes[idx].support_count.max(1) as u32);
            }
            local_to_tree[idx] = -1;
            idx += 1;
        }

        let base_root_score_q16 = proposal.score_q16().min(Q16_ONE) as u64;
        let base_internal_q16 = (INTERNAL_SUFFIX_STEP_BASE_Q16 as u64).max(base_root_score_q16);
        let mut attached_or_merged = 0usize;

        let mut s_idx = 0;
        while s_idx < m {
            let sub = p_nodes[s_idx];
            // Defensively enforce strict topological order on custom suffix sources.
            if sub.parent < -1 || (sub.parent as isize) >= (s_idx as isize) {
                s_idx += 1;
                continue;
            }
            let (target_parent, prev_tok, lp_slot, base_q16) = if sub.parent < 0 {
                let p_tok = if anchor_parent < 0 {
                    root_prev_tok
                } else {
                    Some(self.nodes[anchor_parent as usize].token)
                };
                (anchor_parent, p_tok, MAX_TREE_NODES, base_root_score_q16)
            } else {
                let mapped = local_to_tree[sub.parent as usize];
                if mapped < 0 {
                    s_idx += 1;
                    continue;
                }
                (
                    mapped,
                    Some(self.nodes[mapped as usize].token),
                    sub.parent as usize,
                    base_internal_q16,
                )
            };

            // Enforce root branch slot reservation AND dynamic `uninserted_guaranteed_mtp_roots`
            // node reservation so earlier multi-token suffix continuations (e.g. `[30, 31, 32, 33]`
            // ahead of `[40]`) never starve guaranteed MTP root tokens before they are actually
            // inserted into `self`.
            let mut is_unreserved_new_root = false;
            let mut effective_node_cap = hard_node_cap;
            if let Some(ref mut res) = root_reservation {
                let is_root_candidate = target_parent < 0 && sub.parent < 0;
                if is_root_candidate
                    && self.find_existing_child(-1, sub.token).is_none()
                    && !res.guaranteed_roots.contains(&sub.token)
                {
                    if res.unreserved_used >= res.extra_unreserved_cap {
                        s_idx += 1;
                        continue;
                    }
                    is_unreserved_new_root = true;
                }
                let fulfills_pending_mtp_root =
                    is_root_candidate && res.contains_pending_mtp_root(sub.token);
                let held_for_future_mtp = res.tail_node_reserve
                    + if fulfills_pending_mtp_root {
                        res.pending_mtp_roots_len().saturating_sub(1)
                    } else {
                        res.pending_mtp_roots_len()
                    };
                effective_node_cap =
                    hard_node_cap.min(cfg.max_nodes.saturating_sub(held_for_future_mtp));
            }

            let denom = sibling_support_sum[lp_slot].max(1) as u64;
            let weight = sub.support_count.max(1) as u64;
            let step_prob_q16 = ((base_q16 * weight) / denom).clamp(1, Q16_ONE as u64) as u32;

            let before_root_deg = self.child_count[MAX_TREE_NODES];
            if let Some(tree_idx) = self.insert_or_merge_child(
                target_parent,
                prev_tok,
                sub.token,
                sub.support_count.max(1),
                sub.source_fact_ord,
                origin,
                step_prob_q16,
                cfg,
                vocab_projection,
                effective_node_cap,
            ) {
                if let Some(ref mut res) = root_reservation {
                    if target_parent < 0 && sub.parent < 0 {
                        // Release the 1 reserved root node slot ONLY now that `sub.token` has
                        // actually been inserted at depth 1 (root) in `GraftedDraftTree`.
                        res.mark_root_inserted(sub.token);
                        if is_unreserved_new_root
                            && self.child_count[MAX_TREE_NODES] > before_root_deg
                        {
                            res.unreserved_used += 1;
                        }
                    }
                }
                local_to_tree[s_idx] = tree_idx as i16;
                attached_or_merged += 1;
            }
            s_idx += 1;
        }

        attached_or_merged
    }
}

#[derive(Debug)]
struct RootBranchReservation<'a> {
    guaranteed_roots: &'a [TokenId],
    extra_unreserved_cap: usize,
    unreserved_used: usize,
    pending_mtp_roots: &'a mut [TokenId; MAX_MTP_BRANCHES],
    pending_mtp_roots_len: &'a mut usize,
    tail_node_reserve: usize,
}

impl RootBranchReservation<'_> {
    #[inline]
    fn pending_mtp_roots_len(&self) -> usize {
        *self.pending_mtp_roots_len
    }

    #[inline]
    fn contains_pending_mtp_root(&self, tok: TokenId) -> bool {
        let n = *self.pending_mtp_roots_len;
        self.pending_mtp_roots[..n].contains(&tok)
    }

    #[inline]
    fn mark_root_inserted(&mut self, tok: TokenId) {
        remove_pending_token(self.pending_mtp_roots, self.pending_mtp_roots_len, tok);
    }
}

#[inline]
fn remove_pending_token(
    buf: &mut [TokenId; MAX_MTP_BRANCHES],
    len: &mut usize,
    tok: TokenId,
) -> bool {
    let n = *len;
    let mut i = 0;
    while i < n {
        if buf[i] == tok {
            let mut j = i;
            while j + 1 < n {
                buf[j] = buf[j + 1];
                j += 1;
            }
            *len = n - 1;
            return true;
        }
        i += 1;
    }
    false
}

// ============================================================================
// Caller-Owned Hot-Path Scratch & Dual-Drafter Synthesizer
// ============================================================================

/// Reusable stack-resident workspace for zero-heap-allocation [`MtpGraftSynthesizer`] execution.
#[derive(Clone, Debug)]
pub struct MtpGraftScratch {
    proposal_buf: SuffixProposalBuf,
    prefix_scratch: [TokenId; PREFIX_SCRATCH_CAP],
    local_to_tree: [i16; MAX_TREE_NODES],
    mtp_tip_indices: [[i16; MAX_MTP_LOOKAHEAD_TOKENS]; MAX_MTP_BRANCHES],
}

impl Default for MtpGraftScratch {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl MtpGraftScratch {
    /// Construct a new stack-resident scratch workspace with zero heap allocations.
    #[inline]
    pub const fn new() -> Self {
        Self {
            proposal_buf: SuffixProposalBuf::empty(),
            prefix_scratch: [0; PREFIX_SCRATCH_CAP],
            local_to_tree: [-1; MAX_TREE_NODES],
            mtp_tip_indices: [[-1; MAX_MTP_LOOKAHEAD_TOKENS]; MAX_MTP_BRANCHES],
        }
    }
}

/// Zero-heap-allocation `MTP × Babelea` Dual-Drafter Tree Grafting Synthesizer.
#[derive(Clone, Copy, Debug, Default)]
pub struct MtpGraftSynthesizer {
    cfg: MtpGraftConfig,
    vocab_projection: Option<ModalityVocabProjection>,
}

impl MtpGraftSynthesizer {
    /// Create a synthesizer with the given [`MtpGraftConfig`].
    #[inline]
    pub fn new(cfg: MtpGraftConfig) -> Self {
        Self {
            cfg: cfg.sanitized(),
            vocab_projection: None,
        }
    }

    /// Attach a [`ModalityVocabProjection`] so native multimodal decoder token IDs in
    /// `prefix_tokens`, `mtp_branches`, and `suffix_source` proposals are reverse-mapped into
    /// canonical Babelea `u24` token IDs before evaluating [`ModalityPlane`] boundary guards.
    #[inline]
    pub const fn with_projection(mut self, projection: &ModalityVocabProjection) -> Self {
        self.vocab_projection = Some(*projection);
        self
    }

    /// Attach an owned [`ModalityVocabProjection`] by value.
    #[inline]
    pub const fn with_vocab_projection(mut self, projection: ModalityVocabProjection) -> Self {
        self.vocab_projection = Some(projection);
        self
    }

    /// Clear any synthesizer-level [`ModalityVocabProjection`].
    #[inline]
    pub const fn without_projection(mut self) -> Self {
        self.vocab_projection = None;
        self
    }

    /// Active sanitized configuration.
    #[inline]
    pub const fn config(&self) -> &MtpGraftConfig {
        &self.cfg
    }

    /// Active synthesizer-level [`ModalityVocabProjection`], if configured.
    #[inline]
    pub const fn vocab_projection(&self) -> Option<&ModalityVocabProjection> {
        self.vocab_projection.as_ref()
    }

    /// Reconcile synthesizer-level and source-level [`ModalityVocabProjection`] settings into a
    /// single authoritative projection prior to Stage-1 suffix lookup:
    /// - If only `suffix_source` specifies a projection, adopts that source projection for all
    ///   [`ModalityPlane`] boundary checks.
    /// - If only `self` specifies a projection, uses it to project unprojected [`DraftTreeArena`] /
    ///   [`ArenaSuffixSource`] queries and to validate decoder token IDs.
    /// - If both specify projections and they differ (or `suffix_source` wraps conflicting inner
    ///   projections), fails closed with [`MtpGraftError::ConflictingVocabProjection`].
    #[inline]
    pub fn reconcile_vocab_projection<'a, S: SuffixContinuationSource + ?Sized>(
        &'a self,
        suffix_source: &'a S,
    ) -> Result<Option<&'a ModalityVocabProjection>, MtpGraftError> {
        if suffix_source.has_conflicting_vocab_projection() {
            return Err(MtpGraftError::ConflictingVocabProjection);
        }
        let src_proj = suffix_source
            .active_vocab_projection()
            .or_else(|| suffix_source.vocab_projection());
        match (self.vocab_projection.as_ref(), src_proj) {
            (None, None) => Ok(None),
            (None, Some(sp)) => Ok(Some(sp)),
            (Some(mp), None) => Ok(Some(mp)),
            (Some(mp), Some(sp)) => {
                if vocab_projections_equivalent(mp, sp) {
                    Ok(Some(mp))
                } else {
                    Err(MtpGraftError::ConflictingVocabProjection)
                }
            }
        }
    }

    /// Fallible zero-heap-allocation synthesis into caller-owned `scratch` and `out` buffers,
    /// failing closed with [`MtpGraftError::ConflictingVocabProjection`] before Stage-1 suffix
    /// lookup if `self` and `suffix_source` specify disagreeing [`ModalityVocabProjection`] tables.
    pub fn try_synthesize_with_scratch<S: SuffixContinuationSource + ?Sized>(
        &self,
        prefix_tokens: &[TokenId],
        mtp_branches: &[MtpLookaheadBranch],
        suffix_source: &S,
        scratch: &mut MtpGraftScratch,
        out: &mut GraftedDraftTree,
    ) -> Result<(), MtpGraftError> {
        out.clear();
        let active_proj = self.reconcile_vocab_projection(suffix_source)?;
        let cfg = self.cfg;
        let root_prev_tok = prefix_tokens.last().copied();

        // 1) Collect and rank up to `MAX_MTP_BRANCHES` valid MTP branches by
        //    `(confidence_q16 DESC, input_order ASC)` using stack insertion sort.
        let mut sorted_mtp_indices = [0usize; MAX_MTP_BRANCHES];
        let mut valid_mtp_len = 0usize;
        for (b_idx, br) in mtp_branches.iter().enumerate() {
            if !br.is_valid() {
                continue;
            }
            if valid_mtp_len < MAX_MTP_BRANCHES {
                let mut pos = valid_mtp_len;
                while pos > 0
                    && mtp_branches[sorted_mtp_indices[pos - 1]].confidence_q16 < br.confidence_q16
                {
                    sorted_mtp_indices[pos] = sorted_mtp_indices[pos - 1];
                    pos -= 1;
                }
                sorted_mtp_indices[pos] = b_idx;
                valid_mtp_len += 1;
            } else if br.confidence_q16
                > mtp_branches[sorted_mtp_indices[MAX_MTP_BRANCHES - 1]].confidence_q16
            {
                let mut pos = MAX_MTP_BRANCHES - 1;
                while pos > 0
                    && mtp_branches[sorted_mtp_indices[pos - 1]].confidence_q16 < br.confidence_q16
                {
                    sorted_mtp_indices[pos] = sorted_mtp_indices[pos - 1];
                    pos -= 1;
                }
                sorted_mtp_indices[pos] = b_idx;
            }
        }
        out.stats.mtp_branches_accepted = valid_mtp_len as u8;

        for slot in &mut scratch.mtp_tip_indices[..valid_mtp_len] {
            *slot = [-1; MAX_MTP_LOOKAHEAD_TOKENS];
        }

        // 2) Query suffix source directly on `prefix_tokens` and compare against `tau_score_q16`.
        //    Pass `max(max_root_branch, max_internal_branch)` and `MAX_TREE_NODES` so asymmetric
        //    root/internal caps and pruned/deduplicated branches never starve deeper internal forks
        //    before `GraftedDraftTree` enforces per-level root vs internal degree and node budgets.
        scratch.proposal_buf.clear();
        suffix_source.propose_with_projection_into(
            prefix_tokens,
            active_proj,
            SuffixQueryLimits {
                max_depth: cfg.max_total_depth,
                max_branch: cfg.max_root_branch.max(cfg.max_internal_branch),
                max_nodes: MAX_TREE_NODES,
            },
            &mut scratch.proposal_buf,
        );

        let direct_score = scratch.proposal_buf.score_q16();
        let direct_matched_len = scratch
            .proposal_buf
            .matched_suffix_len()
            .min(u8::MAX as usize) as u8;
        out.stats.direct_suffix_score_q16 = direct_score;
        out.stats.direct_suffix_matched_len = direct_matched_len;

        let direct_dominant = !scratch.proposal_buf.is_empty()
            && direct_score > 0
            && direct_score >= cfg.tau_score_q16;

        let mut pending_mtp_roots = [0u32; MAX_MTP_BRANCHES];
        let mut pending_mtp_roots_len = 0usize;

        if direct_dominant {
            // Mode 1A: Direct Suffix Dominance — reserve BOTH node count AND distinct root branch
            // slots (`max_root_branch`) for the top `dominant_mtp_keep_branches` valid MTP branches.
            // Every distinct guaranteed MTP root receives 1 reserved node slot up front regardless
            // of whether that token also appears later in the raw suffix proposal; the slot is only
            // released at the exact moment that root token is actually inserted at depth 1.
            let keep_mtp = cfg.dominant_mtp_keep_branches.min(valid_mtp_len);
            let p_nodes = scratch.proposal_buf.nodes();

            let mut first_valid_suffix_root: Option<TokenId> = None;
            for sub in p_nodes {
                if sub.parent < 0
                    && is_legal_projected_edge(
                        root_prev_tok,
                        sub.token,
                        cfg.modality_guard,
                        active_proj,
                    )
                {
                    first_valid_suffix_root = Some(sub.token);
                    break;
                }
            }

            if let Some(first_s_root) = first_valid_suffix_root {
                let mut guaranteed_roots = [0u32; MAX_GRAFT_BRANCH_DEGREE];
                let mut guaranteed_len = 0usize;
                if cfg.max_root_branch >= 1 {
                    guaranteed_roots[0] = first_s_root;
                    guaranteed_len = 1;
                }

                // Cap total MTP node reservation to at most half of `max_nodes` so primary suffix
                // stays dominant (`max_nodes >= 2` reserves at least 1 slot when `keep_mtp >= 1`).
                let max_reserve = cfg.max_nodes / 2;
                let mut admitted_tail_tokens = 0usize;

                let mut r = 0;
                while r < keep_mtp {
                    let br = &mtp_branches[sorted_mtp_indices[r]];
                    let toks = br.tokens();
                    // Count how many leading tokens of `br` pass the modality guard & depth cap.
                    let mut valid_steps = 0usize;
                    let mut prev_t = root_prev_tok;
                    while valid_steps < toks.len() && valid_steps < cfg.max_total_depth {
                        let t = toks[valid_steps];
                        if !is_legal_projected_edge(prev_t, t, cfg.modality_guard, active_proj) {
                            break;
                        }
                        prev_t = Some(t);
                        valid_steps += 1;
                    }

                    if valid_steps > 0 {
                        let tok0 = toks[0];
                        let already_guaranteed = guaranteed_roots[..guaranteed_len].contains(&tok0);
                        let admitted = if already_guaranteed {
                            true
                        } else if guaranteed_len < cfg.max_root_branch
                            && pending_mtp_roots_len < max_reserve
                        {
                            guaranteed_roots[guaranteed_len] = tok0;
                            guaranteed_len += 1;
                            pending_mtp_roots[pending_mtp_roots_len] = tok0;
                            pending_mtp_roots_len += 1;
                            true
                        } else {
                            false
                        };

                        if admitted {
                            admitted_tail_tokens += valid_steps - 1;
                        }
                    }
                    r += 1;
                }

                let tail_node_reserve =
                    admitted_tail_tokens.min(max_reserve.saturating_sub(pending_mtp_roots_len));
                let extra_unreserved_cap = cfg.max_root_branch.saturating_sub(guaranteed_len);

                out.graft_proposal_subtree(
                    -1,
                    root_prev_tok,
                    &scratch.proposal_buf,
                    DraftNodeOrigin::DirectSuffix,
                    &cfg,
                    active_proj,
                    cfg.max_nodes,
                    Some(RootBranchReservation {
                        guaranteed_roots: &guaranteed_roots[..guaranteed_len],
                        extra_unreserved_cap,
                        unreserved_used: 0,
                        pending_mtp_roots: &mut pending_mtp_roots,
                        pending_mtp_roots_len: &mut pending_mtp_roots_len,
                        tail_node_reserve,
                    }),
                    &mut scratch.local_to_tree,
                );
            } else {
                // Record modality-blocked edge telemetry from the rejected suffix roots, then
                // fall through with full root & node budget available for valid MTP branches.
                out.graft_proposal_subtree(
                    -1,
                    root_prev_tok,
                    &scratch.proposal_buf,
                    DraftNodeOrigin::DirectSuffix,
                    &cfg,
                    active_proj,
                    cfg.max_nodes,
                    None,
                    &mut scratch.local_to_tree,
                );
            }
        }

        // 3) Insert MTP branches (in Direct Suffix Dominance this adds top MTP branches as
        //    deduplicated root siblings while protecting any still-uninserted guaranteed MTP root
        //    slots from earlier branches' deeper tail tokens; in Prose Fallback Mode it preserves
        //    100% of valid MTP branches cleanly without any wasted direct-suffix nodes).
        let mut rank = 0;
        while rank < valid_mtp_len {
            let br = &mtp_branches[sorted_mtp_indices[rank]];
            let toks = br.tokens();
            let mut cur_parent: i16 = -1;
            let mut cur_prev_tok = root_prev_tok;

            for (step, &tok) in toks.iter().enumerate() {
                let step_prob = br.step_confidence_q16(step);
                let is_pending_root =
                    cur_parent < 0 && pending_mtp_roots[..pending_mtp_roots_len].contains(&tok);
                let held_for_other_roots = if is_pending_root {
                    pending_mtp_roots_len.saturating_sub(1)
                } else {
                    pending_mtp_roots_len
                };
                let step_node_cap = cfg.max_nodes.saturating_sub(held_for_other_roots);
                if is_pending_root {
                    remove_pending_token(&mut pending_mtp_roots, &mut pending_mtp_roots_len, tok);
                }
                match out.insert_or_merge_child(
                    cur_parent,
                    cur_prev_tok,
                    tok,
                    0,
                    MTP_ONLY_FACT_ORD,
                    DraftNodeOrigin::MtpBranch,
                    step_prob,
                    &cfg,
                    active_proj,
                    step_node_cap,
                ) {
                    Some(node_idx) => {
                        scratch.mtp_tip_indices[rank][step] = node_idx as i16;
                        cur_parent = node_idx as i16;
                        cur_prev_tok = Some(tok);
                    }
                    None => break,
                }
            }
            rank += 1;
        }

        // 4) Mode 2: LoopFill-style Lookahead Tree Grafting (`[prefix_tokens, mtp[0..k]]`).
        if cfg.enable_lookahead_grafting && (out.len() < cfg.max_nodes) {
            let probe_branches = valid_mtp_len.min(cfg.max_grafted_mtp_branches);
            let mut b_rank = 0;
            while b_rank < probe_branches && out.len() < cfg.max_nodes {
                let br = &mtp_branches[sorted_mtp_indices[b_rank]];
                if br.confidence_q16 < cfg.min_mtp_graft_confidence_q16 {
                    b_rank += 1;
                    continue;
                }
                let max_k_for_branch = br.len().min(cfg.max_graft_lookahead_k);
                let branch_before_grafted = out.stats.grafted_nodes_emitted;

                // Probe from most-specific `k` (e.g. `k = 2` for `["self", "."]`) down to `1`.
                let mut k = max_k_for_branch;
                while k >= 1 && out.len() < cfg.max_nodes {
                    let anchor_idx = scratch.mtp_tip_indices[b_rank][k - 1];
                    if anchor_idx < 0 {
                        // Earlier step of this MTP branch was blocked by modality guard or budget.
                        k -= 1;
                        continue;
                    }
                    let anchor_depth = out.nodes[anchor_idx as usize].depth as usize;
                    let remaining_depth = cfg.max_total_depth.saturating_sub(anchor_depth);
                    if remaining_depth == 0 {
                        k -= 1;
                        continue;
                    }

                    // Build `[prefix_tail, mtp[0..k]]` in fixed stack `prefix_scratch`.
                    let max_prefix_tail = PREFIX_SCRATCH_CAP - k;
                    let tail_len = prefix_tokens.len().min(max_prefix_tail);
                    let tail_start = prefix_tokens.len() - tail_len;
                    scratch.prefix_scratch[..tail_len]
                        .copy_from_slice(&prefix_tokens[tail_start..]);
                    scratch.prefix_scratch[tail_len..tail_len + k]
                        .copy_from_slice(&br.tokens()[..k]);
                    let virtual_len = tail_len + k;

                    // Query full `MAX_TREE_NODES` proposal capacity (plus any existing MTP child
                    // edges at `anchor_idx` that may deduplicate without consuming new branch
                    // degree or node slots) so continuations behind deduplicated MTP tokens are
                    // never truncated prematurely before `GraftedDraftTree` enforces `cfg.max_nodes`
                    // and `cfg.max_internal_branch` on newly allocated nodes.
                    let existing_anchor_children = out.child_count[anchor_idx as usize] as usize;
                    let query_branch_cap = cfg
                        .max_internal_branch
                        .saturating_add(existing_anchor_children)
                        .min(MAX_GRAFT_BRANCH_DEGREE);

                    scratch.proposal_buf.clear();
                    out.stats.lookahead_queries_issued =
                        out.stats.lookahead_queries_issued.saturating_add(1);
                    suffix_source.propose_with_projection_into(
                        &scratch.prefix_scratch[..virtual_len],
                        active_proj,
                        SuffixQueryLimits {
                            max_depth: remaining_depth,
                            max_branch: query_branch_cap,
                            max_nodes: MAX_TREE_NODES,
                        },
                        &mut scratch.proposal_buf,
                    );

                    let g_score = scratch.proposal_buf.score_q16();
                    if !scratch.proposal_buf.is_empty()
                        && g_score > 0
                        && g_score >= cfg.graft_tau_score_q16
                    {
                        let before_grafted = out.stats.grafted_nodes_emitted;
                        let touched = out.graft_proposal_subtree(
                            anchor_idx,
                            Some(out.nodes[anchor_idx as usize].token),
                            &scratch.proposal_buf,
                            DraftNodeOrigin::GraftedSuffix,
                            &cfg,
                            active_proj,
                            cfg.max_nodes,
                            None,
                            &mut scratch.local_to_tree,
                        );
                        if (out.stats.grafted_nodes_emitted > before_grafted || touched > 0)
                            && !cfg.graft_all_lookahead_prefixes
                        {
                            break;
                        }
                    }

                    k -= 1;
                }

                if out.stats.grafted_nodes_emitted > branch_before_grafted {
                    out.stats.grafted_branch_count =
                        out.stats.grafted_branch_count.saturating_add(1);
                }
                b_rank += 1;
            }
        }

        // 5) Finalize cooperative routing mode summary.
        out.stats.routing_mode = if out.is_empty() {
            GraftRoutingMode::Empty
        } else if direct_dominant && out.stats.direct_suffix_nodes_emitted > 0 {
            if out.stats.grafted_nodes_emitted > 0 {
                GraftRoutingMode::DirectSuffixAndLookaheadGraft
            } else {
                GraftRoutingMode::DirectSuffixDominant
            }
        } else if out.stats.grafted_nodes_emitted > 0 {
            GraftRoutingMode::MtpWithLookaheadGraft
        } else {
            GraftRoutingMode::MtpFallbackOnly
        };
        Ok(())
    }

    /// Fallible zero-heap-allocation synthesis into a caller-owned [`GraftedDraftTree`].
    #[inline]
    pub fn try_synthesize_into<S: SuffixContinuationSource + ?Sized>(
        &self,
        prefix_tokens: &[TokenId],
        mtp_branches: &[MtpLookaheadBranch],
        suffix_source: &S,
        out: &mut GraftedDraftTree,
    ) -> Result<(), MtpGraftError> {
        let mut scratch = MtpGraftScratch::new();
        self.try_synthesize_with_scratch(
            prefix_tokens,
            mtp_branches,
            suffix_source,
            &mut scratch,
            out,
        )
    }

    /// Fallible zero-heap-allocation synthesis returning an owned [`GraftedDraftTree`] or
    /// [`MtpGraftError::ConflictingVocabProjection`] when synthesizer and source projections
    /// disagree.
    #[inline]
    pub fn try_synthesize<S: SuffixContinuationSource + ?Sized>(
        &self,
        prefix_tokens: &[TokenId],
        mtp_branches: &[MtpLookaheadBranch],
        suffix_source: &S,
    ) -> Result<GraftedDraftTree, MtpGraftError> {
        let mut out = GraftedDraftTree::empty();
        self.try_synthesize_into(prefix_tokens, mtp_branches, suffix_source, &mut out)?;
        Ok(out)
    }

    /// Synthesize a unified [`GraftedDraftTree`] using caller-owned `scratch` and `out` buffers
    /// (**zero heap allocations**).
    ///
    /// Fails closed (leaving `out` empty with [`GraftRoutingMode::Empty`]) if `self` and
    /// `suffix_source` specify conflicting [`ModalityVocabProjection`] mappings; prefer
    /// [`Self::try_synthesize_with_scratch`] when explicit [`MtpGraftError`] reporting is needed.
    #[inline]
    pub fn synthesize_with_scratch<S: SuffixContinuationSource + ?Sized>(
        &self,
        prefix_tokens: &[TokenId],
        mtp_branches: &[MtpLookaheadBranch],
        suffix_source: &S,
        scratch: &mut MtpGraftScratch,
        out: &mut GraftedDraftTree,
    ) {
        let _ = self.try_synthesize_with_scratch(
            prefix_tokens,
            mtp_branches,
            suffix_source,
            scratch,
            out,
        );
    }

    /// Synthesize into a caller-owned [`GraftedDraftTree`] using stack-allocated scratch space
    /// (**zero heap allocations**).
    #[inline]
    pub fn synthesize_into<S: SuffixContinuationSource + ?Sized>(
        &self,
        prefix_tokens: &[TokenId],
        mtp_branches: &[MtpLookaheadBranch],
        suffix_source: &S,
        out: &mut GraftedDraftTree,
    ) {
        let mut scratch = MtpGraftScratch::new();
        self.synthesize_with_scratch(
            prefix_tokens,
            mtp_branches,
            suffix_source,
            &mut scratch,
            out,
        );
    }

    /// Convenience wrapper returning an owned stack-resident [`GraftedDraftTree`]
    /// (**zero heap allocations**).
    #[inline]
    pub fn synthesize<S: SuffixContinuationSource + ?Sized>(
        &self,
        prefix_tokens: &[TokenId],
        mtp_branches: &[MtpLookaheadBranch],
        suffix_source: &S,
    ) -> GraftedDraftTree {
        let mut out = GraftedDraftTree::empty();
        self.synthesize_into(prefix_tokens, mtp_branches, suffix_source, &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_mtp_graft_synthesizer_grafts_and_computes_128bit_masks() {
        let arena = DraftTreeArena::from_token_slices(&[&[10u32, 20, 30, 40, 50, 60][..]]);
        let mtp = [
            MtpLookaheadBranch::new(&[10, 20], 56_000),
            MtpLookaheadBranch::new(&[90, 91], 30_000),
        ];
        let synth = MtpGraftSynthesizer::default();
        let tree = synth.synthesize(&[1, 2, 3], &mtp, &arena);

        assert!(tree.validate_invariants().is_ok());
        assert_eq!(tree.routing_mode(), GraftRoutingMode::MtpWithLookaheadGraft);
        assert_eq!(
            tree.verify_greedy_continuation(&[10, 20, 30, 40, 50, 60]),
            6
        );
        assert_eq!(tree.verify_greedy_continuation(&[90, 91]), 2);
    }

    #[test]
    fn unit_modality_guard_rejects_unframed_cross_plane_and_sentinel() {
        assert!(is_legal_modality_transition(
            10,
            20,
            ModalityGuardPolicy::FramedOnly
        ));
        assert!(!is_legal_modality_transition(
            10,
            VISUAL_PATCH_BASE,
            ModalityGuardPolicy::FramedOnly
        ));
        assert!(is_legal_modality_transition(
            10,
            IMG_START,
            ModalityGuardPolicy::FramedOnly
        ));
        assert!(is_legal_modality_transition(
            IMG_START,
            VISUAL_PATCH_BASE,
            ModalityGuardPolicy::FramedOnly
        ));
        assert!(!is_legal_modality_transition(
            10,
            MODALITY_SENTINEL,
            ModalityGuardPolicy::AllowUnframedCrossModality
        ));
    }
}
