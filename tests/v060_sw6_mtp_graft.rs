//! Phase 20 (SW6, Issue #160): Dedicated Verification Suite for `MTP × Babelea`
//! Dual-Drafter Tree Grafting Synthesizer & 128-bit Causal Tree-Attention Masks.
//!
//! Covers:
//! 1. Free-form prose threshold fallback (`tau_score_q16`), preserving 100% of MTP branches
//!    (1..=8 branches, 1..=4 tokens each) with zero wasted nodes.
//! 2. LoopFill-style Lookahead Tree Grafting (`["self", "."]` -> `["validate_bproof_header", "(", "&self", ")"]`
//!    and `k = 1` grafting) over Babelea's `DraftTreeArena` (both symbolic token IDs and real
//!    `O200kTokenizer` BPE tokens), achieving strictly higher greedy and expected Q16 accepted
//!    token length than either MTP alone or Suffix alone.
//! 3. Direct Suffix Dominance + root-sibling MTP preservation + shared `(parent, token)`
//!    prefix deduplication (`MergedMtpAndSuffix`).
//! 4. `ModalityPlane` boundary guard blocking unframed cross-plane multimodal grafting onto
//!    text BPE tokens while permitting properly framed (`<|img_start|> ... <|img_end|>`) or
//!    explicitly opted-in (`AllowUnframedCrossModality`) transitions and rejecting `MODALITY_SENTINEL`.
//! 5. 128-bit causal tree-attention ancestor mask verification (`mask[i] = mask[parent] | (1u128 << i)`)
//!    across full `MAX_TREE_NODES = 128` trees (including bit 127), topological acyclicity,
//!    and malformed tree error rejection.

use babelea::fact::TokenId;
use babelea::serialize::draft_tree::{
    build_continuation_draft_tree, DraftNode, DraftTreeArena, DraftTreeConfig,
    ModalityProjectionRule, ModalityVocabProjection,
};
use babelea::serialize::mtp_graft::{
    classify_modality_plane, classify_projected_modality_plane, compute_causal_attention_masks,
    is_legal_modality_transition, is_legal_projected_modality_transition,
    vocab_projections_equivalent, ArenaSuffixSource, DraftNodeOrigin, GraftMaskError,
    GraftRoutingMode, GraftedDraftTree, ModalityGuardPolicy, MtpGraftConfig, MtpGraftError,
    MtpGraftScratch, MtpGraftSynthesizer, MtpLookaheadBranch, ProjectedSuffixSource,
    SuffixContinuationSource, SuffixDraftSource, SuffixProposalBuf, SuffixQueryLimits,
    MAX_MTP_BRANCHES, MAX_TOTAL_GRAFT_DEPTH, MAX_TREE_NODES, Q16_ONE,
};
use babelea::tokenizer::acoustic_rvq::AUDIO_RVQ_BASE;
use babelea::tokenizer::multimodal::{
    ModalityPlane, AUDIO_END, IMG_END, IMG_ROW, IMG_START, MODALITY_SENTINEL, U24_TOKEN_MAX,
    VISUAL_PATCH_BASE,
};
use babelea::tokenizer::{O200kTokenizer, Tokenizer};

/// Independently walk parent pointers from `node_idx` up to `-1` (guarding against cycles)
/// to compute the reference 128-bit ancestor bitmask.
fn reference_walk_ancestor_mask(nodes: &[DraftNode], node_idx: usize) -> u128 {
    assert!(node_idx < nodes.len() && nodes.len() <= MAX_TREE_NODES);
    let mut mask = 0u128;
    let mut cur = node_idx as i16;
    let mut hops = 0usize;
    while cur >= 0 {
        assert!(
            hops <= MAX_TREE_NODES,
            "cycle detected while walking ancestors from node {node_idx}"
        );
        let idx = cur as usize;
        assert!(
            cur == (node_idx as i16) || idx < node_idx,
            "non-topological ancestor {idx} reached from {node_idx}"
        );
        mask |= 1u128 << idx;
        cur = nodes[idx].parent;
        hops += 1;
    }
    mask
}

/// Assert every structural, topological, uniqueness, and 128-bit mask invariant on `tree`.
fn assert_full_tree_invariants(tree: &GraftedDraftTree, budget_cap: usize) {
    assert!(
        tree.len() <= budget_cap && budget_cap <= MAX_TREE_NODES,
        "tree len {} exceeded budget {}",
        tree.len(),
        budget_cap
    );
    tree.validate_invariants()
        .expect("GraftedDraftTree invariants must hold");

    let nodes = tree.nodes();
    let masks = tree.causal_masks();
    assert_eq!(nodes.len(), masks.len());

    for (idx, node) in nodes.iter().enumerate() {
        assert!(
            node.parent >= -1 && node.parent < (idx as i16),
            "node {idx} violated strict topological parent invariant: parent={}",
            node.parent
        );
        let expected_depth = if node.parent < 0 {
            1
        } else {
            nodes[node.parent as usize].depth + 1
        };
        assert_eq!(node.depth, expected_depth, "invalid depth at node {idx}");

        let walked_mask = reference_walk_ancestor_mask(nodes, idx);
        assert_eq!(
            masks[idx], walked_mask,
            "128-bit causal mask mismatch at node {idx}"
        );
        assert_eq!(
            tree.attention_ancestor_mask(idx),
            walked_mask,
            "attention_ancestor_mask({idx}) mismatch"
        );
        assert_eq!(
            masks[idx].count_ones(),
            node.depth as u32,
            "mask popcount must equal 1-based depth at node {idx}"
        );
    }

    let full = tree.causal_masks_full();
    for (trailing_idx, &m) in full.iter().enumerate().skip(tree.len()) {
        assert_eq!(
            m, 0,
            "unused causal mask slot {trailing_idx} must be zeroed"
        );
    }
}

#[test]
fn prose_fallback_preserves_100_percent_of_all_8_mtp_branches_without_wasted_nodes() {
    // Arena holds technical code facts unrelated to free-form prose prefix.
    let arena = DraftTreeArena::from_token_slices(&[
        &[900u32, 901, 902, 903, 904][..],
        &[910u32, 911, 912, 913, 914][..],
    ]);

    let prose_prefix: &[TokenId] = &[101, 102, 103, 104];
    // 8 distinct MTP branches (`1..=4` tokens each, total 21 unique tokens after 2 shared-prefix tokens).
    let mtp_branches: [MtpLookaheadBranch; MAX_MTP_BRANCHES] = [
        MtpLookaheadBranch::new(&[201, 202, 203, 204], 60_000),
        MtpLookaheadBranch::new(&[201, 202, 205], 56_000), // shares `[201, 202]` with branch 0!
        MtpLookaheadBranch::new(&[210, 211, 212, 213], 52_000),
        MtpLookaheadBranch::new(&[220, 221, 222], 48_000),
        MtpLookaheadBranch::new(&[230, 231], 44_000),
        MtpLookaheadBranch::new(&[240, 241, 242, 243], 40_000),
        MtpLookaheadBranch::new(&[250], 36_000),
        MtpLookaheadBranch::new(&[260, 261], 32_000),
    ];

    let synth = MtpGraftSynthesizer::default();
    let tree = synth.synthesize(prose_prefix, &mtp_branches, &arena);

    assert_full_tree_invariants(&tree, MAX_TREE_NODES);
    assert_eq!(tree.routing_mode(), GraftRoutingMode::MtpFallbackOnly);
    assert_eq!(tree.stats().mtp_branches_accepted, 8);
    assert_eq!(tree.stats().direct_suffix_nodes_emitted, 0);
    assert_eq!(tree.stats().grafted_nodes_emitted, 0);
    assert_eq!(
        tree.stats().deduplicated_edges,
        2,
        "shared [201, 202] prefix deduplicated"
    );
    assert_eq!(tree.len(), 21);

    // Every single one of the 8 MTP branches MUST be 100% accepted with zero token loss!
    for (b_idx, br) in mtp_branches.iter().enumerate() {
        let accepted = tree.verify_greedy_continuation(br.tokens());
        assert_eq!(
            accepted,
            br.len(),
            "MTP branch {b_idx} must be 100% preserved in prose fallback"
        );
    }
}

#[test]
fn below_tau_noisy_suffix_match_routes_cleanly_to_mtp_fallback() {
    // Custom suffix drafter returning a low-confidence noisy match (`score_q16 = 12_000 < tau = 28_000`).
    let noisy_source =
        |_prefix: &[TokenId], _limits: SuffixQueryLimits, out: &mut SuffixProposalBuf| {
            out.clear();
            out.push_chain(-1, &[777, 778, 779], 1, 0);
            out.set_match_meta(1, 12_000);
        };

    let cfg = MtpGraftConfig::default().with_tau_score_q16(28_000);
    let synth = MtpGraftSynthesizer::new(cfg);
    let mtp = [
        MtpLookaheadBranch::new(&[301, 302, 303], 55_000),
        MtpLookaheadBranch::new(&[310, 311], 45_000),
    ];

    let tree = synth.synthesize(&[10, 20, 30], &mtp, &noisy_source);
    assert_full_tree_invariants(&tree, MAX_TREE_NODES);
    assert_eq!(tree.routing_mode(), GraftRoutingMode::MtpFallbackOnly);
    assert_eq!(tree.stats().direct_suffix_score_q16, 12_000);
    assert_eq!(tree.stats().direct_suffix_nodes_emitted, 0);
    assert_eq!(tree.stats().grafted_nodes_emitted, 0);
    assert_eq!(
        tree.len(),
        5,
        "only the 5 clean MTP tokens should be present"
    );
    assert_eq!(tree.verify_greedy_continuation(&[777, 778]), 0);
    assert_eq!(tree.verify_greedy_continuation(&[301, 302, 303]), 3);
    assert_eq!(tree.verify_greedy_continuation(&[310, 311]), 2);
}

#[test]
fn lookahead_tree_grafting_self_dot_grafts_validate_bproof_header_signature_with_higher_expected_length(
) {
    // Symbolic token IDs corresponding directly to the specification example:
    // MTP predicts `["self", "."]` on a novel context prefix, and Babelea's `DraftTreeArena`
    // holds `["self", ".", "validate_bproof_header", "(", "&self", ")"]`.
    const T_IF: TokenId = 10;
    const T_READY: TokenId = 11;
    const T_LBRACE: TokenId = 12;

    const T_LET: TokenId = 20;
    const T_OK: TokenId = 21;
    const T_EQ: TokenId = 22;

    const T_SELF: TokenId = 100; // "self"
    const T_DOT: TokenId = 101; // "."
    const T_VALIDATE_BPROOF_HEADER: TokenId = 102; // "validate_bproof_header"
    const T_LPAREN: TokenId = 103; // "("
    const T_AMP_SELF: TokenId = 104; // "&self"
    const T_RPAREN: TokenId = 105; // ")"

    const T_RETURN: TokenId = 200;
    const T_FALSE: TokenId = 201;

    // Arena contains previously indexed codebase signature `let ok = self.validate_bproof_header(&self)`.
    let arena = DraftTreeArena::from_token_slices(&[&[
        T_LET,
        T_OK,
        T_EQ,
        T_SELF,
        T_DOT,
        T_VALIDATE_BPROOF_HEADER,
        T_LPAREN,
        T_AMP_SELF,
        T_RPAREN,
    ][..]]);

    // Novel generation prefix (`if ready {`) — does NOT appear anywhere in `arena`!
    let novel_prefix: &[TokenId] = &[T_IF, T_READY, T_LBRACE];
    let oracle_target: &[TokenId] = &[
        T_SELF,
        T_DOT,
        T_VALIDATE_BPROOF_HEADER,
        T_LPAREN,
        T_AMP_SELF,
        T_RPAREN,
    ];

    let mtp_branches = [
        MtpLookaheadBranch::new(&[T_SELF, T_DOT], 58_000),
        MtpLookaheadBranch::new(&[T_RETURN, T_FALSE], 20_000),
    ];

    // 1) Baseline A: Babelea Suffix drafter alone on `novel_prefix` -> complete miss (0 tokens).
    let suffix_alone_raw =
        build_continuation_draft_tree(&arena, novel_prefix, &DraftTreeConfig::default());
    assert!(suffix_alone_raw.is_empty());
    let synth_default = MtpGraftSynthesizer::default();
    let suffix_only_tree = synth_default.synthesize(novel_prefix, &[], &arena);
    assert_eq!(
        suffix_only_tree.verify_greedy_continuation(oracle_target),
        0
    );
    assert_eq!(suffix_only_tree.expected_accepted_tokens_q16(), 0);

    // 2) Baseline B: Neural MTP alone (grafting disabled) -> capped at short 2-token MTP horizon.
    let synth_mtp_only =
        MtpGraftSynthesizer::new(MtpGraftConfig::default().with_lookahead_grafting(false));
    let mtp_only_tree = synth_mtp_only.synthesize(novel_prefix, &mtp_branches, &arena);
    assert_eq!(mtp_only_tree.verify_greedy_continuation(oracle_target), 2);
    let e_mtp_only = mtp_only_tree.expected_accepted_tokens_q16();
    assert!(e_mtp_only > 0);

    // 3) Unified MTP x Babelea Dual-Drafter Tree Grafting:
    //    Virtually appends `[T_IF, T_READY, T_LBRACE, T_SELF, T_DOT]`, matches `[T_SELF, T_DOT]`
    //    in `arena`, and grafts `["validate_bproof_header", "(", "&self", ")"]` under `T_DOT`!
    let mut scratch = MtpGraftScratch::new();
    let mut grafted_tree = GraftedDraftTree::empty();
    synth_default.synthesize_with_scratch(
        novel_prefix,
        &mtp_branches,
        &arena,
        &mut scratch,
        &mut grafted_tree,
    );

    assert_full_tree_invariants(&grafted_tree, MAX_TREE_NODES);
    assert_eq!(
        grafted_tree.routing_mode(),
        GraftRoutingMode::MtpWithLookaheadGraft
    );
    assert_eq!(grafted_tree.stats().grafted_branch_count, 1);
    assert_eq!(grafted_tree.stats().grafted_nodes_emitted, 4);
    assert_eq!(
        grafted_tree.len(),
        8,
        "2 tokens (self.) + 2 tokens (return false) + 4 grafted signature tokens = 8 unique nodes"
    );

    // Verify all 6 tokens `self.validate_bproof_header(&self)` are accepted in ONE pass!
    let accepted_grafted = grafted_tree.verify_greedy_continuation(oracle_target);
    assert_eq!(accepted_grafted, 6);
    assert!(accepted_grafted > mtp_only_tree.verify_greedy_continuation(oracle_target));
    assert!(accepted_grafted > suffix_only_tree.verify_greedy_continuation(oracle_target));

    // Verify alternative MTP sibling branch `[T_RETURN, T_FALSE]` is also intact.
    assert_eq!(
        grafted_tree.verify_greedy_continuation(&[T_RETURN, T_FALSE]),
        2
    );

    // Verify expected accepted token length strictly exceeds both MTP alone and Suffix alone!
    let e_grafted = grafted_tree.expected_accepted_tokens_q16();
    assert!(
        e_grafted > e_mtp_only,
        "expected grafted Q16 length ({e_grafted}) > MTP-only ({e_mtp_only})"
    );
    assert!(
        e_grafted > suffix_only_tree.expected_accepted_tokens_q16(),
        "expected grafted Q16 length ({e_grafted}) > Suffix-only (0)"
    );

    // Also test overlap deduplication when MTP predicts 3 tokens `["self", ".", "validate_bproof_header"]`
    // and grafting at `k = 2` (`["self", "."]`) proposes `["validate_bproof_header", "(", "&self", ")"]`:
    // `"validate_bproof_header"` MUST merge into a single `MergedMtpAndSuffix` node!
    let overlapping_mtp = [MtpLookaheadBranch::new(
        &[T_SELF, T_DOT, T_VALIDATE_BPROOF_HEADER],
        60_000,
    )];
    let dedup_tree = synth_default.synthesize(novel_prefix, &overlapping_mtp, &arena);
    assert_full_tree_invariants(&dedup_tree, MAX_TREE_NODES);
    assert_eq!(
        dedup_tree.len(),
        6,
        "validate_bproof_header must be deduplicated into 1 node (total 6 nodes, not 7)"
    );
    assert_eq!(dedup_tree.stats().deduplicated_edges, 1);
    assert_eq!(dedup_tree.verify_greedy_continuation(oracle_target), 6);
    assert!(dedup_tree
        .origins()
        .contains(&DraftNodeOrigin::MergedMtpAndSuffix));
}

#[test]
fn real_o200k_bpe_grafting_and_k1_lookahead_integration() {
    let tok = O200kTokenizer::new();
    let fact_a = tok.encode_text("let status = self.validate_bproof_header(&self);");
    let fact_b =
        tok.encode_text("pub fn synthesize_with_scratch(&self, prefix_tokens: &[TokenId])");
    let arena = DraftTreeArena::from_token_slices(&[fact_a.as_slice(), fact_b.as_slice()]);
    let arena_src = ArenaSuffixSource::new(&arena);

    // 1) Real BPE tokens for ` self.` + `validate_bproof_header(&self);` (matching leading-space BPE token in `fact_a`)
    let novel_prefix = tok.encode_text("match frame { Some(_) =>");
    let full_target = tok.encode_text(" self.validate_bproof_header(&self);");
    let mtp_self_dot = full_target[..2.min(full_target.len())].to_vec();
    assert!(
        mtp_self_dot.len() <= 4 && !mtp_self_dot.is_empty(),
        "o200k 2-token lookahead prefix should fit inside a short MTP branch"
    );

    let mtp_branches = [MtpLookaheadBranch::new(&mtp_self_dot, 59_000)];
    let synth = MtpGraftSynthesizer::default();
    let tree = synth.synthesize(&novel_prefix, &mtp_branches, &arena_src);
    assert_full_tree_invariants(&tree, MAX_TREE_NODES);

    let accepted = tree.verify_greedy_continuation(&full_target);
    assert_eq!(
        accepted,
        full_target.len(),
        "real O200k BPE tree must graft the entire `validate_bproof_header(&self);` tail"
    );

    // 2) `k = 1` single-token MTP lookahead bridging `[..., "pub"]` + MTP `[" fn"]` -> `synthesize_with_scratch...`
    let pub_fn_tokens = tok.encode_text("pub fn");
    if pub_fn_tokens.len() == 2 {
        let k1_prefix = &[9999u32, pub_fn_tokens[0]]; // ends with `"pub"`
        let k1_mtp = [MtpLookaheadBranch::new(&[pub_fn_tokens[1]], 54_000)]; // `" fn"`
        let k1_tree = synth.synthesize(k1_prefix, &k1_mtp, &arena_src);
        assert_full_tree_invariants(&k1_tree, MAX_TREE_NODES);
        let expected_tail = &fact_b[1..]; // `" fn synthesize_with_scratch(&self, prefix_tokens: &[TokenId])"`
        let k1_accepted = k1_tree.verify_greedy_continuation(expected_tail);
        assert!(
            k1_accepted >= 5,
            "k=1 lookahead graft should extend ` fn` into long function signature, got {k1_accepted}"
        );
    }
}

#[test]
fn direct_suffix_dominance_allocates_primary_budget_and_deduplicates_root_mtp_siblings() {
    // Arena holds two long-range continuations after `[50, 51, 52]`:
    //   Branch A (freq 3): `[60, 61, 62, 63, 64, 65]`
    //   Branch B (freq 1): `[70, 71, 72, 73, 74]`
    let arena = DraftTreeArena::from_token_slices(&[
        &[50u32, 51, 52, 60, 61, 62, 63, 64, 65][..],
        &[50u32, 51, 52, 60, 61, 62, 63, 64, 65][..],
        &[50u32, 51, 52, 60, 61, 62, 63, 64, 65][..],
        &[50u32, 51, 52, 70, 71, 72, 73, 74][..],
    ]);

    // MTP Branch 0 overlaps `[60, 61]` (confirming Branch A) then diverges to `999`;
    // MTP Branch 1 proposes novel root sibling `[80, 81]`.
    let mtp = [
        MtpLookaheadBranch::new(&[60, 61, 999], 57_000),
        MtpLookaheadBranch::new(&[80, 81], 49_000),
    ];

    let cfg = MtpGraftConfig::default()
        .with_max_nodes(16)
        .with_dominant_mtp_keep_branches(2);
    let synth = MtpGraftSynthesizer::new(cfg);
    let tree = synth.synthesize(&[50, 51, 52], &mtp, &arena);

    assert_full_tree_invariants(&tree, 16);
    assert!(matches!(
        tree.routing_mode(),
        GraftRoutingMode::DirectSuffixDominant | GraftRoutingMode::DirectSuffixAndLookaheadGraft
    ));
    assert!(tree.stats().direct_suffix_score_q16 >= cfg.tau_score_q16);
    assert!(tree.stats().direct_suffix_nodes_emitted >= 8);
    assert!(
        tree.stats().deduplicated_edges >= 2,
        "shared [60, 61] prefix between direct suffix and MTP must be deduplicated"
    );

    // Long-range suffix continuations AND novel MTP sibling branches are all verifiable!
    assert_eq!(
        tree.verify_greedy_continuation(&[60, 61, 62, 63, 64, 65]),
        6
    );
    assert_eq!(tree.verify_greedy_continuation(&[60, 61, 999]), 3);
    assert_eq!(tree.verify_greedy_continuation(&[80, 81]), 2);

    // Confirm `[60]` and `[61]` carry `MergedMtpAndSuffix` provenance.
    let mut merged_count = 0usize;
    for (idx, n) in tree.nodes().iter().enumerate() {
        if (n.token == 60 && n.parent == -1) || (n.token == 61 && n.depth == 2) {
            assert_eq!(
                tree.node_origin(idx),
                Some(DraftNodeOrigin::MergedMtpAndSuffix)
            );
            merged_count += 1;
        }
    }
    assert_eq!(merged_count, 2);
}

#[test]
fn modality_plane_guard_blocks_unframed_cross_plane_grafting_and_allows_framed_or_opt_in() {
    let text_prefix: &[TokenId] = &[42, 43]; // ModalityPlane::TextBpe (`0x00_0000..=0x0F_FFFF`)
    let mtp_text = [MtpLookaheadBranch::new(&[100, 101], 60_000)];

    let raw_visual_patch: TokenId = VISUAL_PATCH_BASE + 0x1234; // 0x0010_1234 (`VisualSpatial`)
    let raw_audio_rvq: TokenId = AUDIO_RVQ_BASE + 0x0055; // 0x0050_0055 (`AudioRvq`)
    assert_eq!(classify_modality_plane(100), Some(ModalityPlane::TextBpe));
    assert_eq!(
        classify_modality_plane(raw_visual_patch),
        Some(ModalityPlane::VisualSpatial)
    );
    assert_eq!(
        classify_modality_plane(raw_audio_rvq),
        Some(ModalityPlane::AudioRvq)
    );

    // Custom suffix drafter attempting to graft unframed multimodal tokens directly onto TextBpe `[100, 101]`,
    // plus a sentinel `MODALITY_SENTINEL` (`0x00FF_FFFF`).
    let unframed_cross_modal_source =
        |query: &[TokenId], _limits: SuffixQueryLimits, out: &mut SuffixProposalBuf| {
            out.clear();
            if query.ends_with(&[100, 101]) {
                out.push_chain(-1, &[raw_visual_patch, raw_visual_patch + 1], 4, 0);
                out.push_chain(-1, &[raw_audio_rvq], 2, 1);
                out.push_chain(-1, &[MODALITY_SENTINEL], 2, 2);
                out.set_match_meta(2, 55_000);
            }
        };

    // 1) Default `ModalityGuardPolicy::FramedOnly`: MUST block all unframed cross-modality edges!
    let default_synth = MtpGraftSynthesizer::default();
    let guarded_tree =
        default_synth.synthesize(text_prefix, &mtp_text, &unframed_cross_modal_source);
    assert_full_tree_invariants(&guarded_tree, MAX_TREE_NODES);
    assert_eq!(
        guarded_tree.len(),
        2,
        "only the 2 TextBpe MTP tokens [100, 101] may survive; all unframed multimodal grafts blocked"
    );
    assert_eq!(guarded_tree.stats().grafted_nodes_emitted, 0);
    assert_eq!(
        guarded_tree.stats().modality_blocked_edges,
        3,
        "visual, audio, and sentinel root graft edges must all be blocked"
    );
    for node in guarded_tree.nodes() {
        assert_eq!(
            classify_modality_plane(node.token),
            Some(ModalityPlane::TextBpe)
        );
    }

    // 2) Properly framed multimodal sequence (`TextBpe -> IMG_START -> VisualSpatial -> IMG_ROW -> VisualSpatial -> IMG_END -> TextBpe`)
    //    MUST succeed under `FramedOnly`, while mismatched framing (`IMG_START -> AudioRvq` or `TextBpe -> AUDIO_END`) is blocked!
    assert!(!is_legal_modality_transition(
        101,
        AUDIO_END,
        ModalityGuardPolicy::FramedOnly
    ));
    assert!(!is_legal_modality_transition(
        IMG_START,
        raw_audio_rvq,
        ModalityGuardPolicy::FramedOnly
    ));

    let framed_source =
        |query: &[TokenId], _limits: SuffixQueryLimits, out: &mut SuffixProposalBuf| {
            out.clear();
            if query.ends_with(&[100, 101]) {
                out.push_chain(
                    -1,
                    &[
                        IMG_START,
                        raw_visual_patch,
                        IMG_ROW,
                        raw_visual_patch + 1,
                        IMG_END,
                        500, // back to TextBpe after IMG_END!
                    ],
                    3,
                    0,
                );
                // Also inject an illegal mismatched branch `IMG_START -> raw_audio_rvq` to ensure partial pruning works!
                if let Some((start_idx, _)) = out
                    .nodes()
                    .iter()
                    .enumerate()
                    .find(|(_, n)| n.token == IMG_START)
                {
                    out.push_chain(start_idx as i16, &[raw_audio_rvq], 2, 1);
                }
                out.set_match_meta(2, 55_000);
            }
        };

    let framed_tree = default_synth.synthesize(text_prefix, &mtp_text, &framed_source);
    assert_full_tree_invariants(&framed_tree, MAX_TREE_NODES);
    assert_eq!(
        framed_tree.stats().modality_blocked_edges,
        1,
        "mismatched IMG_START -> AudioRvq edge must be pruned"
    );
    assert_eq!(
        framed_tree.verify_greedy_continuation(&[
            100,
            101,
            IMG_START,
            raw_visual_patch,
            IMG_ROW,
            raw_visual_patch + 1,
            IMG_END,
            500,
        ]),
        8,
        "properly framed multimodal span must graft cleanly"
    );

    // 3) `StrictSamePlane` blocks even `TextBpe -> IMG_START` framed transitions.
    let strict_synth = MtpGraftSynthesizer::new(
        MtpGraftConfig::default().with_modality_guard(ModalityGuardPolicy::StrictSamePlane),
    );
    let strict_tree = strict_synth.synthesize(text_prefix, &mtp_text, &framed_source);
    assert_full_tree_invariants(&strict_tree, MAX_TREE_NODES);
    assert_eq!(strict_tree.len(), 2);
    assert_eq!(strict_tree.stats().grafted_nodes_emitted, 0);

    // 4) Explicit opt-in `with_allow_unframed_cross_modality(true)` allows valid cross-plane tokens
    //    while STILL rejecting `MODALITY_SENTINEL` (`0xFF_FFFF`) and `> U24_TOKEN_MAX`!
    let opt_in_synth = MtpGraftSynthesizer::new(
        MtpGraftConfig::default().with_allow_unframed_cross_modality(true),
    );
    let opt_in_tree = opt_in_synth.synthesize(text_prefix, &mtp_text, &unframed_cross_modal_source);
    assert_full_tree_invariants(&opt_in_tree, MAX_TREE_NODES);
    assert_eq!(
        opt_in_tree.verify_greedy_continuation(&[100, 101, raw_visual_patch, raw_visual_patch + 1]),
        4
    );
    assert_eq!(
        opt_in_tree.verify_greedy_continuation(&[100, 101, raw_audio_rvq]),
        3
    );
    assert_eq!(
        opt_in_tree.verify_greedy_continuation(&[100, 101, MODALITY_SENTINEL]),
        2,
        "MODALITY_SENTINEL must remain blocked even in permissive mode"
    );
    assert!(!is_legal_modality_transition(
        100,
        U24_TOKEN_MAX + 1,
        ModalityGuardPolicy::AllowUnframedCrossModality
    ));
}

#[test]
fn causal_128bit_mask_exact_saturation_at_128_nodes_and_error_detection() {
    // Build a dense multi-branch corpus + 8 MTP branches + multi-branch lookahead grafts that
    // exceeds 128 candidate tokens, verifying exact clamping at `MAX_TREE_NODES = 128` (including
    // bit 127 = `1u128 << 127`) and exact root-to-node path masks for every node `0..128`.
    let dense_source =
        |query: &[TokenId], _limits: SuffixQueryLimits, out: &mut SuffixProposalBuf| {
            out.clear();
            let seed = query.last().copied().unwrap_or(1) * 100;
            // Emit 6 branches of depth 16 = 96 candidate tokens per query!
            for b in 0..6u32 {
                let mut chain = [0u32; 16];
                for (d, slot) in chain.iter_mut().enumerate() {
                    *slot = (seed + b * 20 + (d as u32) + 1) & 0x000F_FFFF;
                }
                out.push_chain(-1, &chain, (10 - b) as u16, b as u16);
            }
            out.set_match_meta(3, 52_000);
        };

    let mtp_branches: [MtpLookaheadBranch; MAX_MTP_BRANCHES] = [
        MtpLookaheadBranch::new(&[1001, 1002, 1003, 1004], 62_000),
        MtpLookaheadBranch::new(&[1011, 1012, 1013, 1014], 58_000),
        MtpLookaheadBranch::new(&[1021, 1022, 1023, 1024], 54_000),
        MtpLookaheadBranch::new(&[1031, 1032, 1033, 1034], 50_000),
        MtpLookaheadBranch::new(&[1041, 1042, 1043, 1044], 46_000),
        MtpLookaheadBranch::new(&[1051, 1052, 1053, 1054], 42_000),
        MtpLookaheadBranch::new(&[1061, 1062, 1063, 1064], 38_000),
        MtpLookaheadBranch::new(&[1071, 1072, 1073, 1074], 34_000),
    ];

    let cfg = MtpGraftConfig::default()
        .with_max_nodes(MAX_TREE_NODES)
        .with_max_root_branch(16)
        .with_max_internal_branch(8)
        .with_max_total_depth(24);
    let synth = MtpGraftSynthesizer::new(cfg);
    let tree = synth.synthesize(&[5, 6, 7], &mtp_branches, &dense_source);

    assert_eq!(
        tree.len(),
        MAX_TREE_NODES,
        "tree must saturate exactly at 128 nodes"
    );
    assert_full_tree_invariants(&tree, MAX_TREE_NODES);

    // Specifically check node 127 (highest bit of u128: `1u128 << 127`).
    let mask_127 = tree.attention_ancestor_mask(127);
    assert_ne!(
        mask_127 & (1u128 << 127),
        0,
        "bit 127 must be set on node 127"
    );
    let mut path_buf = [0u32; MAX_TOTAL_GRAFT_DEPTH];
    let path_len = tree.extract_path_tokens(127, &mut path_buf);
    assert_eq!(path_len, tree.nodes()[127].depth as usize);
    assert_eq!(
        tree.verify_greedy_continuation(&path_buf[..path_len]),
        path_len
    );

    // Verify `compute_causal_attention_masks` rejects malformed node arrays fail-closed.
    let mut masks = [0u128; MAX_TREE_NODES];
    let bad_cycle = [DraftNode {
        token: 1,
        parent: 0, // self-loop (`parent >= idx`)
        depth: 1,
        support_count: 1,
        source_fact_ord: 0,
    }];
    assert_eq!(
        compute_causal_attention_masks(&bad_cycle, &mut masks),
        Err(GraftMaskError::NonTopologicalParent {
            node_idx: 0,
            parent: 0
        })
    );

    let bad_forward_parent = [
        DraftNode {
            token: 1,
            parent: 1, // forward reference (`1 >= 0`)
            depth: 2,
            support_count: 1,
            source_fact_ord: 0,
        },
        DraftNode {
            token: 2,
            parent: -1,
            depth: 1,
            support_count: 1,
            source_fact_ord: 0,
        },
    ];
    assert_eq!(
        compute_causal_attention_masks(&bad_forward_parent, &mut masks),
        Err(GraftMaskError::NonTopologicalParent {
            node_idx: 0,
            parent: 1
        })
    );

    let bad_depth = [
        DraftNode {
            token: 1,
            parent: -1,
            depth: 1,
            support_count: 1,
            source_fact_ord: 0,
        },
        DraftNode {
            token: 2,
            parent: 0,
            depth: 5, // expected 2
            support_count: 1,
            source_fact_ord: 0,
        },
    ];
    assert_eq!(
        compute_causal_attention_masks(&bad_depth, &mut masks),
        Err(GraftMaskError::InvalidDepth {
            node_idx: 1,
            expected: 2,
            actual: 5
        })
    );

    let oversized = [DraftNode::default(); MAX_TREE_NODES + 1];
    assert_eq!(
        compute_causal_attention_masks(&oversized, &mut masks),
        Err(GraftMaskError::ExceedsMaxNodes {
            count: MAX_TREE_NODES + 1
        })
    );
}

#[test]
fn long_context_prefix_scratch_window_and_multi_k_grafting() {
    // Validate strict branch bounds (`1..=4` tokens) and `Q16_ONE` confidence clamping.
    assert!(MtpLookaheadBranch::try_new(&[], Q16_ONE).is_none());
    assert!(MtpLookaheadBranch::try_new(&[1, 2, 3, 4, 5], Q16_ONE).is_none());
    let valid_br = MtpLookaheadBranch::try_new(&[300, 301], Q16_ONE + 5000)
        .expect("2-token MTP branch must be valid")
        .with_step_confidences(&[Q16_ONE, 48_000]);
    assert_eq!(valid_br.confidence_q16, Q16_ONE);
    assert_eq!(valid_br.step_confidence_q16(0), Q16_ONE);
    assert_eq!(valid_br.step_confidence_q16(1), 48_000);

    // Arena has both a `k = 1` match (`[299, 300] -> [801, 802]`) and a `k = 2` match (`[300, 301] -> [901, 902, 903]`).
    let arena = DraftTreeArena::from_token_slices(&[
        &[299u32, 300, 801, 802][..],
        &[300u32, 301, 901, 902, 903][..],
    ]);

    // 512-token generation context ending with `299` (exceeds `PREFIX_SCRATCH_CAP = 64`).
    let mut long_prefix = [7u32; 512];
    long_prefix[511] = 299;

    let cfg = MtpGraftConfig::default().with_graft_all_lookahead_prefixes(true);
    let synth = MtpGraftSynthesizer::new(cfg);
    let tree = synth.synthesize(&long_prefix, &[valid_br], &arena);

    assert_full_tree_invariants(&tree, MAX_TREE_NODES);
    // Both `k = 2` (`[300, 301, 901, 902, 903]`) AND `k = 1` (`[300, 801, 802]`) grafted under `[300]`!
    assert_eq!(
        tree.verify_greedy_continuation(&[300, 301, 901, 902, 903]),
        5
    );
    assert_eq!(tree.verify_greedy_continuation(&[300, 801, 802]), 3);
}

#[test]
fn projected_vocab_modality_guard_blocks_unframed_visual_patches_and_allows_framed_sequences() {
    // Exact projection table from `tests/v050_phase16.rs`:
    //   Text BPE:     0..200_000 -> identity
    //   Visual patch: 0x10_0000..0x10_1000 -> 200_000..204_096 (`200_001` == patch 1)
    //   Framing:      0xF0_0000..0xF0_0020 -> 204_096..204_128 (`204_096` == IMG_START,
    //                                          `204_097` == IMG_END, `204_098` == IMG_ROW)
    let vis_rule = ModalityProjectionRule::new(0x0010_0000, 200_000, 4096);
    let frame_rule = ModalityProjectionRule::new(0x00F0_0000, 204_096, 32);
    let proj = ModalityVocabProjection::new(200_000)
        .with_rule(vis_rule)
        .unwrap()
        .with_rule(frame_rule)
        .unwrap();

    let dec_patch_1 = proj.to_decoder(VISUAL_PATCH_BASE + 1).unwrap();
    let dec_patch_2 = proj.to_decoder(VISUAL_PATCH_BASE + 2).unwrap();
    let dec_img_start = proj.to_decoder(IMG_START).unwrap();
    let dec_img_end = proj.to_decoder(IMG_END).unwrap();
    let dec_img_row = proj.to_decoder(IMG_ROW).unwrap();
    assert_eq!(dec_patch_1, 200_001);
    assert_eq!(dec_img_start, 204_096);
    assert_eq!(dec_img_end, 204_097);
    assert_eq!(dec_img_row, 204_098);

    // Without projection, `200_001` (< 0x10_0000) looks like TextBpe; WITH projection it MUST
    // classify as `VisualSpatial` and `204_096` as `FramingMediaAnchor`!
    assert_eq!(
        classify_projected_modality_plane(dec_patch_1, Some(&proj)),
        Some(ModalityPlane::VisualSpatial)
    );
    assert_eq!(
        classify_projected_modality_plane(dec_img_start, Some(&proj)),
        Some(ModalityPlane::FramingMediaAnchor)
    );
    assert!(!is_legal_projected_modality_transition(
        200,
        dec_patch_1,
        ModalityGuardPolicy::FramedOnly,
        Some(&proj)
    ));
    assert!(is_legal_projected_modality_transition(
        200,
        dec_img_start,
        ModalityGuardPolicy::FramedOnly,
        Some(&proj)
    ));
    assert!(is_legal_projected_modality_transition(
        dec_img_start,
        dec_patch_1,
        ModalityGuardPolicy::FramedOnly,
        Some(&proj)
    ));

    // 1) Unframed projected visual patches in `DraftTreeArena` AND in `MtpLookaheadBranch`
    //    after text prefix `[100, 200]` MUST be blocked under `FramedOnly`!
    let unframed_arena = DraftTreeArena::from_token_slices(&[
        &[100u32, 200, VISUAL_PATCH_BASE + 1, VISUAL_PATCH_BASE + 2][..],
        &[101u32, 102, VISUAL_PATCH_BASE + 1, VISUAL_PATCH_BASE + 2][..],
    ]);
    let unframed_proj_src = ArenaSuffixSource::new(&unframed_arena).with_projection(&proj);

    let mtp_with_unframed_and_text = [
        MtpLookaheadBranch::new(&[dec_patch_1, dec_patch_2], 62_000), // illegal unframed visual MTP
        MtpLookaheadBranch::new(&[101, 102], 58_000), // valid text MTP whose lookahead graft hits unframed patch
    ];
    let synth = MtpGraftSynthesizer::default();
    let blocked_tree =
        synth.synthesize(&[100, 200], &mtp_with_unframed_and_text, &unframed_proj_src);
    assert_full_tree_invariants(&blocked_tree, MAX_TREE_NODES);
    assert_eq!(
        blocked_tree.verify_greedy_continuation(&[dec_patch_1]),
        0,
        "unframed projected visual patch at root MUST be blocked"
    );
    assert_eq!(
        blocked_tree.verify_greedy_continuation(&[101, 102, dec_patch_1]),
        2,
        "unframed projected visual patch in lookahead graft MUST be blocked at token 3"
    );
    assert_eq!(blocked_tree.len(), 2);
    assert!(blocked_tree.stats().modality_blocked_edges >= 3);

    // Empty prefix `&[]` under `FramedOnly` must also reject unframed projected visual patch `200_001`
    // while permitting framed `IMG_START` (`204_096`) -> `200_001`!
    let empty_prefix_tree = synth.synthesize(
        &[],
        &[
            MtpLookaheadBranch::new(&[dec_patch_1], 60_000),
            MtpLookaheadBranch::new(&[dec_img_start, dec_patch_1], 55_000),
        ],
        &unframed_proj_src,
    );
    assert_full_tree_invariants(&empty_prefix_tree, MAX_TREE_NODES);
    assert_eq!(
        empty_prefix_tree.verify_greedy_continuation(&[dec_patch_1]),
        0
    );
    assert_eq!(
        empty_prefix_tree.verify_greedy_continuation(&[dec_img_start, dec_patch_1]),
        2
    );

    // 2) Properly framed projected multimodal sequence (`Text -> IMG_START -> patch1 -> IMG_ROW -> patch2 -> IMG_END -> Text`)
    //    MUST succeed in both Direct Suffix Dominance AND Lookahead Tree Grafting!
    let framed_arena = DraftTreeArena::from_token_slices(&[&[
        100u32,
        200,
        IMG_START,
        VISUAL_PATCH_BASE + 1,
        IMG_ROW,
        VISUAL_PATCH_BASE + 2,
        IMG_END,
        300,
    ][..]]);
    let framed_proj_src = ArenaSuffixSource::new(&framed_arena).with_projection(&proj);

    // 2A) Direct suffix dominance when prefix ends with `IMG_START` (`[100, 200, 204_096]`):
    let direct_framed_tree = synth.synthesize(&[100, 200, dec_img_start], &[], &framed_proj_src);
    assert_full_tree_invariants(&direct_framed_tree, MAX_TREE_NODES);
    assert_eq!(
        direct_framed_tree.verify_greedy_continuation(&[
            dec_patch_1,
            dec_img_row,
            dec_patch_2,
            dec_img_end,
            300,
        ]),
        5
    );

    // 2B) Lookahead grafting on novel text prefix `[50, 60]` when MTP predicts `[204_096, 200_001]`
    //     (`IMG_START -> patch_1`) and synthesizer has `.with_projection(&proj)` directly over `&framed_arena`:
    let synth_proj = MtpGraftSynthesizer::default().with_projection(&proj);
    let mtp_framed = [MtpLookaheadBranch::new(
        &[dec_img_start, dec_patch_1],
        60_000,
    )];
    let grafted_framed_tree = synth_proj.synthesize(&[50, 60], &mtp_framed, &framed_arena);
    assert_full_tree_invariants(&grafted_framed_tree, MAX_TREE_NODES);
    assert_eq!(
        grafted_framed_tree.routing_mode(),
        GraftRoutingMode::MtpWithLookaheadGraft
    );
    assert_eq!(
        grafted_framed_tree.verify_greedy_continuation(&[
            dec_img_start,
            dec_patch_1,
            dec_img_row,
            dec_patch_2,
            dec_img_end,
            300,
        ]),
        6
    );

    // 3) Unmapped non-text decoder tokens (`250_000 >= text_passthrough_limit` with no rule) MUST
    //    fail closed even via `ProjectedSuffixSource` and even under `AllowUnframedCrossModality`!
    let custom_decoder_closure =
        |_q: &[TokenId], _lim: SuffixQueryLimits, out: &mut SuffixProposalBuf| {
            out.clear();
            out.push_chain(-1, &[250_000], 3, 0);
            out.push_chain(-1, &[dec_patch_1], 2, 1);
            out.set_match_meta(2, 55_000);
        };
    let wrapped_custom = ProjectedSuffixSource::new(&custom_decoder_closure, &proj);
    let permissive_synth = MtpGraftSynthesizer::new(
        MtpGraftConfig::default().with_allow_unframed_cross_modality(true),
    );
    let unmapped_tree = permissive_synth.synthesize(
        &[100, 200],
        &[MtpLookaheadBranch::new(&[260_000], 60_000)],
        &wrapped_custom,
    );
    assert_full_tree_invariants(&unmapped_tree, MAX_TREE_NODES);
    assert_eq!(
        unmapped_tree.verify_greedy_continuation(&[250_000]),
        0,
        "unmapped non-text decoder suffix token must fail closed"
    );
    assert_eq!(
        unmapped_tree.verify_greedy_continuation(&[260_000]),
        0,
        "unmapped non-text decoder MTP token must fail closed"
    );
    assert_eq!(
        unmapped_tree.verify_greedy_continuation(&[dec_patch_1]),
        1,
        "mapped projected visual token is allowed under explicit AllowUnframedCrossModality"
    );
}

#[test]
fn shared_prefix_all_8_mtp_branches_survive_in_fallback_and_respect_explicit_strict_cap() {
    let empty_arena = DraftTreeArena::new();
    let shared_mtp: [MtpLookaheadBranch; MAX_MTP_BRANCHES] = [
        MtpLookaheadBranch::new(&[10, 20], 64_000),
        MtpLookaheadBranch::new(&[10, 21], 62_000),
        MtpLookaheadBranch::new(&[10, 22], 60_000),
        MtpLookaheadBranch::new(&[10, 23], 58_000),
        MtpLookaheadBranch::new(&[10, 24], 56_000),
        MtpLookaheadBranch::new(&[10, 25], 54_000),
        MtpLookaheadBranch::new(&[10, 26], 52_000),
        MtpLookaheadBranch::new(&[10, 27], 50_000),
    ];

    // Default config MUST preserve all 8 shared-prefix MTP branches (1 shared root + 8 children = 9 nodes).
    let synth = MtpGraftSynthesizer::default();
    let tree = synth.synthesize(&[1, 2, 3], &shared_mtp, &empty_arena);
    assert_full_tree_invariants(&tree, MAX_TREE_NODES);
    assert_eq!(tree.routing_mode(), GraftRoutingMode::MtpFallbackOnly);
    assert_eq!(
        tree.len(),
        9,
        "1 shared root `10` + 8 children `20..=27` = 9 nodes"
    );
    assert_eq!(tree.stats().deduplicated_edges, 7);
    for tok in 20..=27u32 {
        assert_eq!(
            tree.verify_greedy_continuation(&[10, tok]),
            2,
            "shared-prefix MTP branch [10, {tok}] must survive in fallback mode"
        );
    }

    // Explicit strict `with_max_internal_branch(3)` MUST still be respected, keeping top-3 branches.
    let strict_synth =
        MtpGraftSynthesizer::new(MtpGraftConfig::default().with_max_internal_branch(3));
    let strict_tree = strict_synth.synthesize(&[1, 2, 3], &shared_mtp, &empty_arena);
    assert_full_tree_invariants(&strict_tree, MAX_TREE_NODES);
    assert_eq!(strict_tree.len(), 4);
    assert_eq!(strict_tree.verify_greedy_continuation(&[10, 20]), 2);
    assert_eq!(strict_tree.verify_greedy_continuation(&[10, 21]), 2);
    assert_eq!(strict_tree.verify_greedy_continuation(&[10, 22]), 2);
    assert_eq!(strict_tree.verify_greedy_continuation(&[10, 23]), 1);
}

#[test]
fn reserved_mtp_roots_preserve_distinct_root_branch_slots_and_deduplicate_overlaps() {
    // Arena holds dominant continuations `[30, 31]` (freq 3) and `[40, 41]` (freq 2) after `[1, 2]`.
    let arena_two = DraftTreeArena::from_token_slices(&[
        &[1u32, 2, 30, 31][..],
        &[1u32, 2, 30, 31][..],
        &[1u32, 2, 30, 31][..],
        &[1u32, 2, 40, 41][..],
        &[1u32, 2, 40, 41][..],
    ]);

    let cfg = MtpGraftConfig::default()
        .with_max_root_branch(2)
        .with_dominant_mtp_keep_branches(1)
        .with_lookahead_grafting(false);
    let synth = MtpGraftSynthesizer::new(cfg);

    // 1) Distinct MTP root `[50, 51]` MUST receive a reserved root branch slot alongside `[30, 31]`.
    let tree_distinct = synth.synthesize(
        &[1, 2],
        &[MtpLookaheadBranch::new(&[50, 51], 58_000)],
        &arena_two,
    );
    assert_full_tree_invariants(&tree_distinct, MAX_TREE_NODES);
    assert_eq!(tree_distinct.children_of(-1).count(), 2);
    assert_eq!(tree_distinct.verify_greedy_continuation(&[30, 31]), 2);
    assert_eq!(tree_distinct.verify_greedy_continuation(&[50, 51]), 2);
    assert_eq!(tree_distinct.verify_greedy_continuation(&[40, 41]), 0);

    // 2) Overlapping MTP root `[30, 99]` shares root `30` with suffix's top branch, so ZERO extra
    //    root slot is wasted: BOTH `[30, 31]` AND `[40, 41]` are emitted plus `[30, 99]`!
    let tree_overlap_first = synth.synthesize(
        &[1, 2],
        &[MtpLookaheadBranch::new(&[30, 99], 58_000)],
        &arena_two,
    );
    assert_full_tree_invariants(&tree_overlap_first, MAX_TREE_NODES);
    assert_eq!(tree_overlap_first.children_of(-1).count(), 2);
    assert_eq!(tree_overlap_first.verify_greedy_continuation(&[30, 31]), 2);
    assert_eq!(tree_overlap_first.verify_greedy_continuation(&[40, 41]), 2);
    assert_eq!(tree_overlap_first.verify_greedy_continuation(&[30, 99]), 2);

    // 3) Overlapping MTP root `[50, 99]` matching suffix's 3rd root (`[30, 31]`, `[40, 41]`, `[50, 51]`):
    //    suffix skips `40` so `50` gets the 2nd root slot, preserving `[30, 31]`, `[50, 51]`, AND `[50, 99]`!
    let arena_three = DraftTreeArena::from_token_slices(&[
        &[1u32, 2, 30, 31][..],
        &[1u32, 2, 30, 31][..],
        &[1u32, 2, 30, 31][..],
        &[1u32, 2, 40, 41][..],
        &[1u32, 2, 40, 41][..],
        &[1u32, 2, 50, 51][..],
    ]);
    let tree_overlap_third = synth.synthesize(
        &[1, 2],
        &[MtpLookaheadBranch::new(&[50, 99], 58_000)],
        &arena_three,
    );
    assert_full_tree_invariants(&tree_overlap_third, MAX_TREE_NODES);
    assert_eq!(tree_overlap_third.children_of(-1).count(), 2);
    assert_eq!(tree_overlap_third.verify_greedy_continuation(&[30, 31]), 2);
    assert_eq!(tree_overlap_third.verify_greedy_continuation(&[50, 51]), 2);
    assert_eq!(tree_overlap_third.verify_greedy_continuation(&[50, 99]), 2);
    assert_eq!(tree_overlap_third.verify_greedy_continuation(&[40, 41]), 0);
}

#[test]
fn lookahead_grafting_does_not_truncate_continuations_behind_deduplicated_mtp_nodes() {
    // Exact Devin Finding 4 scenario:
    // `max_nodes = 4`, novel prefix `[1, 2, 3]`, MTP `[10, 20, 30]` (3 nodes, 1 free node left),
    // and Arena holds `[10, 20, 30, 40]`.
    // Grafting at `[10, 20]` deduplicates `30` (0 new nodes) and MUST allocate `40` in the 4th slot!
    let arena = DraftTreeArena::from_token_slices(&[&[10u32, 20, 30, 40][..]]);
    let mtp = [MtpLookaheadBranch::new(&[10, 20, 30], 60_000)];
    let cfg = MtpGraftConfig::default().with_max_nodes(4);
    let synth = MtpGraftSynthesizer::new(cfg);

    let tree = synth.synthesize(&[1, 2, 3], &mtp, &arena);
    assert_full_tree_invariants(&tree, 4);
    assert_eq!(tree.len(), 4);
    assert_eq!(tree.routing_mode(), GraftRoutingMode::MtpWithLookaheadGraft);
    assert_eq!(tree.stats().deduplicated_edges, 1);
    assert_eq!(tree.stats().grafted_nodes_emitted, 1);
    assert_eq!(tree.stats().grafted_branch_count, 1);
    assert_eq!(tree.verify_greedy_continuation(&[10, 20, 30, 40]), 4);

    // Also test deduplication behind `max_internal_branch = 1` when Arena's 2nd branch matches
    // the existing MTP child `[10, 20, 99]` -> `[99, 40]`:
    let arena_fork = DraftTreeArena::from_token_slices(&[
        &[10u32, 20, 30, 40][..],
        &[10u32, 20, 30, 40][..],
        &[10u32, 20, 99, 45][..],
    ]);
    let cfg_strict_branch = MtpGraftConfig::default()
        .with_max_nodes(4)
        .with_max_internal_branch(1);
    let tree_strict = MtpGraftSynthesizer::new(cfg_strict_branch).synthesize(
        &[1, 2, 3],
        &[MtpLookaheadBranch::new(&[10, 20, 99], 60_000)],
        &arena_fork,
    );
    assert_full_tree_invariants(&tree_strict, 4);
    assert_eq!(tree_strict.len(), 4);
    assert_eq!(tree_strict.verify_greedy_continuation(&[10, 20, 99, 45]), 4);
}

#[test]
fn arena_suffix_source_clamps_caller_limits_to_configured_base_cfg_bounds() {
    let arena = DraftTreeArena::from_token_slices(&[
        &[1u32, 2, 10, 11, 12, 13, 14, 15][..],
        &[1u32, 2, 20, 21, 22, 23, 24, 25][..],
        &[1u32, 2, 30, 31, 32, 33, 34, 35][..],
        &[1u32, 2, 40, 41, 42, 43, 44, 45][..],
    ]);

    let strict_base = DraftTreeConfig::default()
        .with_max_depth(3)
        .with_max_branch(2)
        .with_max_nodes(5);
    let src = ArenaSuffixSource::new(&arena).with_draft_config(strict_base);

    // 1) Direct `propose_into` with wide caller `limits` MUST never exceed `strict_base`.
    let mut buf = SuffixProposalBuf::empty();
    src.propose_into(
        &[1, 2],
        SuffixQueryLimits {
            max_depth: 16,
            max_branch: 8,
            max_nodes: 128,
        },
        &mut buf,
    );
    assert!(
        buf.len() <= 5,
        "proposal len {} exceeded base max_nodes=5",
        buf.len()
    );
    let root_children = buf.nodes().iter().filter(|n| n.parent == -1).count();
    assert!(
        root_children <= 2,
        "root children {root_children} exceeded base max_branch=2"
    );
    for n in buf.nodes() {
        assert!(
            n.depth <= 3,
            "node depth {} exceeded base max_depth=3",
            n.depth
        );
    }

    // 2) Full `MtpGraftSynthesizer` with large `MtpGraftConfig` caps also respects `src`'s `base_cfg`.
    let tree = MtpGraftSynthesizer::default().synthesize(&[1, 2], &[], &src);
    assert_full_tree_invariants(&tree, MAX_TREE_NODES);
    assert!(tree.len() <= 5);
    assert!(tree.max_depth_reached() <= 3);
    assert!(tree.children_of(-1).count() <= 2);
}

#[test]
fn asymmetric_root_and_internal_branch_caps_preserve_deeper_suffix_forks() {
    // Prefix `[1, 2]` has root `10` (with internal fork `20` and `30`, higher total freq = 4)
    // and secondary root `40` (with child `50`, freq = 1).
    let arena = DraftTreeArena::from_token_slices(&[
        &[1u32, 2, 10, 20][..],
        &[1u32, 2, 10, 20][..],
        &[1u32, 2, 10, 30][..],
        &[1u32, 2, 10, 30][..],
        &[1u32, 2, 40, 50][..],
    ]);

    // 1) `max_root_branch = 1, max_internal_branch = 2`:
    //    Root is capped to 1 child (`10`), while internal node `10` MUST retain BOTH `20` and `30`!
    let cfg_narrow_root = MtpGraftConfig::default()
        .with_max_root_branch(1)
        .with_max_internal_branch(2);
    let tree_narrow_root =
        MtpGraftSynthesizer::new(cfg_narrow_root).synthesize(&[1, 2], &[], &arena);
    assert_full_tree_invariants(&tree_narrow_root, MAX_TREE_NODES);
    assert_eq!(tree_narrow_root.children_of(-1).count(), 1);
    assert_eq!(tree_narrow_root.verify_greedy_continuation(&[10, 20]), 2);
    assert_eq!(tree_narrow_root.verify_greedy_continuation(&[10, 30]), 2);
    assert_eq!(tree_narrow_root.verify_greedy_continuation(&[40, 50]), 0);

    // 2) Reversed caps `max_root_branch = 2, max_internal_branch = 1`:
    //    Root retains BOTH `10` and `40`, while internal node `10` is capped to 1 child!
    let cfg_narrow_internal = MtpGraftConfig::default()
        .with_max_root_branch(2)
        .with_max_internal_branch(1);
    let tree_narrow_internal =
        MtpGraftSynthesizer::new(cfg_narrow_internal).synthesize(&[1, 2], &[], &arena);
    assert_full_tree_invariants(&tree_narrow_internal, MAX_TREE_NODES);
    assert_eq!(tree_narrow_internal.children_of(-1).count(), 2);
    assert_eq!(
        tree_narrow_internal.verify_greedy_continuation(&[10, 20]),
        2
    );
    assert_eq!(
        tree_narrow_internal.verify_greedy_continuation(&[10, 30]),
        1
    );
    assert_eq!(
        tree_narrow_internal.verify_greedy_continuation(&[40, 50]),
        2
    );
}

#[test]
fn guaranteed_mtp_root_not_starved_under_max_nodes_when_matching_suffix_root_appears_later() {
    // Exact Devin Round-2 Finding #1 regression scenario:
    // `max_nodes = 4`, 1 guaranteed MTP root (`MTP = [40]`), and suffix returns `[30, 31, 32, 33]`
    // first followed by `[40]` second.
    // Stage-1 suffix MUST reserve 1 node slot up front for `[40]` (preventing `[30, 31, 32, 33]`
    // from consuming all 4 slots), then release that slot only when `[40]` itself is inserted at
    // root (`[30, 31, 32]` + `[40]` = 4 nodes total)!
    let custom_suffix =
        |_prefix: &[TokenId], _limits: SuffixQueryLimits, out: &mut SuffixProposalBuf| {
            out.clear();
            out.push_chain(-1, &[30, 31, 32, 33], 4, 0);
            out.push_chain(-1, &[40], 2, 1);
            out.set_match_meta(2, 52_000);
        };

    let cfg = MtpGraftConfig::default()
        .with_max_nodes(4)
        .with_dominant_mtp_keep_branches(1)
        .with_lookahead_grafting(false);
    let synth = MtpGraftSynthesizer::new(cfg);
    let mtp = [MtpLookaheadBranch::new(&[40], 58_000)];

    let tree = synth.synthesize(&[1, 2], &mtp, &custom_suffix);
    assert_full_tree_invariants(&tree, 4);
    assert_eq!(tree.len(), 4);
    assert_eq!(tree.verify_greedy_continuation(&[30, 31, 32]), 3);
    assert_eq!(
        tree.verify_greedy_continuation(&[30, 31, 32, 33]),
        3,
        "4th node of first suffix chain must be held back so guaranteed MTP root [40] fits"
    );
    assert_eq!(
        tree.verify_greedy_continuation(&[40]),
        1,
        "guaranteed MTP root [40] MUST be present at root"
    );
    let root_40_idx = tree
        .nodes()
        .iter()
        .position(|n| n.parent == -1 && n.token == 40)
        .expect("root 40 must exist");
    assert_eq!(
        tree.node_origin(root_40_idx),
        Some(DraftNodeOrigin::MergedMtpAndSuffix)
    );

    // Same scenario backed directly by `DraftTreeArena`:
    let arena = DraftTreeArena::from_token_slices(&[
        &[1u32, 2, 30, 31, 32, 33][..],
        &[1u32, 2, 30, 31, 32, 33][..],
        &[1u32, 2, 30, 31, 32, 33][..],
        &[1u32, 2, 40][..],
    ]);
    let arena_tree = synth.synthesize(&[1, 2], &mtp, &arena);
    assert_full_tree_invariants(&arena_tree, 4);
    assert_eq!(arena_tree.len(), 4);
    assert_eq!(arena_tree.verify_greedy_continuation(&[30, 31, 32]), 3);
    assert_eq!(arena_tree.verify_greedy_continuation(&[40]), 1);

    // When the first suffix chain is short (`[30, 31]`) and `[40, 41]` follows, inserting `[40]`
    // releases its reserved root slot so `[41]` can use the remaining 4th node!
    let short_first_arena = DraftTreeArena::from_token_slices(&[
        &[1u32, 2, 30, 31][..],
        &[1u32, 2, 30, 31][..],
        &[1u32, 2, 40, 41][..],
    ]);
    let full_four_tree = synth.synthesize(&[1, 2], &mtp, &short_first_arena);
    assert_full_tree_invariants(&full_four_tree, 4);
    assert_eq!(full_four_tree.len(), 4);
    assert_eq!(full_four_tree.verify_greedy_continuation(&[30, 31]), 2);
    assert_eq!(full_four_tree.verify_greedy_continuation(&[40, 41]), 2);

    // Also verify Stage-3 multi-root protection: with `max_nodes = 4` and 2 guaranteed MTP roots
    // (`[50, 51, 52, 53]` and `[60]`) alongside dominant suffix `[30, 31]`, rank-0 MTP tail `51`
    // must NOT consume rank-1 MTP's reserved root slot `60`!
    let cfg_two_mtp = MtpGraftConfig::default()
        .with_max_nodes(4)
        .with_dominant_mtp_keep_branches(2)
        .with_lookahead_grafting(false);
    let arena_30_31 =
        DraftTreeArena::from_token_slices(&[&[1u32, 2, 30, 31][..], &[1u32, 2, 30, 31][..]]);
    let tree_two_mtp = MtpGraftSynthesizer::new(cfg_two_mtp).synthesize(
        &[1, 2],
        &[
            MtpLookaheadBranch::new(&[50, 51, 52, 53], 62_000),
            MtpLookaheadBranch::new(&[60], 58_000),
        ],
        &arena_30_31,
    );
    assert_full_tree_invariants(&tree_two_mtp, 4);
    assert_eq!(tree_two_mtp.len(), 4);
    assert_eq!(tree_two_mtp.verify_greedy_continuation(&[30, 31]), 2);
    assert_eq!(tree_two_mtp.verify_greedy_continuation(&[50]), 1);
    assert_eq!(tree_two_mtp.verify_greedy_continuation(&[60]), 1);
}

#[test]
fn vocab_projection_reconciliation_unifies_single_projection_and_rejects_conflicts_before_synthesis(
) {
    use std::cell::Cell;

    let vis_rule = ModalityProjectionRule::new(0x0010_0000, 200_000, 4096);
    // Projection A maps framing (`0xF0_0000..0xF0_0020`) to `204_096..204_128` (`IMG_START = 204_096`).
    let proj_204096 = ModalityVocabProjection::new(200_000)
        .with_rule(vis_rule)
        .unwrap()
        .with_rule(ModalityProjectionRule::new(0x00F0_0000, 204_096, 32))
        .unwrap();
    // Projection B maps framing (`0xF0_0000..0xF0_0020`) to `204_128..204_160` (`IMG_START = 204_128`).
    let proj_204128 = ModalityVocabProjection::new(200_000)
        .with_rule(vis_rule)
        .unwrap()
        .with_rule(ModalityProjectionRule::new(0x00F0_0000, 204_128, 32))
        .unwrap();

    let arena = DraftTreeArena::from_token_slices(&[&[
        100u32,
        200,
        IMG_START,
        VISUAL_PATCH_BASE + 1,
        IMG_END,
        300,
    ][..]]);

    // (a) `ProjectedSuffixSource` with projection (`204_096`) + `MtpGraftSynthesizer` WITHOUT projection:
    //     Synthesizer adopts `204_096` and accepts multimodal tag `204_096` -> `200_001` -> `204_097`!
    let decoder_closure_204096 =
        |q: &[TokenId], _lim: SuffixQueryLimits, out: &mut SuffixProposalBuf| {
            out.clear();
            if q.ends_with(&[100, 200]) {
                out.push_chain(-1, &[204_096, 200_001, 204_097, 300], 3, 0);
                out.set_match_meta(2, 55_000);
            }
        };
    let projected_src_204096 = ProjectedSuffixSource::new(&decoder_closure_204096, &proj_204096);
    assert_eq!(
        projected_src_204096.active_vocab_projection(),
        Some(&proj_204096)
    );
    assert!(!projected_src_204096.supports_projection_override());

    let synth_unprojected = MtpGraftSynthesizer::default();
    let tree_a = synth_unprojected
        .try_synthesize(&[100, 200], &[], &projected_src_204096)
        .expect("single source-level projection must succeed");
    assert_full_tree_invariants(&tree_a, MAX_TREE_NODES);
    assert_eq!(
        tree_a.verify_greedy_continuation(&[204_096, 200_001, 204_097, 300]),
        4,
        "multimodal framing tag 204096 from ProjectedSuffixSource must be accepted"
    );

    // (b) `MtpGraftSynthesizer` with projection (`204_128`) + unprojected `ArenaSuffixSource`:
    //     Projects arena continuations through `204_128` and accepts `204_128` -> `200_001` -> `204_129`!
    let unprojected_arena_src = ArenaSuffixSource::new(&arena);
    assert_eq!(unprojected_arena_src.active_vocab_projection(), None);
    assert!(unprojected_arena_src.supports_projection_override());

    let synth_204128 = MtpGraftSynthesizer::default().with_projection(&proj_204128);
    let tree_b = synth_204128
        .try_synthesize(&[100, 200], &[], &unprojected_arena_src)
        .expect("synthesizer projection with unprojected ArenaSuffixSource must succeed");
    assert_full_tree_invariants(&tree_b, MAX_TREE_NODES);
    assert_eq!(
        tree_b.verify_greedy_continuation(&[204_128, 200_001, 204_129, 300]),
        4,
        "unprojected ArenaSuffixSource must dynamically project & validate under synthesizer's 204128 projection"
    );

    // Identical projection on both synthesizer and source (`204_128 == 204_128`) also succeeds cleanly.
    let matching_arena_src = ArenaSuffixSource::new(&arena).with_projection(&proj_204128);
    let tree_same = synth_204128
        .try_synthesize(&[100, 200], &[], &matching_arena_src)
        .expect("matching synthesizer and source projections must succeed");
    assert_eq!(
        tree_same.verify_greedy_continuation(&[204_128, 200_001, 204_129, 300]),
        4
    );

    // (c) `MtpGraftSynthesizer` with `204_128` + source fixed to `204_096` MUST fail closed with
    //     `Err(MtpGraftError::ConflictingVocabProjection)` BEFORE running Stage-1 suffix lookup!
    struct FixedDecoderSource<'a> {
        proj: &'a ModalityVocabProjection,
        calls: Cell<usize>,
    }
    impl SuffixDraftSource for FixedDecoderSource<'_> {
        fn propose_into(
            &self,
            _query_prefix: &[TokenId],
            _limits: SuffixQueryLimits,
            out: &mut SuffixProposalBuf,
        ) {
            self.calls.set(self.calls.get() + 1);
            out.clear();
            out.push_chain(-1, &[204_096, 200_001, 204_097], 3, 0);
            out.set_match_meta(2, 55_000);
        }

        fn active_vocab_projection(&self) -> Option<&ModalityVocabProjection> {
            Some(self.proj)
        }
    }

    let fixed_src = FixedDecoderSource {
        proj: &proj_204096,
        calls: Cell::new(0),
    };
    assert_eq!(
        synth_204128.try_synthesize(&[100, 200], &[], &fixed_src),
        Err(MtpGraftError::ConflictingVocabProjection)
    );
    assert_eq!(
        fixed_src.calls.get(),
        0,
        "conflicting projection MUST fail before issuing any suffix query"
    );

    assert_eq!(
        synth_204128.try_synthesize(&[100, 200], &[], &projected_src_204096),
        Err(MtpGraftError::ConflictingVocabProjection)
    );
    let pinned_arena_204096 = ArenaSuffixSource::new(&arena).with_projection(&proj_204096);
    assert_eq!(
        synth_204128.try_synthesize(&[100, 200], &[], &pinned_arena_204096),
        Err(MtpGraftError::ConflictingVocabProjection)
    );

    // Nested conflicting `ProjectedSuffixSource` wrappers also fail closed before synthesis.
    let nested_conflict = ProjectedSuffixSource::new(&pinned_arena_204096, &proj_204128);
    assert_eq!(
        synth_unprojected.try_synthesize(&[100, 200], &[], &nested_conflict),
        Err(MtpGraftError::ConflictingVocabProjection)
    );

    // Infallible `synthesize` wrapper also fails closed to an empty tree with zero source calls.
    let fallback_empty = synth_204128.synthesize(&[100, 200], &[], &fixed_src);
    assert!(fallback_empty.is_empty());
    assert_eq!(fallback_empty.routing_mode(), GraftRoutingMode::Empty);
    assert_eq!(fixed_src.calls.get(), 0);
}

#[test]
fn semantically_equivalent_vocab_projections_with_permuted_or_split_rules_succeed_without_false_conflict(
) {
    let image_patch_rule = ModalityProjectionRule::new(0x0010_0000, 200_000, 4096);
    let video_frame_rule = ModalityProjectionRule::new(0x00F0_0000, 204_096, 32);

    // Same disjoint rules added in opposite order (`[ImagePatch, VideoFrame]` vs `[VideoFrame, ImagePatch]`):
    // derived `PartialEq` differs (`proj_patch_first != proj_frame_first`), but their token mappings
    // are 100% identical!
    let proj_patch_first = ModalityVocabProjection::new(200_000)
        .with_rule(image_patch_rule)
        .unwrap()
        .with_rule(video_frame_rule)
        .unwrap();
    let proj_frame_first = ModalityVocabProjection::new(200_000)
        .with_rule(video_frame_rule)
        .unwrap()
        .with_rule(image_patch_rule)
        .unwrap();
    assert_ne!(
        proj_patch_first, proj_frame_first,
        "raw structural PartialEq differs when rule insertion order is reversed"
    );
    assert!(
        vocab_projections_equivalent(&proj_patch_first, &proj_frame_first),
        "semantic equivalence helper MUST treat permuted disjoint rules as equivalent"
    );

    // Contiguous split rules (`2048 + 2048 == 4096`) and identity-abutting passthrough rules are
    // also semantically equivalent.
    let proj_split_patches = ModalityVocabProjection::new(200_000)
        .with_rule(video_frame_rule)
        .unwrap()
        .with_rule(ModalityProjectionRule::new(0x0010_0000, 200_000, 2048))
        .unwrap()
        .with_rule(ModalityProjectionRule::new(0x0010_0800, 202_048, 2048))
        .unwrap();
    assert!(vocab_projections_equivalent(
        &proj_patch_first,
        &proj_split_patches
    ));

    let arena = DraftTreeArena::from_token_slices(&[&[
        100u32,
        200,
        IMG_START,
        VISUAL_PATCH_BASE + 1,
        IMG_ROW,
        VISUAL_PATCH_BASE + 2,
        IMG_END,
        300,
    ][..]]);

    // Synthesizer uses `[ImagePatch, VideoFrame]`; sources use `[VideoFrame, ImagePatch]`.
    let synth = MtpGraftSynthesizer::default().with_projection(&proj_patch_first);
    let arena_src_rev = ArenaSuffixSource::new(&arena).with_projection(&proj_frame_first);
    let wrapped_rev = ProjectedSuffixSource::new(&arena_src_rev, &proj_patch_first);

    // 1) Direct suffix dominance via `ArenaSuffixSource` (`try_synthesize` AND `synthesize`):
    let direct_tree_try = synth
        .try_synthesize(&[100, 200], &[], &arena_src_rev)
        .expect("permuted equivalent rules on ArenaSuffixSource must NOT trigger ConflictingVocabProjection");
    let direct_tree_infallible = synth.synthesize(&[100, 200], &[], &arena_src_rev);
    assert_eq!(direct_tree_try, direct_tree_infallible);
    assert_full_tree_invariants(&direct_tree_try, MAX_TREE_NODES);
    assert_eq!(
        direct_tree_try
            .verify_greedy_continuation(&[204_096, 200_001, 204_098, 200_002, 204_097, 300]),
        6
    );

    // 2) Nested `ProjectedSuffixSource` + Lookahead Tree Grafting (`[204_096, 200_001]` -> `[204_098, 200_002, 204_097, 300]`):
    let decoder_closure = |q: &[TokenId], _lim: SuffixQueryLimits, out: &mut SuffixProposalBuf| {
        out.clear();
        if q.ends_with(&[204_096, 200_001]) {
            out.push_chain(-1, &[204_098, 200_002, 204_097, 300], 3, 0);
            out.set_match_meta(2, 56_000);
        }
    };
    let proj_closure_rev = ProjectedSuffixSource::new(&decoder_closure, &proj_frame_first);
    let mtp_lookahead = [MtpLookaheadBranch::new(&[204_096, 200_001], 60_000)];

    let grafted_from_closure = synth
        .try_synthesize(&[50, 60], &mtp_lookahead, &proj_closure_rev)
        .expect("permuted equivalent rules on ProjectedSuffixSource must succeed");
    assert_full_tree_invariants(&grafted_from_closure, MAX_TREE_NODES);
    assert_eq!(
        grafted_from_closure
            .verify_greedy_continuation(&[204_096, 200_001, 204_098, 200_002, 204_097, 300]),
        6
    );
    let arena_src_same_order = ArenaSuffixSource::new(&arena).with_projection(&proj_patch_first);
    let grafted_from_wrapped_rev = synth
        .try_synthesize(&[50, 60], &mtp_lookahead, &wrapped_rev)
        .expect("nested ProjectedSuffixSource with permuted equivalent rules must succeed");
    assert_eq!(
        grafted_from_wrapped_rev,
        synth.synthesize(&[50, 60], &mtp_lookahead, &arena_src_same_order),
        "permuted equivalent projections must produce bit-exact identical GraftedDraftTree"
    );
    assert_eq!(
        grafted_from_wrapped_rev
            .verify_greedy_continuation(&[204_096, 200_001, 204_098, 200_002, 204_097, 300]),
        6
    );

    // 3) Genuinely different rule offsets (`204_096` vs `204_128`) MUST still return
    //    `Err(MtpGraftError::ConflictingVocabProjection)`!
    let proj_different_offset = ModalityVocabProjection::new(200_000)
        .with_rule(ModalityProjectionRule::new(0x00F0_0000, 204_128, 32))
        .unwrap()
        .with_rule(image_patch_rule)
        .unwrap();
    assert!(!vocab_projections_equivalent(
        &proj_patch_first,
        &proj_different_offset
    ));
    let conflicting_src = ProjectedSuffixSource::new(&decoder_closure, &proj_different_offset);
    assert_eq!(
        synth.try_synthesize(&[50, 60], &mtp_lookahead, &conflicting_src),
        Err(MtpGraftError::ConflictingVocabProjection)
    );
}
