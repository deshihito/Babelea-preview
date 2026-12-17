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
};
use babelea::serialize::mtp_graft::{
    classify_modality_plane, compute_causal_attention_masks, is_legal_modality_transition,
    ArenaSuffixSource, DraftNodeOrigin, GraftMaskError, GraftRoutingMode, GraftedDraftTree,
    ModalityGuardPolicy, MtpGraftConfig, MtpGraftScratch, MtpGraftSynthesizer, MtpLookaheadBranch,
    SuffixProposalBuf, SuffixQueryLimits, MAX_MTP_BRANCHES, MAX_TOTAL_GRAFT_DEPTH, MAX_TREE_NODES,
    Q16_ONE,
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
fn lookahead_tree_grafting_self_dot_grafts_validate_bproof_header_signature_with_higher_expected_length()
 {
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
    assert_eq!(suffix_only_tree.verify_greedy_continuation(oracle_target), 0);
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
    let fact_b = tok.encode_text("pub fn synthesize_with_scratch(&self, prefix_tokens: &[TokenId])");
    let arena = DraftTreeArena::from_token_slices(&[fact_a.as_slice(), fact_b.as_slice()]);
    let arena_src = ArenaSuffixSource::new(&arena);

    // 1) Real BPE tokens for ` self.` + `validate_bproof_header(&self);` (matching leading-space BPE token in `fact_a`)
    let novel_prefix = tok.encode_text("match frame { Some(_) =>");
    let mtp_self_dot = tok.encode_text(" self.");
    assert!(
        mtp_self_dot.len() <= 4 && !mtp_self_dot.is_empty(),
        "o200k ` self.` should fit inside a short MTP branch"
    );
    let full_target = tok.encode_text(" self.validate_bproof_header(&self);");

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
    let opt_in_tree =
        opt_in_synth.synthesize(text_prefix, &mtp_text, &unframed_cross_modal_source);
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
