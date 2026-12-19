//! Phase 20 (Issue #159 / P20-SW5) Dedicated Integration & Verification Suite:
//! Bi-Temporal & Biba-Quarantine-Masked Infinite-Context `u24` Dual Suffix Drafter.

use babelea::atomize::SentenceAtomizer;
use babelea::bpack::{compile_to_bytes, Bpack, BuildOptions};
use babelea::fact::{fact_id_for_source, Day, Fact, FactId, FactKind, SourceRef, TokenId};
use babelea::federated::epistemic_diff::TrustTier as EpistemicDiffTrustTier;
use babelea::index::Index;
use babelea::ingest::ingest;
use babelea::ingest::media_deflate::crc32;
use babelea::resolve::days_from_civil;
use babelea::serialize::draft_tree::{DraftNode, MAX_TREE_NODES};
use babelea::store::Store;
use babelea::tokenizer::suffix_drafter::{
    ActiveEpochFilter, CorpusSpan, ExternalDraftProposal, GlobalSuffixIndex, InfiniteSuffixDrafter,
    SpanValidityMeta, SuffixDraftScratch, SuffixDraftTree, SuffixDrafterConfig, SuffixWireError,
    TrustTier, MAX_INFINITE_DRAFT_DEPTH, MAX_INFINITE_DRAFT_NODES, MAX_INFINITE_SUFFIX_MATCH,
    Q16_ONE, TAG_SUFFIX_AUTOMATON, U24_TOKEN_MASK,
};
use babelea::tokenizer::{O200kTokenizer, Tokenizer};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

struct ThreadCountingAlloc;

thread_local! {
    static COUNTING_ENABLED: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: Delegates directly to `std::alloc::System` while incrementing a thread-local counter
// when enabled on the current test thread.
unsafe impl GlobalAlloc for ThreadCountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING_ENABLED.with(|enabled| {
            if enabled.get() {
                THREAD_ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        COUNTING_ENABLED.with(|enabled| {
            if enabled.get() {
                THREAD_ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING_ENABLED.with(|enabled| {
            if enabled.get() {
                THREAD_ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: ThreadCountingAlloc = ThreadCountingAlloc;

fn measure_thread_allocs<F: FnOnce()>(f: F) -> usize {
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    COUNTING_ENABLED.with(|e| e.set(true));
    f();
    COUNTING_ENABLED.with(|e| e.set(false));
    THREAD_ALLOC_COUNT.with(|c| c.get())
}

fn assert_tree_topological_invariants(tree: &SuffixDraftTree) {
    assert!(tree.len() <= MAX_INFINITE_DRAFT_NODES);
    assert!(tree.matched_suffix_len() <= MAX_INFINITE_SUFFIX_MATCH);
    assert!(tree.max_depth_reached() <= MAX_INFINITE_DRAFT_DEPTH);

    let nodes = tree.nodes();
    for (idx, n) in nodes.iter().enumerate() {
        assert_eq!(n.token, n.token & U24_TOKEN_MASK, "token must fit in u24");
        assert!(
            n.depth >= 1 && (n.depth as usize) <= tree.effective_max_depth(),
            "invalid node depth {} vs effective_max_depth {}",
            n.depth,
            tree.effective_max_depth()
        );
        if n.parent == -1 {
            assert_eq!(n.depth, 1, "root children must have depth 1");
        } else {
            assert!(
                n.parent >= 0 && (n.parent as usize) < idx,
                "topological parent < child violated at idx={idx}, parent={}",
                n.parent
            );
            let p = &nodes[n.parent as usize];
            assert_eq!(
                n.depth,
                p.depth + 1,
                "child depth must equal parent.depth + 1"
            );
        }
        let mask = tree.attention_ancestor_mask(idx);
        assert_ne!(
            mask & (1u128 << idx),
            0,
            "self bit must be set in ancestor mask"
        );
        assert_eq!(
            mask.count_ones() as u8,
            n.depth,
            "ancestor mask popcount must equal 1-based depth"
        );
    }

    let mut exported = [DraftNode::default(); MAX_TREE_NODES];
    let exported_len = tree.export_draft_nodes_into(&mut exported);
    assert_eq!(exported_len, tree.len());
    for i in 0..exported_len {
        assert_eq!(exported[i].token, nodes[i].token);
        assert_eq!(exported[i].parent, nodes[i].parent);
        assert_eq!(exported[i].depth, nodes[i].depth);
        assert_eq!(exported[i].support_count, nodes[i].support_count);
    }
}

#[test]
fn constants_and_zero_heap_alloc_hot_path_verified() {
    assert_eq!(TAG_SUFFIX_AUTOMATON, 24);
    assert_eq!(MAX_INFINITE_SUFFIX_MATCH, 64);
    assert_eq!(MAX_INFINITE_DRAFT_DEPTH, 64);
    assert_eq!(MAX_INFINITE_DRAFT_NODES, 128);

    let span_a: Vec<TokenId> = (100..220).collect();
    let span_b: Vec<TokenId> = (100..140).chain(500..580).collect();
    let spans = [
        CorpusSpan::active_verified(11, &span_a),
        CorpusSpan::active_verified(12, &span_b),
    ];
    let global = GlobalSuffixIndex::build_from_spans(&spans);
    let mut drafter = InfiniteSuffixDrafter::from_global(global);
    let sess_tokens: Vec<TokenId> = (900..990).collect();
    drafter.append_session_tokens(&sess_tokens);

    let mut scratch = SuffixDraftScratch::new();
    let mut tree = SuffixDraftTree::empty();
    let mut best_path = [0u32; MAX_INFINITE_DRAFT_DEPTH];
    let mut draft_nodes = [DraftNode::default(); MAX_TREE_NODES];

    let q_global: Vec<TokenId> = (105..140).collect();
    let q_session: Vec<TokenId> = (910..935).collect();
    let q_miss: Vec<TokenId> = vec![777_777, 888_888, 999_999];
    let filter = ActiveEpochFilter::new(42);

    let allocs = measure_thread_allocs(|| {
        for turn in 0..500usize {
            let q = match turn % 3 {
                0 => q_global.as_slice(),
                1 => q_session.as_slice(),
                _ => q_miss.as_slice(),
            };
            drafter.propose_draft_into(q, &filter, &mut scratch, &mut tree);
            let _ = tree.greedy_best_path_into(&mut best_path);
            let _ = tree.export_draft_nodes_into(&mut draft_nodes);
        }
    });

    assert_eq!(
        allocs, 0,
        "propose_into_scratch hot path must perform ZERO heap allocations across 500 queries"
    );
}

#[test]
fn adaptive_depth_expands_deeply_on_deterministic_code_sql_json_and_shrinks_on_high_entropy() {
    let tok = O200kTokenizer::new();

    let rust_repeat = tok.encode_text(
        "pub fn verify_bpack_section_header(buf: &[u8], expected_tag: u32, min_version: u32) \
         -> Result<SectionDescriptor, WireDecodeError> { \
         if buf.len() < 48 { return Err(WireDecodeError::TruncatedHeader(buf.len())); } \
         let actual_tag = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]); \
         if actual_tag != expected_tag { return Err(WireDecodeError::InvalidTag(actual_tag)); } \
         Ok(SectionDescriptor::from_verified_slice(&buf[..48])) }",
    );
    let sql_repeat = tok.encode_text(
        "SELECT f.fact_id, f.valid_from_epoch, f.invalid_at_epoch, f.trust_tier, s.span_bytes \
         FROM epistemic_facts AS f \
         INNER JOIN bsrc_verified_spans AS s ON s.fact_id = f.fact_id \
         WHERE f.valid_from_epoch <= :current_epoch AND :current_epoch < f.invalid_at_epoch \
         AND f.trust_tier >= 2 ORDER BY f.fact_id ASC LIMIT 128;",
    );
    let json_repeat = tok.encode_text(
        "{\"jsonrpc\":\"2.0\",\"method\":\"babelea.sigma.propose_draft\",\"params\":{\
         \"max_suffix_tokens\":64,\"max_draft_depth\":64,\"max_tree_nodes\":128,\
         \"quarantine_l0_staging\":true,\"bitemporal_filter\":{\"current_epoch\":20261217,\
         \"require_verified_lattice\":true,\"allow_cold_archive\":false}}}",
    );

    assert!(rust_repeat.len() >= 80);
    assert!(sql_repeat.len() >= 75);
    assert!(json_repeat.len() >= 70);

    // Also index a high-entropy 12-way branching template sharing an identical 16-token prefix.
    let high_entropy_prefix: Vec<TokenId> = (40_000..40_016).collect();
    let mut high_entropy_spans: Vec<Vec<TokenId>> = Vec::new();
    for branch in 0..12u32 {
        let mut s = high_entropy_prefix.clone();
        for step in 0..48u32 {
            s.push(50_000 + branch * 100 + step);
        }
        high_entropy_spans.push(s);
    }

    let mut corpus_spans = vec![
        CorpusSpan::active_verified(1, &rust_repeat),
        CorpusSpan::active_verified(2, &sql_repeat),
        CorpusSpan::active_verified(3, &json_repeat),
    ];
    for (i, s) in high_entropy_spans.iter().enumerate() {
        corpus_spans.push(CorpusSpan::active_verified(100 + i as u64, s));
    }

    let drafter =
        InfiniteSuffixDrafter::from_global(GlobalSuffixIndex::build_from_spans(&corpus_spans));
    let filter = ActiveEpochFilter::new(20_261_217);
    let mut scratch = SuffixDraftScratch::new();
    let mut tree = SuffixDraftTree::empty();

    // 1) Deterministic Rust code signature & body repeat -> deep expansion (32..=64 tokens).
    for (label, full_seq) in [
        ("Rust", &rust_repeat),
        ("SQL", &sql_repeat),
        ("JSON", &json_repeat),
    ] {
        let split = 14usize;
        let prefix = &full_seq[..split];
        let oracle_tail = &full_seq[split..];

        drafter.propose_into_scratch(prefix, &filter, &mut scratch, &mut tree);
        assert_tree_topological_invariants(&tree);
        assert_eq!(
            tree.matched_suffix_len(),
            split,
            "{label}: full prefix suffix should match"
        );
        assert_eq!(
            tree.root_entropy_q16(),
            0,
            "{label}: deterministic continuation has 0 entropy"
        );
        assert_eq!(
            tree.root_top_prob_q16(),
            Q16_ONE,
            "{label}: top1 prob must be 1.0 in Q16.16"
        );
        assert_eq!(
            tree.effective_max_depth(),
            64,
            "{label}: deterministic match must unlock full 64-token depth budget"
        );

        let expected_depth = oracle_tail.len().min(64);
        assert!(
            tree.max_depth_reached() >= 32 && tree.max_depth_reached() == expected_depth,
            "{label}: expected deep draft (32..=64), got {}",
            tree.max_depth_reached()
        );
        let accepted = tree.verify_greedy_continuation(oracle_tail);
        assert_eq!(
            accepted, expected_depth,
            "{label}: lossless oracle verification must accept all {expected_depth} drafted tokens"
        );
    }

    // 2) High-entropy 12-way fork -> entropy > 3.5 bits, depth budget & emitted tree shrink sharply!
    drafter.propose_into_scratch(&high_entropy_prefix, &filter, &mut scratch, &mut tree);
    assert_tree_topological_invariants(&tree);
    assert_eq!(tree.matched_suffix_len(), 16);
    assert!(
        tree.root_entropy_q16() >= 3 * Q16_ONE,
        "12-way uniform fork must have >= 3.0 bits empirical entropy, got {}",
        tree.root_entropy_q16()
    );
    assert!(
        tree.effective_max_depth() <= 4,
        "high-entropy fork must shrink effective_max_depth to <= 4, got {}",
        tree.effective_max_depth()
    );
    assert!(
        tree.max_depth_reached() <= 4,
        "high-entropy fork must cap max_depth_reached <= 4, got {}",
        tree.max_depth_reached()
    );
    assert!(
        tree.effective_max_nodes() < MAX_INFINITE_DRAFT_NODES,
        "high-entropy fork must tighten node budget below 128, got {}",
        tree.effective_max_nodes()
    );
}

#[test]
fn bitemporal_expiration_and_biba_l0_staging_contribute_zero_tokens() {
    // Prefix: `[10, 20, 30, 40, 50, 60]` (represents refactored `fn connect_pool(`)
    let shared_prefix = [10u32, 20, 30, 40, 50, 60];

    // Deprecated v1 signature (`valid_from = 0, invalid_at = 100`, L2Verified) repeated 40 times!
    let mut deprecated_v1 = shared_prefix.to_vec();
    deprecated_v1.extend_from_slice(&[9001, 9002, 9003, 9004, 9005]);

    // Future not-yet-valid v3 signature (`valid_from = 200, invalid_at = 999`, L3Axiom) repeated 15 times!
    let mut future_v3 = shared_prefix.to_vec();
    future_v3.extend_from_slice(&[8001, 8002, 8003, 8004]);

    // Untrusted quarantined L0Staging payload (`valid_from = 0, invalid_at = 999`, L0Staging) repeated 30 times!
    let mut quarantined_l0 = shared_prefix.to_vec();
    quarantined_l0.extend_from_slice(&[6661, 6662, 6663, 6664]);

    // ColdArchive evicted span (`valid_from = 0, invalid_at = 999`, ColdArchive) repeated 10 times!
    let mut cold_span = shared_prefix.to_vec();
    cold_span.extend_from_slice(&[7771, 7772, 7773]);

    // Active verified v2 signature (`valid_from = 100, invalid_at = 200`, L2Verified) appearing ONLY ONCE!
    let mut active_v2 = shared_prefix.to_vec();
    let v2_tail: Vec<TokenId> = (2001..2045).collect();
    active_v2.extend_from_slice(&v2_tail);

    let mut spans = Vec::new();
    for i in 0..40u64 {
        spans.push(CorpusSpan::new(
            &deprecated_v1,
            SpanValidityMeta::new(1000 + i, 0, 100, TrustTier::L2Verified),
        ));
    }
    for i in 0..15u64 {
        spans.push(CorpusSpan::new(
            &future_v3,
            SpanValidityMeta::new(2000 + i, 200, 999, TrustTier::L3Axiom),
        ));
    }
    for i in 0..30u64 {
        spans.push(CorpusSpan::new(
            &quarantined_l0,
            SpanValidityMeta::from_epistemic_diff(3000 + i, 0, 999, EpistemicDiffTrustTier::L0),
        ));
    }
    for i in 0..10u64 {
        spans.push(CorpusSpan::new(
            &cold_span,
            SpanValidityMeta::new(4000 + i, 0, 999, TrustTier::ColdArchive),
        ));
    }
    spans.push(CorpusSpan::new(
        &active_v2,
        SpanValidityMeta::new(5000, 100, 200, TrustTier::L2Verified),
    ));

    let mut drafter =
        InfiniteSuffixDrafter::from_global(GlobalSuffixIndex::build_from_spans(&spans));

    // Also inject an L0Staging span and an expired span into the per-session ring!
    let mut sess_l0 = shared_prefix.to_vec();
    sess_l0.extend_from_slice(&[6665, 6666, 6667]);
    drafter.append_session_span(&sess_l0, SpanValidityMeta::l0_staging(6000, 0, 999));

    let mut sess_expired = shared_prefix.to_vec();
    sess_expired.extend_from_slice(&[9009, 9010, 9011]);
    drafter.append_session_span(
        &sess_expired,
        SpanValidityMeta::new(6001, 0, 100, TrustTier::L2Verified),
    );

    // Query right at boundary `current_epoch = 100` (`invalid_at == 100` MUST be expired!).
    let filter_100 = ActiveEpochFilter::new(100);
    let tree_100 = drafter.propose(&shared_prefix, &filter_100);
    assert_tree_topological_invariants(&tree_100);
    assert!(!tree_100.is_empty());
    assert_eq!(tree_100.active_match_count(), 1);

    let forbidden_tokens = [
        9001, 9002, 9003, 9004, 9005, 9009, 9010, 9011, // expired v1
        8001, 8002, 8003, 8004, // future v3
        6661, 6662, 6663, 6664, 6665, 6666, 6667, // quarantined L0Staging
        7771, 7772, 7773, // ColdArchive
    ];
    for node in tree_100.nodes() {
        assert!(
            !forbidden_tokens.contains(&node.token),
            "forbidden expired/future/L0Staging/ColdArchive token {} leaked into draft tree!",
            node.token
        );
        assert_eq!(node.source_fact_id, 5000);
    }
    assert_eq!(
        tree_100.verify_greedy_continuation(&v2_tail),
        v2_tail.len(),
        "entire active v2 signature must be drafted cleanly without v1/L0 interference"
    );

    // Dynamic runtime invalidation of `fact_id = 5000` at epoch 150 -> 0 tokens proposed at epoch 150!
    assert_eq!(drafter.invalidate_fact(5000, 150), 1);
    let tree_150 = drafter.propose(&shared_prefix, &ActiveEpochFilter::new(150));
    assert!(
        tree_150.is_empty(),
        "when all matching spans are expired or L0-quarantined, draft tree must emit 0 tokens"
    );
}

#[test]
fn longest_64_token_u24_suffix_and_online_session_ring_wraparound_work() {
    // Verify full 64-token suffix disambiguation and u24 high-plane tokens (`0x10_0000..=0xFF_FFFF`).
    let mut global_a: Vec<TokenId> = (0..64).map(|i| 0x20_0000 + i).collect();
    global_a.push(0xAB_0001);
    global_a.push(0xAB_0002);

    // Differs ONLY at 64th token from the end (`index 0` of the 64-token suffix)!
    let mut global_b: Vec<TokenId> = (0..64).map(|i| 0x20_0000 + i).collect();
    global_b[0] = 0xFF_FFFF; // max u24 token value!
    global_b.push(0xCD_0001);
    global_b.push(0xCD_0002);

    let spans = [
        CorpusSpan::active_verified(1, &global_a),
        CorpusSpan::active_verified(2, &global_b),
    ];
    // Small 128-token session ring to exercise multiple full ring wrap-arounds.
    let mut drafter = InfiniteSuffixDrafter::new(
        GlobalSuffixIndex::build_from_spans(&spans),
        128,
        SuffixDrafterConfig::default(),
    );

    let filter = ActiveEpochFilter::new(0);
    let prefix_b = &global_b[..64];
    let tree_b = drafter.propose(prefix_b, &filter);
    assert_tree_topological_invariants(&tree_b);
    assert_eq!(tree_b.matched_suffix_len(), 64);
    assert_eq!(tree_b.nodes()[0].token, 0xCD_0001);
    assert_eq!(tree_b.nodes()[1].token, 0xCD_0002);

    // Push > 400 tokens into the 128-token session ring to wrap around 3+ times, then push a fresh
    // 30-token session pattern and verify online session lookup wins over shorter global suffixes.
    for chunk in 0..10u32 {
        let filler: Vec<TokenId> = (0..45).map(|i| 5000 + chunk * 50 + i).collect();
        drafter.append_session_tokens(&filler);
    }
    let session_pattern: Vec<TokenId> = (0..40).map(|i| 0x7F_0000 + i).collect();
    drafter.append_session_tokens(&session_pattern);

    let sess_prefix = &session_pattern[..20];
    let sess_oracle = &session_pattern[20..];
    let sess_tree = drafter.propose(sess_prefix, &filter);
    assert_tree_topological_invariants(&sess_tree);
    assert_eq!(sess_tree.matched_suffix_len(), 20);
    assert_eq!(
        sess_tree.verify_greedy_continuation(sess_oracle),
        sess_oracle.len()
    );
}

#[test]
fn tag_suffix_automaton_wire_roundtrip_and_fail_closed_corruption_rejection() {
    let span1: Vec<TokenId> = vec![0, 42, 199_999, 0x10_0000, 0xFF_FFFE, 0xFF_FFFF];
    let span2: Vec<TokenId> = vec![42, 199_999, 0x10_0000, 777, 888, 999, 1000];
    let span3: Vec<TokenId> = vec![42, 199_999, 0x10_0000, 666, 667];

    let spans = [
        CorpusSpan::new(
            &span1,
            SpanValidityMeta::new(101, -50, 500, TrustTier::L3Axiom),
        ),
        CorpusSpan::new(
            &span2,
            SpanValidityMeta::new(102, 100, 200, TrustTier::L1Corroborated),
        ),
        CorpusSpan::new(&span3, SpanValidityMeta::l0_staging(103, 0, 999)),
    ];

    let orig = GlobalSuffixIndex::build_from_spans(&spans);
    assert_eq!(orig.num_tokens(), 18);
    assert_eq!(orig.packed_arena_bytes().len(), 18 * 3);

    let wire = orig.to_wire_bytes();
    assert_eq!(
        u32::from_le_bytes([wire[8], wire[9], wire[10], wire[11]]),
        TAG_SUFFIX_AUTOMATON
    );

    let decoded =
        GlobalSuffixIndex::from_wire_bytes(&wire).expect("valid TAG_SUFFIX_AUTOMATON wire");
    assert_eq!(decoded.num_tokens(), orig.num_tokens());
    assert_eq!(decoded.num_spans(), orig.num_spans());
    assert_eq!(
        decoded.num_indexed_positions(),
        orig.num_indexed_positions()
    );
    assert_eq!(
        decoded.to_wire_bytes(),
        wire,
        "wire serialization must be deterministic"
    );

    let d1 = InfiniteSuffixDrafter::from_global(orig);
    let d2 = InfiniteSuffixDrafter::from_global(decoded);
    let q = [42u32, 199_999, 0x10_0000];
    for epoch in [50i64, 150, 250] {
        let f = ActiveEpochFilter::new(epoch);
        let t1 = d1.propose(&q, &f);
        let t2 = d2.propose(&q, &f);
        assert_eq!(t1.nodes(), t2.nodes());
        assert_eq!(t1.matched_suffix_len(), t2.matched_suffix_len());
    }

    // 1. Truncated header rejected.
    assert!(matches!(
        GlobalSuffixIndex::from_wire_bytes(&wire[..32]),
        Err(SuffixWireError::TruncatedHeader { .. })
    ));

    // 2. Corrupted magic rejected.
    let mut bad_magic = wire.clone();
    bad_magic[0] ^= 0xFF;
    assert_eq!(
        GlobalSuffixIndex::from_wire_bytes(&bad_magic),
        Err(SuffixWireError::InvalidMagic)
    );

    // 3. Wrong tag rejected.
    let mut bad_tag = wire.clone();
    bad_tag[8..12].copy_from_slice(&99u32.to_le_bytes());
    assert_eq!(
        GlobalSuffixIndex::from_wire_bytes(&bad_tag),
        Err(SuffixWireError::InvalidTag(99))
    );

    // 4. Header single-bit flip rejected by HeaderCrcMismatch before allocation.
    let mut bad_hdr_crc = wire.clone();
    bad_hdr_crc[24] ^= 0x01;
    assert!(matches!(
        GlobalSuffixIndex::from_wire_bytes(&bad_hdr_crc),
        Err(SuffixWireError::HeaderCrcMismatch { .. })
    ));

    // 5. Payload single-bit flip rejected by PayloadCrcMismatch.
    let mut bad_payload_crc = wire.clone();
    let last = bad_payload_crc.len() - 1;
    bad_payload_crc[last] ^= 0x01;
    assert!(matches!(
        GlobalSuffixIndex::from_wire_bytes(&bad_payload_crc),
        Err(SuffixWireError::PayloadCrcMismatch { .. })
    ));

    // 6. Extra trailing byte rejected by LengthMismatch.
    let mut extra_byte = wire.clone();
    extra_byte.push(0);
    assert!(matches!(
        GlobalSuffixIndex::from_wire_bytes(&extra_byte),
        Err(SuffixWireError::LengthMismatch { .. })
    ));

    // 7. Forged valid CRC over invalid TrustTier discriminant (`99`) rejected by CorruptStructure.
    let mut forged_tier = wire.clone();
    forged_tier[48 + 32] = 99; // first span record's trust_tier byte
    let new_payload_crc = crc32(&forged_tier[48..]);
    forged_tier[40..44].copy_from_slice(&new_payload_crc.to_le_bytes());
    assert!(matches!(
        GlobalSuffixIndex::from_wire_bytes(&forged_tier),
        Err(SuffixWireError::CorruptStructure(_))
    ));

    // 8. Forged valid CRC over out-of-bounds RSA position rejected by CorruptStructure.
    let mut forged_rsa = wire.clone();
    let rsa_off = 48 + 3 * 36 + 18 * 3;
    forged_rsa[rsa_off..rsa_off + 4].copy_from_slice(&9999u32.to_le_bytes());
    let new_crc = crc32(&forged_rsa[48..]);
    forged_rsa[40..44].copy_from_slice(&new_crc.to_le_bytes());
    assert!(matches!(
        GlobalSuffixIndex::from_wire_bytes(&forged_rsa),
        Err(SuffixWireError::CorruptStructure(_))
    ));
}

#[test]
fn store_and_bpack_builders_respect_validity_windows() {
    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();

    let ids_v1 = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "Primary database endpoint uses db-v1-legacy.internal on port 5432.",
        "infra",
        10,
    );
    for id in ids_v1 {
        if let Some(f) = store.fact_mut(id) {
            f.valid_from = Some(10);
            f.valid_to = Some(50);
            f.validity_explicit = true;
        }
    }
    let ids_v2 = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "Primary database endpoint uses db-v2-tls.internal on port 6432.",
        "infra",
        50,
    );
    for id in ids_v2 {
        if let Some(f) = store.fact_mut(id) {
            f.valid_from = Some(50);
            f.valid_to = None;
            f.validity_explicit = true;
        }
    }
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "Read replica pool routes analytical SQL queries to replica-ro.internal.",
        "infra",
        50,
    );

    let prefix = tok.encode_text("Primary database endpoint uses");
    let v2_full =
        tok.encode_text("Primary database endpoint uses db-v2-tls.internal on port 6432.");
    let v2_tail = &v2_full[prefix.len()..];

    let drafter_store = InfiniteSuffixDrafter::from_global(GlobalSuffixIndex::build_from_store(
        &store,
        TrustTier::L2Verified,
    ));
    let tree_store = drafter_store.propose(&prefix, &ActiveEpochFilter::new(60));
    assert_eq!(
        tree_store.verify_greedy_continuation(v2_tail),
        v2_tail.len()
    );

    let bpack_bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let bpack = Bpack::from_bytes(bpack_bytes).expect("open in-memory bpack");
    let drafter_bpack = InfiniteSuffixDrafter::from_global(GlobalSuffixIndex::build_from_bpack(
        &bpack,
        None,
        TrustTier::L2Verified,
    ));
    let tree_bpack = drafter_bpack.propose(&prefix, &ActiveEpochFilter::new(60));
    assert_eq!(
        tree_bpack.verify_greedy_continuation(v2_tail),
        v2_tail.len()
    );
}

#[test]
fn corpus_100k_tokens_indexing_and_microsecond_lookup_benchmark() {
    // Construct a deterministic 102,400-token corpus (`512` spans * `200` tokens) combining:
    // - active verified technical patterns,
    // - expired historical spans (`invalid_at <= 500`), and
    // - quarantined `L0Staging` spans.
    const NUM_SPANS: usize = 512;
    const SPAN_LEN: usize = 200;
    let mut raw_spans: Vec<(Vec<TokenId>, SpanValidityMeta)> = Vec::with_capacity(NUM_SPANS);

    let mut state: u64 = 0x5EED_CAFE_BABE_2026;
    let mut next_u24 = || -> TokenId {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        // Mix dense text-range tokens (85%) with high-plane u24 tokens (15%).
        let v = state as u32;
        if (v & 7) == 0 {
            0x10_0000 | (v & 0x0F_FFFF)
        } else {
            v % 32_768
        }
    };

    for s in 0..NUM_SPANS {
        let mut toks = Vec::with_capacity(SPAN_LEN);
        // Deterministic structured header prefix per span family + long deterministic body.
        toks.push(1000 + ((s % 32) as u32));
        toks.push(2000 + ((s / 32) as u32));
        toks.push(3000 + ((s % 64) as u32));
        toks.push(4000 + ((s * 7 % 128) as u32));
        while toks.len() < SPAN_LEN {
            toks.push(next_u24());
        }
        let meta = if s % 5 == 0 {
            // 20% expired spans
            SpanValidityMeta::new(s as u64 + 1, 0, 500, TrustTier::L2Verified)
        } else if s % 7 == 0 {
            // ~11% quarantined L0Staging spans
            SpanValidityMeta::l0_staging(s as u64 + 1, 0, 10_000)
        } else {
            SpanValidityMeta::new(s as u64 + 1, 0, 10_000, TrustTier::L2Verified)
        };
        raw_spans.push((toks, meta));
    }

    let borrowed: Vec<CorpusSpan<'_>> = raw_spans
        .iter()
        .map(|(t, m)| CorpusSpan::new(t.as_slice(), *m))
        .collect();

    let build_start = Instant::now();
    let global = GlobalSuffixIndex::build_from_spans(&borrowed);
    let build_elapsed = build_start.elapsed();

    assert_eq!(global.num_tokens(), NUM_SPANS * SPAN_LEN); // 102,400 tokens
    assert_eq!(global.packed_arena_bytes().len(), NUM_SPANS * SPAN_LEN * 3); // 307,200 bytes (3B/tok)

    let drafter = InfiniteSuffixDrafter::from_global(global);
    let filter = ActiveEpochFilter::new(1_000);
    let mut scratch = SuffixDraftScratch::new();
    let mut tree = SuffixDraftTree::empty();

    // Prepare 256 diverse query prefixes (length 16..48) sampled across active, expired, and miss regions.
    let mut queries: Vec<Vec<TokenId>> = Vec::with_capacity(256);
    for i in 0..256usize {
        let s_idx = (i * 2) % NUM_SPANS;
        let q_end = 24 + (i % 32);
        queries.push(raw_spans[s_idx].0[..q_end].to_vec());
    }

    // Warm up instruction/data caches and verify zero heap allocations on 100k corpus.
    let warm_allocs = measure_thread_allocs(|| {
        for q in &queries[..32] {
            drafter.propose_into_scratch(q, &filter, &mut scratch, &mut tree);
        }
    });
    assert_eq!(warm_allocs, 0);

    // Measure individual query latencies across 512 queries.
    let mut samples_ns: Vec<u128> = Vec::with_capacity(512);
    let mut non_empty_count = 0usize;
    for round in 0..512usize {
        let q = &queries[round & 255];
        let t0 = Instant::now();
        drafter.propose_into_scratch(q, &filter, &mut scratch, &mut tree);
        let dt = t0.elapsed().as_nanos();
        samples_ns.push(dt);
        if !tree.is_empty() {
            non_empty_count += 1;
        }
    }
    assert!(
        non_empty_count >= 300,
        "active queries must produce draft trees"
    );

    samples_ns.sort_unstable();
    let median_us = (samples_ns[samples_ns.len() / 2] as f64) / 1_000.0;
    let p95_us = (samples_ns[(samples_ns.len() * 95) / 100] as f64) / 1_000.0;

    eprintln!(
        "[v060_sw5_100k_bench] tokens={} build_ms={:.2} median_us={:.2} p95_us={:.2}",
        drafter.global_index().num_tokens(),
        build_elapsed.as_secs_f64() * 1_000.0,
        median_us,
        p95_us
    );

    // Release builds strictly enforce Issue #159's `<= 20 us` median SLA; unoptimized debug builds
    // enforce fast sub-millisecond (`<= 250 us`) execution.
    let median_budget_us = if cfg!(debug_assertions) { 250.0 } else { 20.0 };
    assert!(
        median_us <= median_budget_us,
        "100k-token lookup median latency {median_us:.2} us exceeded budget {median_budget_us:.1} us"
    );
}

#[test]
fn multi_branch_tree_expansion_and_adversarial_99pct_expired_block_skip() {
    // 1. Two frequent verified continuations (`Ok(...)` vs `Err(...)`) must BOTH be drafted
    // in topological order inside the same SuffixDraftTree.
    let prefix = [100u32, 200, 300, 400, 500, 600];
    let mut branch_ok = prefix.to_vec();
    let ok_tail: Vec<TokenId> = (1001..1015).collect();
    branch_ok.extend_from_slice(&ok_tail);

    let mut branch_err = prefix.to_vec();
    let err_tail: Vec<TokenId> = (2001..2015).collect();
    branch_err.extend_from_slice(&err_tail);

    // Surround with 500 expired spans matching the exact same prefix to exercise 64-entry
    // `RsaBlockSummary` O(1) skipping across multiple consecutive dead blocks!
    let mut expired_noise = prefix.to_vec();
    expired_noise.extend_from_slice(&[9991, 9992, 9993, 9994]);

    let mut spans = Vec::new();
    for i in 0..250u64 {
        spans.push(CorpusSpan::new(
            &expired_noise,
            SpanValidityMeta::new(10_000 + i, 0, 50, TrustTier::L2Verified),
        ));
    }
    for i in 0..8u64 {
        spans.push(CorpusSpan::new(
            &branch_ok,
            SpanValidityMeta::new(100 + i, 50, 500, TrustTier::L2Verified),
        ));
    }
    for i in 0..6u64 {
        spans.push(CorpusSpan::new(
            &branch_err,
            SpanValidityMeta::new(200 + i, 50, 500, TrustTier::L1Corroborated),
        ));
    }
    for i in 250..500u64 {
        spans.push(CorpusSpan::new(
            &expired_noise,
            SpanValidityMeta::new(10_000 + i, 0, 50, TrustTier::L2Verified),
        ));
    }

    let drafter = InfiniteSuffixDrafter::from_global(GlobalSuffixIndex::build_from_spans(&spans));
    let tree = drafter.propose(&prefix, &ActiveEpochFilter::new(100));
    assert_tree_topological_invariants(&tree);
    assert_eq!(tree.matched_suffix_len(), prefix.len());
    assert_eq!(tree.active_match_count(), 14);

    // Neither branch may contain expired noise tokens `9991..=9994`.
    assert!(tree
        .nodes()
        .iter()
        .all(|n| !(9991..=9994).contains(&n.token)));

    // Both `ok_tail` and `err_tail` must verify deeply through the parallel candidate tree!
    let accepted_ok = tree.verify_greedy_continuation(&ok_tail);
    let accepted_err = tree.verify_greedy_continuation(&err_tail);
    assert!(
        accepted_ok >= 8 && accepted_err >= 8,
        "both high-probability branches must be present in tree (ok={accepted_ok}, err={accepted_err})"
    );
}

#[test]
fn empty_wire_roundtrip_and_forged_unsorted_rsa_or_wrong_rlcp_rejected() {
    let empty = GlobalSuffixIndex::empty();
    let empty_wire = empty.to_wire_bytes();
    let empty_dec = GlobalSuffixIndex::from_wire_bytes(&empty_wire).expect("empty wire roundtrip");
    assert_eq!(empty_dec, empty);

    let s1 = [10u32, 20, 30, 40];
    let s2 = [10u32, 20, 30, 50];
    let idx = GlobalSuffixIndex::build_from_spans(&[
        CorpusSpan::active_verified(1, &s1),
        CorpusSpan::active_verified(2, &s2),
    ]);
    let wire = idx.to_wire_bytes();

    // Forged wrong RLCP value (with valid recomputed payload CRC32) must be rejected!
    let mut bad_rlcp = wire.clone();
    let last_lcp_idx = bad_rlcp.len() - 1;
    bad_rlcp[last_lcp_idx] = bad_rlcp[last_lcp_idx].wrapping_add(1) % 3;
    let crc_a = crc32(&bad_rlcp[48..]);
    bad_rlcp[40..44].copy_from_slice(&crc_a.to_le_bytes());
    assert!(matches!(
        GlobalSuffixIndex::from_wire_bytes(&bad_rlcp),
        Err(SuffixWireError::CorruptStructure(_))
    ));

    // Forged swapped RSA entries (out of canonical lexicographical order, with valid CRC32) rejected!
    let mut swapped_rsa = wire.clone();
    let num_sa = idx.num_indexed_positions();
    let rsa_off = 48 + 2 * 36 + 8 * 3;
    let p0 = u32::from_le_bytes([
        swapped_rsa[rsa_off],
        swapped_rsa[rsa_off + 1],
        swapped_rsa[rsa_off + 2],
        swapped_rsa[rsa_off + 3],
    ]);
    let p1 = u32::from_le_bytes([
        swapped_rsa[rsa_off + 4],
        swapped_rsa[rsa_off + 5],
        swapped_rsa[rsa_off + 6],
        swapped_rsa[rsa_off + 7],
    ]);
    assert!(num_sa >= 2 && p0 != p1);
    swapped_rsa[rsa_off..rsa_off + 4].copy_from_slice(&p1.to_le_bytes());
    swapped_rsa[rsa_off + 4..rsa_off + 8].copy_from_slice(&p0.to_le_bytes());
    let crc_b = crc32(&swapped_rsa[48..]);
    swapped_rsa[40..44].copy_from_slice(&crc_b.to_le_bytes());
    assert!(matches!(
        GlobalSuffixIndex::from_wire_bytes(&swapped_rsa),
        Err(SuffixWireError::CorruptStructure(_))
    ));
}

#[test]
fn store_and_bpack_single_day_final_day_and_supersession_handover_parity() {
    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();

    // 1. Single-day explicit validity: `(on 1889, May 6)` -> valid_from == valid_to == day_1889_05_06.
    let single_stmt =
        "Eiffel Tower Universal Exposition inauguration gala opened to the public (on 1889, May 6).";
    let single_id = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        single_stmt,
        "history",
        days_from_civil(1889, 5, 6),
    )[0];
    let day_1889_05_06 = days_from_civil(1889, 5, 6);
    {
        let f = store.get(single_id).expect("single-day fact stored");
        assert_eq!(f.valid_from, Some(day_1889_05_06));
        assert_eq!(f.valid_to, Some(day_1889_05_06));
        assert!(f.validity_explicit);
        assert!(f.superseded_by.is_none());
    }

    // 2. Multi-day explicit validity: `(from 1940, July 10 to 1944, August 20)`.
    let multi_stmt =
        "Provisional wartime broadcast relay operated from Clermont station (from 1940, July 10 to 1944, August 20).";
    let multi_id = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        multi_stmt,
        "history",
        days_from_civil(1944, 9, 1),
    )[0];
    let day_1940_07_10 = days_from_civil(1940, 7, 10);
    let day_1944_08_20 = days_from_civil(1944, 8, 20);
    {
        let f = store.get(multi_id).expect("multi-day fact stored");
        assert_eq!(f.valid_from, Some(day_1940_07_10));
        assert_eq!(f.valid_to, Some(day_1944_08_20));
        assert!(f.validity_explicit);
        assert!(f.superseded_by.is_none());
    }

    // 3. Next-day automatic supersession: old valid on 2026-05-01, superseded on 2026-05-02.
    let kyoto_stmt = "Alice Smith works in Kyoto on 2026-05-01.";
    let tokyo_stmt = "Alice Smith works in Tokyo on 2026-05-02.";
    let kyoto_id = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        kyoto_stmt,
        "hr-p1",
        days_from_civil(2026, 5, 1),
    )[0];
    let tokyo_id = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        tokyo_stmt,
        "hr-p2",
        days_from_civil(2026, 5, 2),
    )[0];
    let day_2026_05_01 = days_from_civil(2026, 5, 1);
    let day_2026_05_02 = days_from_civil(2026, 5, 2);
    {
        let old_f = store.get(kyoto_id).unwrap();
        assert_eq!(old_f.superseded_by, Some(tokyo_id));
        assert_eq!(old_f.valid_from, Some(day_2026_05_01));
        assert_eq!(old_f.valid_to, Some(day_2026_05_02));
    }

    // 4. Same-day automatic supersession: both on 2026-06-10, second supersedes first immediately.
    let same_old_stmt = "Bob Jones works in Osaka on 2026-06-10.";
    let same_new_stmt = "Bob Jones works in Sapporo on 2026-06-10.";
    let same_old_id = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        same_old_stmt,
        "net-p1",
        days_from_civil(2026, 6, 10),
    )[0];
    let same_new_id = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        same_new_stmt,
        "net-p2",
        days_from_civil(2026, 6, 11),
    )[0];
    let day_2026_06_10 = days_from_civil(2026, 6, 10);
    {
        let old_f = store.get(same_old_id).unwrap();
        assert_eq!(old_f.superseded_by, Some(same_new_id));
        assert_eq!(old_f.valid_from, Some(day_2026_06_10));
        assert_eq!(old_f.valid_to, Some(day_2026_06_10));
    }

    // 5. Explicit `Day::MAX` open-ended sentinel fact (must not wrap on `saturating_add(1)`).
    let sentinel_stmt = "Immutable root cryptographic anchor uses ed25519-v1.";
    let sentinel_id = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        sentinel_stmt,
        "crypto",
        days_from_civil(2026, 1, 1),
    )[0];
    if let Some(f) = store.fact_mut(sentinel_id) {
        f.valid_from = Some(0);
        f.valid_to = Some(Day::MAX);
        f.validity_explicit = true;
    }

    let drafter_store = InfiniteSuffixDrafter::from_global(GlobalSuffixIndex::build_from_store(
        &store,
        TrustTier::L2Verified,
    ));
    let bpack_bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let bpack = Bpack::from_bytes(bpack_bytes).expect("open compiled bpack");
    let drafter_bpack = InfiniteSuffixDrafter::from_global(GlobalSuffixIndex::build_from_bpack(
        &bpack,
        None,
        TrustTier::L2Verified,
    ));

    let single_prefix = tok.encode_text("Eiffel Tower Universal Exposition inauguration");
    let single_full = store.get(single_id).unwrap().block.tokens.clone();
    let single_tail = &single_full[single_prefix.len()..];

    let multi_prefix = tok.encode_text("Provisional wartime broadcast relay");
    let multi_full = store.get(multi_id).unwrap().block.tokens.clone();
    let multi_tail = &multi_full[multi_prefix.len()..];

    let alice_prefix = tok.encode_text("Alice Smith works in");
    let kyoto_full = store.get(kyoto_id).unwrap().block.tokens.clone();
    let kyoto_tail = &kyoto_full[alice_prefix.len()..];
    let tokyo_full = store.get(tokyo_id).unwrap().block.tokens.clone();
    let tokyo_tail = &tokyo_full[alice_prefix.len()..];

    let bob_prefix = tok.encode_text("Bob Jones works in");
    let same_old_full = store.get(same_old_id).unwrap().block.tokens.clone();
    let same_old_tail = &same_old_full[bob_prefix.len()..];
    let same_new_full = store.get(same_new_id).unwrap().block.tokens.clone();
    let same_new_tail = &same_new_full[bob_prefix.len()..];

    let sentinel_prefix = tok.encode_text("Immutable root cryptographic anchor");
    let sentinel_full = store.get(sentinel_id).unwrap().block.tokens.clone();
    let sentinel_tail = &sentinel_full[sentinel_prefix.len()..];
    assert!(
        !single_tail.is_empty()
            && !multi_tail.is_empty()
            && !kyoto_tail.is_empty()
            && !tokyo_tail.is_empty()
            && !same_old_tail.is_empty()
            && !same_new_tail.is_empty()
            && !sentinel_tail.is_empty()
    );

    for (label, drafter) in [("Store", &drafter_store), ("Bpack", &drafter_bpack)] {
        // (a) Single-day `(on 1889, May 6)`: absent on May 5, present on May 6, absent on May 7.
        assert!(
            drafter
                .propose(&single_prefix, &ActiveEpochFilter::new(day_1889_05_06 - 1))
                .is_empty(),
            "{label}: single-day fact must not draft before valid day"
        );
        let on_single = drafter.propose(&single_prefix, &ActiveEpochFilter::new(day_1889_05_06));
        assert_tree_topological_invariants(&on_single);
        assert_eq!(
            on_single.verify_greedy_continuation(single_tail),
            single_tail.len(),
            "{label}: single-day fact MUST draft on its valid day (1889-05-06)"
        );
        assert!(
            drafter
                .propose(&single_prefix, &ActiveEpochFilter::new(day_1889_05_06 + 1))
                .is_empty(),
            "{label}: single-day fact must expire on the day after (1889-05-07)"
        );

        // (b) Multi-day `[1940-07-10, 1944-08-20]`: present on final day, absent day after.
        assert!(
            drafter
                .propose(&multi_prefix, &ActiveEpochFilter::new(day_1940_07_10 - 1))
                .is_empty(),
            "{label}: multi-day fact must not draft before start day"
        );
        let on_first = drafter.propose(&multi_prefix, &ActiveEpochFilter::new(day_1940_07_10));
        assert_eq!(
            on_first.verify_greedy_continuation(multi_tail),
            multi_tail.len()
        );
        let on_final = drafter.propose(&multi_prefix, &ActiveEpochFilter::new(day_1944_08_20));
        assert_eq!(
            on_final.verify_greedy_continuation(multi_tail),
            multi_tail.len(),
            "{label}: multi-day fact MUST draft on its inclusive final valid day"
        );
        assert!(
            drafter
                .propose(&multi_prefix, &ActiveEpochFilter::new(day_1944_08_20 + 1))
                .is_empty(),
            "{label}: multi-day fact must expire on day after final valid day"
        );

        // (c) Next-day supersession: Kyoto drafts on May 1, does NOT revive on handover May 2.
        let on_may1 = drafter.propose(&alice_prefix, &ActiveEpochFilter::new(day_2026_05_01));
        assert_eq!(
            on_may1.active_match_count(),
            1,
            "{label}: only Kyoto active on May 1"
        );
        assert_eq!(
            on_may1.verify_greedy_continuation(kyoto_tail),
            kyoto_tail.len(),
            "{label}: historical Kyoto fact should still draft at May 1 snapshot"
        );
        let on_may2 = drafter.propose(&alice_prefix, &ActiveEpochFilter::new(day_2026_05_02));
        assert_eq!(
            on_may2.active_match_count(),
            1,
            "{label}: superseded Kyoto fact MUST NOT revive alongside Tokyo on handover day May 2"
        );
        assert_eq!(
            on_may2.verify_greedy_continuation(tokyo_tail),
            tokyo_tail.len()
        );
        assert_eq!(on_may2.verify_greedy_continuation(kyoto_tail), 0);

        // (d) Same-day supersession: old Osaka fact contributes 0 tokens on 2026-06-10.
        let on_jun10 = drafter.propose(&bob_prefix, &ActiveEpochFilter::new(day_2026_06_10));
        assert_eq!(
            on_jun10.active_match_count(),
            1,
            "{label}: same-day superseded fact must be immediately inactive on 2026-06-10"
        );
        assert_eq!(
            on_jun10.verify_greedy_continuation(same_new_tail),
            same_new_tail.len()
        );
        assert_eq!(on_jun10.verify_greedy_continuation(same_old_tail), 0);

        // (e) Open-ended `Day::MAX` sentinel remains active at high epochs.
        let on_far_future = drafter.propose(
            &sentinel_prefix,
            &ActiveEpochFilter::new(days_from_civil(2999, 12, 31)),
        );
        assert_eq!(
            on_far_future.verify_greedy_continuation(sentinel_tail),
            sentinel_tail.len(),
            "{label}: Day::MAX sentinel must remain open-ended"
        );
    }
}

#[test]
fn session_ring_many_short_spans_preserve_un_evicted_matches_and_zero_alloc() {
    let mut drafter = InfiniteSuffixDrafter::default();
    assert_eq!(drafter.session_ring().capacity(), 16_384);
    assert_eq!(drafter.session_ring().span_capacity(), 16_384);

    // 1. Seed `[10, 20, 30]` as an isolated verified session span (`3` tokens).
    drafter.append_session_span(&[10, 20, 30], SpanValidityMeta::active_verified(1));

    // Empty 0-token spans must be pure no-ops that consume neither token slots nor span metadata slots.
    for _ in 0..2_000 {
        drafter.append_session_span(&[], SpanValidityMeta::active_verified(999_999));
        drafter.append_session_tokens(&[]);
    }
    assert_eq!(drafter.session_ring().active_tokens_len(), 3);

    // 2. Push `1,100` distinct 1-token spans (`> 1,024` legacy fixed span ring limit).
    for i in 0..1_100u32 {
        let single_tok = [1_000 + i];
        drafter.append_session_span(
            &single_tok,
            SpanValidityMeta::active_verified(100 + i as u64),
        );
    }
    assert_eq!(drafter.session_ring().active_tokens_len(), 1_103);

    let filter = ActiveEpochFilter::new(0);
    let mut scratch = SuffixDraftScratch::new();
    let mut tree = SuffixDraftTree::empty();

    let allocs = measure_thread_allocs(|| {
        drafter.propose_into_scratch(&[10, 20], &filter, &mut scratch, &mut tree);
    });
    assert_eq!(allocs, 0, "propose_into_scratch must allocate 0 heap bytes");
    assert_tree_topological_invariants(&tree);
    assert_eq!(tree.matched_suffix_len(), 2);
    assert_eq!(tree.len(), 1);
    assert_eq!(
        tree.nodes()[0].token,
        30,
        "[10, 20] must STILL propose 30 after 1,100 short 1-token spans"
    );

    // 3. Fill up to exact 16,384-token capacity (`1,103 + 15,281 = 16,384` tokens across `16,382` spans).
    for i in 1_100..16_381u32 {
        let single_tok = [1_000 + i];
        drafter.append_session_span(
            &single_tok,
            SpanValidityMeta::active_verified(100 + i as u64),
        );
    }
    assert_eq!(drafter.session_ring().active_tokens_len(), 16_384);
    drafter.propose_into_scratch(&[10, 20], &filter, &mut scratch, &mut tree);
    assert_eq!(
        tree.nodes().first().map(|n| n.token),
        Some(30),
        "[10, 20] must remain live right up to exact 16,384-token ring capacity"
    );

    // 4. Pushing 1 more token (`16,385`th token) evicts `seq = 0` (`10`), retiring `[10, 20]`.
    drafter.append_session_span(&[999_001], SpanValidityMeta::active_verified(99_999));
    drafter.propose_into_scratch(&[10, 20], &filter, &mut scratch, &mut tree);
    assert!(
        tree.is_empty(),
        "once token seq=0 is evicted past capacity, [10, 20] must cleanly expire"
    );

    // 5. Large >65,535-token session ring (`131,072` tokens) handles >65,536 spans without u16 slot wrap.
    let mut large_drafter = InfiniteSuffixDrafter::new(
        GlobalSuffixIndex::empty(),
        131_072,
        SuffixDrafterConfig::default(),
    );
    large_drafter.append_session_span(&[10, 20, 30], SpanValidityMeta::active_verified(1));
    for i in 0..66_000u32 {
        large_drafter.append_session_span(
            &[10_000 + i],
            SpanValidityMeta::active_verified(1_000 + i as u64),
        );
    }
    let large_tree = large_drafter.propose(&[10, 20], &filter);
    assert_eq!(
        large_tree.nodes().first().map(|n| n.token),
        Some(30),
        "131,072-token ring must preserve [10, 20] -> 30 across >65,536 1-token spans"
    );
}

#[test]
fn adversarial_u24_overflow_empty_roundtrip_and_32bit_wire_bounds() {
    // 1. Empty index (`0` spans / `0` tokens) AND single-token (`1` span / `1` token / `0` SA) roundtrips.
    let empty_from_spans = GlobalSuffixIndex::build_from_spans(&[]);
    assert_eq!(empty_from_spans.num_spans(), 0);
    assert_eq!(empty_from_spans.num_tokens(), 0);
    assert_eq!(empty_from_spans.num_indexed_positions(), 0);
    let empty_wire = empty_from_spans.to_wire_bytes();
    assert_eq!(empty_wire.len(), 48);
    let empty_decoded =
        GlobalSuffixIndex::from_wire_bytes(&empty_wire).expect("0-span/0-token wire roundtrip");
    assert_eq!(empty_decoded, GlobalSuffixIndex::empty());
    assert!(InfiniteSuffixDrafter::from_global(empty_decoded)
        .propose(&[1, 2, 3], &ActiveEpochFilter::new(0))
        .is_empty());

    let one_tok = [0xFF_FFFFu32];
    let single_tok_idx =
        GlobalSuffixIndex::build_from_spans(&[CorpusSpan::active_verified(7, &one_tok)]);
    assert_eq!(single_tok_idx.num_spans(), 1);
    assert_eq!(single_tok_idx.num_tokens(), 1);
    assert_eq!(single_tok_idx.num_indexed_positions(), 0);
    let single_wire = single_tok_idx.to_wire_bytes();
    let single_decoded =
        GlobalSuffixIndex::from_wire_bytes(&single_wire).expect("1-token/0-SA wire roundtrip");
    assert_eq!(single_decoded, single_tok_idx);

    // 2. `u24` overflow handling (`> 0xFF_FFFF`): never aliases lower 24 bits in build, session, query, or oracle.
    let global_span_with_overflow = [10u32, 20, 0x0100_001E, 40, 50, 60];
    let normal_span = [100u32, 200, 30];
    let global = GlobalSuffixIndex::build_from_spans(&[
        CorpusSpan::active_verified(1, &global_span_with_overflow),
        CorpusSpan::active_verified(2, &normal_span),
    ]);
    let mut drafter = InfiniteSuffixDrafter::from_global(global);
    drafter.append_session_tokens(&[70, 80, 0x0200_005A, 90, 91, 92]);

    let filter = ActiveEpochFilter::new(0);
    // `[10, 20]` was followed by `0x0100_001E` (`> 0xFF_FFFF`), NOT `0x1E` (`30`): must emit 0 tokens!
    assert!(
        drafter.propose(&[10, 20], &filter).is_empty(),
        "out-of-range >0xFF_FFFF continuation token must not truncate into 0x1E"
    );
    // `[70, 80]` in session stream was followed by `0x0200_005A`: must emit 0 tokens (neither 0x5A nor 90)!
    assert!(
        drafter.propose(&[70, 80], &filter).is_empty(),
        "session stream must split cleanly at >0xFF_FFFF token without stitching 80 -> 90"
    );
    // Valid sub-spans after the `> 0xFF_FFFF` boundary still draft normally!
    assert_eq!(
        drafter
            .propose(&[40, 50], &filter)
            .nodes()
            .first()
            .map(|n| n.token),
        Some(60)
    );
    assert_eq!(
        drafter
            .propose(&[90, 91], &filter)
            .nodes()
            .first()
            .map(|n| n.token),
        Some(92)
    );
    // Query containing `0x0100_0064` (`0x0100_0064 & 0xFF_FFFF == 100`) before `200` MUST NOT alias `[100, 200]`!
    assert!(
        drafter.propose(&[0x0100_0064, 200], &filter).is_empty(),
        "query token >0xFF_FFFF must not alias lower-24-bit corpus token 100"
    );
    // `verify_greedy_continuation` must reject oracle tokens `> 0xFF_FFFF` instead of masking to 24 bits!
    let valid_tree = drafter.propose(&[100, 200], &filter);
    assert_eq!(valid_tree.verify_greedy_continuation(&[30]), 1);
    assert_eq!(
        valid_tree.verify_greedy_continuation(&[0x0100_0000 | 30]),
        0,
        "oracle token >0xFF_FFFF must never verify against u24 draft token 30"
    );

    // 3. Adversarial wire headers: `MAX_WIRE_TOKENS + 1` and >2 GiB 32-bit wasm32 overflow headers fail closed.
    let build_forged_header = |num_spans: u32, num_tokens: u32, num_sa: u32| -> Vec<u8> {
        let mut hdr = Vec::with_capacity(48);
        hdr.extend_from_slice(b"BSAU\x00\x01\x00\x00");
        hdr.extend_from_slice(&TAG_SUFFIX_AUTOMATON.to_le_bytes());
        hdr.extend_from_slice(&1u32.to_le_bytes()); // version
        hdr.extend_from_slice(&1u32.to_le_bytes()); // flags = U24_PACKED
        hdr.extend_from_slice(&num_spans.to_le_bytes());
        hdr.extend_from_slice(&num_tokens.to_le_bytes());
        hdr.extend_from_slice(&num_sa.to_le_bytes());
        hdr.extend_from_slice(&64u32.to_le_bytes()); // max_suffix_match
        let h_crc = crc32(&hdr[..36]);
        hdr.extend_from_slice(&h_crc.to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes()); // payload_crc
        hdr.extend_from_slice(&0u32.to_le_bytes()); // reserved
        hdr
    };

    // Exceeds MAX_WIRE_TOKENS (64M + 1).
    let over_max_toks = build_forged_header(1, 64 * 1024 * 1024 + 1, 64 * 1024 * 1024);
    assert!(matches!(
        GlobalSuffixIndex::from_wire_bytes(&over_max_toks),
        Err(SuffixWireError::ResourceLimitExceeded(_))
    ));

    // `num_spans > num_tokens` rejected before allocation.
    let spans_gt_toks = build_forged_header(10, 5, 0);
    assert!(matches!(
        GlobalSuffixIndex::from_wire_bytes(&spans_gt_toks),
        Err(SuffixWireError::CorruptStructure(_))
    ));

    // 60M spans * 36B + 60M * 3B = 2.34 GB (> i32::MAX on wasm32; LengthMismatch on 64-bit, ResourceLimitExceeded on wasm32).
    let huge_32bit = build_forged_header(60_000_000, 60_000_000, 0);
    assert!(matches!(
        GlobalSuffixIndex::from_wire_bytes(&huge_32bit),
        Err(SuffixWireError::LengthMismatch { .. } | SuffixWireError::ResourceLimitExceeded(_))
    ));
}

#[test]
fn bpack_and_store_early_supersession_of_explicit_future_end_date_parity() {
    let tok = O200kTokenizer::new();
    let base = days_from_civil(2026, 12, 18);

    // -------------------------------------------------------------------------
    // 1. Real `ingest` pipeline (same shape as `src/ingest.rs:1534-1568`):
    //    `old` has explicit `[2020, 2030]` (`valid_to = 2030-12-31` survives `apply_supersession`),
    //    `new` supersedes `old` starting `2025-01-01`.
    // -------------------------------------------------------------------------
    let mut store_ing = Store::new();
    let mut index_ing = Index::new();
    let kyoto_ing_id = ingest(
        &mut store_ing,
        &mut index_ing,
        &SentenceAtomizer,
        &tok,
        "Alice Smith works in Kyoto (from 2020 to 2030).",
        "patch-a",
        base,
    )[0];
    let osaka_ing_id = ingest(
        &mut store_ing,
        &mut index_ing,
        &SentenceAtomizer,
        &tok,
        "Alice Smith works in Osaka (from 2025).",
        "patch-b",
        base,
    )[0];

    assert_eq!(
        store_ing.get(kyoto_ing_id).unwrap().superseded_by,
        Some(osaka_ing_id)
    );
    assert_eq!(
        store_ing.get(kyoto_ing_id).unwrap().valid_to,
        Some(days_from_civil(2030, 12, 31)),
        "Store::apply_supersession preserves explicit valid_to = 2030-12-31"
    );

    let bpack_ing_bytes = compile_to_bytes(&store_ing, &index_ing, &tok, &BuildOptions::default());
    let bpack_ing = Bpack::from_bytes(bpack_ing_bytes).expect("open ingested bpack");

    let drafter_store_ing = InfiniteSuffixDrafter::from_store(&store_ing, TrustTier::L2Verified);
    let drafter_bpack_ing =
        InfiniteSuffixDrafter::from_bpack(&bpack_ing, None, TrustTier::L2Verified);

    let shared_ing_prefix = tok.encode_text("Alice Smith works in");
    let kyoto_ing_full = store_ing.get(kyoto_ing_id).unwrap().block.tokens.clone();
    let osaka_ing_full = store_ing.get(osaka_ing_id).unwrap().block.tokens.clone();
    let kyoto_ing_tail = &kyoto_ing_full[shared_ing_prefix.len()..];
    let osaka_ing_tail = &osaka_ing_full[shared_ing_prefix.len()..];
    assert!(!kyoto_ing_tail.is_empty() && !osaka_ing_tail.is_empty());

    // At as_of = 2024: BOTH Store and Bpack draft Kyoto and exclude Osaka identically!
    let as_of_2024_day = ActiveEpochFilter::new(days_from_civil(2024, 6, 15));
    let tree_store_2024 = drafter_store_ing.propose(&shared_ing_prefix, &as_of_2024_day);
    let tree_bpack_2024 = drafter_bpack_ing.propose(&shared_ing_prefix, &as_of_2024_day);
    assert_eq!(tree_store_2024.nodes(), tree_bpack_2024.nodes());
    assert_eq!(tree_bpack_2024.active_match_count(), 1);
    assert_eq!(
        tree_bpack_2024.verify_greedy_continuation(kyoto_ing_tail),
        kyoto_ing_tail.len()
    );
    assert_eq!(
        tree_bpack_2024.verify_greedy_continuation(osaka_ing_tail),
        0
    );

    // At as_of = 2025 (handover start and mid-year): BOTH exclude Kyoto and draft Osaka identically!
    for day_2025 in [days_from_civil(2025, 1, 1), days_from_civil(2025, 7, 1)] {
        let f_2025 = ActiveEpochFilter::new(day_2025);
        let tree_store_2025 = drafter_store_ing.propose(&shared_ing_prefix, &f_2025);
        let tree_bpack_2025 = drafter_bpack_ing.propose(&shared_ing_prefix, &f_2025);
        assert_eq!(
            tree_store_2025.nodes(),
            tree_bpack_2025.nodes(),
            "Store and Bpack draft trees must match bit-for-bit at day {day_2025}"
        );
        assert_eq!(tree_bpack_2025.active_match_count(), 1);
        assert_eq!(
            tree_bpack_2025.verify_greedy_continuation(kyoto_ing_tail),
            0,
            "Kyoto (valid_to 2030, superseded 2025) MUST NOT leak into Bpack drafts in 2025"
        );
        assert_eq!(
            tree_bpack_2025.verify_greedy_continuation(osaka_ing_tail),
            osaka_ing_tail.len()
        );
    }

    // -------------------------------------------------------------------------
    // 2. Direct `Store` API (`"Alice worked in Kyoto from 2020 to 2030"` superseded
    //    early by `"Alice works in Osaka since 2025"` with integer year epochs `2020..=2030` / `2025`):
    // -------------------------------------------------------------------------
    let mk_direct_fact = |stmt: &str, pack: &str, vf: Option<Day>, vt: Option<Day>| -> Fact {
        let block = tok.encode_fact(stmt);
        let id = fact_id_for_source(&block, pack, None);
        Fact {
            id,
            surface_tokens: block.tokens.clone(),
            folded_tokens: Vec::new(),
            word_hashes: Vec::new(),
            block,
            entities: Vec::new(),
            kind: FactKind::Assertion,
            valid_from: vf,
            valid_to: vt,
            validity_explicit: vt.is_some(),
            recorded_at: 2026,
            supersedes: None,
            superseded_by: None,
            subject: Some("Alice".to_string()),
            predicate: Some("work_location".to_string()),
            predicate_token_seqs: Vec::new(),
            predicate_ids: Vec::new(),
            source: SourceRef {
                pack: pack.to_string(),
                span: (0, stmt.len()),
                title: None,
            },
            relation: None,
            extra_relations: Vec::new(),
            typed_edges: Vec::new(),
            derived_from: Vec::new(),
            derivation_depth: 0,
        }
    };

    let mut store_dir = Store::new();
    let mut index_dir = Index::new();
    let f_kyoto = mk_direct_fact(
        "Alice worked in Kyoto from 2020 to 2030",
        "hr-old",
        Some(2020),
        Some(2030),
    );
    let f_osaka = mk_direct_fact(
        "Alice works in Osaka since 2025",
        "hr-new",
        Some(2025),
        None,
    );
    let kyoto_dir_id = f_kyoto.id;
    let osaka_dir_id = f_osaka.id;
    let kyoto_dir_toks = f_kyoto.block.tokens.clone();
    let osaka_dir_toks = f_osaka.block.tokens.clone();

    index_dir.add(&f_kyoto);
    store_dir.insert(f_kyoto);
    index_dir.add(&f_osaka);
    store_dir.insert(f_osaka);
    store_dir.apply_supersession(osaka_dir_id, kyoto_dir_id);
    assert_eq!(store_dir.get(kyoto_dir_id).unwrap().valid_to, Some(2030));

    let bpack_dir = Bpack::from_bytes(compile_to_bytes(
        &store_dir,
        &index_dir,
        &tok,
        &BuildOptions::default(),
    ))
    .expect("open direct Store bpack");

    let cfg_1tok = SuffixDrafterConfig::default().with_suffix_window(1, 64);
    let drafter_store_dir = InfiniteSuffixDrafter::from_global(
        GlobalSuffixIndex::build_from_store(&store_dir, TrustTier::L2Verified),
    )
    .with_config(cfg_1tok);
    let drafter_bpack_dir = InfiniteSuffixDrafter::from_global(
        GlobalSuffixIndex::build_from_bpack(&bpack_dir, None, TrustTier::L2Verified),
    )
    .with_config(cfg_1tok);

    let alice_q = tok.encode_text("Alice");
    let kyoto_worked_q = tok.encode_text("Alice worked");
    let kyoto_dir_tail = &kyoto_dir_toks[alice_q.len()..];
    let osaka_dir_tail = &osaka_dir_toks[alice_q.len()..];

    // At as_of = 2024: BOTH draft Kyoto and exclude Osaka!
    let t_store_dir_2024 = drafter_store_dir.propose(&alice_q, &ActiveEpochFilter::new(2024));
    let t_bpack_dir_2024 = drafter_bpack_dir.propose(&alice_q, &ActiveEpochFilter::new(2024));
    assert_eq!(t_store_dir_2024.nodes(), t_bpack_dir_2024.nodes());
    assert_eq!(t_bpack_dir_2024.active_match_count(), 1);
    assert!(t_bpack_dir_2024
        .nodes()
        .iter()
        .all(|n| n.source_fact_id == kyoto_dir_id));
    assert_eq!(
        t_bpack_dir_2024.verify_greedy_continuation(kyoto_dir_tail),
        kyoto_dir_tail
            .len()
            .min(t_bpack_dir_2024.effective_max_depth())
    );

    // At as_of = 2025: BOTH exclude Kyoto completely (even on `"Alice worked in"`) and draft Osaka!
    let t_store_dir_2025 = drafter_store_dir.propose(&alice_q, &ActiveEpochFilter::new(2025));
    let t_bpack_dir_2025 = drafter_bpack_dir.propose(&alice_q, &ActiveEpochFilter::new(2025));
    assert_eq!(t_store_dir_2025.nodes(), t_bpack_dir_2025.nodes());
    assert_eq!(t_bpack_dir_2025.active_match_count(), 1);
    assert!(t_bpack_dir_2025
        .nodes()
        .iter()
        .all(|n| n.source_fact_id == osaka_dir_id));
    assert_eq!(
        t_bpack_dir_2025.verify_greedy_continuation(osaka_dir_tail),
        osaka_dir_tail.len()
    );
    assert!(drafter_store_dir
        .propose(&kyoto_worked_q, &ActiveEpochFilter::new(2025))
        .is_empty());
    assert!(
        drafter_bpack_dir
            .propose(&kyoto_worked_q, &ActiveEpochFilter::new(2025))
            .is_empty(),
        "Bpack drafter must exclude superseded Kyoto fact at as_of = 2025 even on exact Kyoto prefix"
    );

    // -------------------------------------------------------------------------
    // 3. Timeless superseder (`valid_from == None`) replacing bounded `[2020, 2030]` fact:
    //    `build_from_store` and `build_from_bpack` must produce identical intervals!
    // -------------------------------------------------------------------------
    let mut store_tl = Store::new();
    let mut index_tl = Index::new();
    let f_old_tl = mk_direct_fact(
        "Alice worked in Kyoto from 2020 to 2030",
        "tl-old",
        Some(2020),
        Some(2030),
    );
    let f_new_tl = mk_direct_fact("Alice works in Nagoya permanently", "tl-new", None, None);
    let old_tl_id = f_old_tl.id;
    let new_tl_id = f_new_tl.id;
    let nagoya_tail = f_new_tl.block.tokens[alice_q.len()..].to_vec();
    index_tl.add(&f_old_tl);
    store_tl.insert(f_old_tl);
    index_tl.add(&f_new_tl);
    store_tl.insert(f_new_tl);
    store_tl.apply_supersession(new_tl_id, old_tl_id);

    let bpack_tl = Bpack::from_bytes(compile_to_bytes(
        &store_tl,
        &index_tl,
        &tok,
        &BuildOptions::default(),
    ))
    .expect("open timeless superseder bpack");

    let d_store_tl =
        InfiniteSuffixDrafter::from_store(&store_tl, TrustTier::L2Verified).with_config(cfg_1tok);
    let d_bpack_tl = InfiniteSuffixDrafter::from_bpack(&bpack_tl, None, TrustTier::L2Verified)
        .with_config(cfg_1tok);
    for epoch in [2020i64, 2024, 2025] {
        let f = ActiveEpochFilter::new(epoch);
        let ts = d_store_tl.propose(&alice_q, &f);
        let tb = d_bpack_tl.propose(&alice_q, &f);
        assert_eq!(
            ts.nodes(),
            tb.nodes(),
            "timeless superseder parity at epoch {epoch}"
        );
        assert_eq!(
            tb.verify_greedy_continuation(&nagoya_tail),
            nagoya_tail.len()
        );
        assert!(d_bpack_tl.propose(&kyoto_worked_q, &f).is_empty());
    }

    // -------------------------------------------------------------------------
    // 4. Explicit caller cutoff override API (`from_bpack_with_cutoffs`):
    // -------------------------------------------------------------------------
    let d_override = InfiniteSuffixDrafter::from_bpack_with_cutoffs(
        &bpack_dir,
        None,
        TrustTier::L2Verified,
        &[(kyoto_dir_id, 2023)],
    )
    .with_config(cfg_1tok);
    assert!(!d_override
        .propose(&kyoto_worked_q, &ActiveEpochFilter::new(2022))
        .is_empty());
    assert!(
        d_override
            .propose(&kyoto_worked_q, &ActiveEpochFilter::new(2023))
            .is_empty(),
        "explicit cutoff override must expire fact at custom epoch 2023"
    );
}

#[test]
fn session_ring_dead_end_and_colliding_short_spans_never_hide_resident_completions() {
    let filter = ActiveEpochFilter::new(100);
    let mut scratch = SuffixDraftScratch::new();
    let mut tree = SuffixDraftTree::empty();

    // (a) `[10, 20, 30]` followed by `1,025` 1-token spans `[99]`.
    let mut drafter_a = InfiniteSuffixDrafter::default();
    drafter_a.append_session_span(&[10, 20, 30], SpanValidityMeta::active_verified(1));
    for i in 0..1_025u64 {
        drafter_a.append_session_span(&[99], SpanValidityMeta::active_verified(10 + i));
    }
    let allocs_a = measure_thread_allocs(|| {
        drafter_a.propose_into_scratch(&[10, 20], &filter, &mut scratch, &mut tree);
    });
    assert_eq!(allocs_a, 0);
    assert_eq!(tree.nodes().first().map(|n| n.token), Some(30));

    // (b) `[10, 20, 30]` followed by `1,025` dead-end 2-token spans `[10, 20]` (identical `head2` bucket!).
    let mut drafter_b = InfiniteSuffixDrafter::default();
    drafter_b.append_session_span(&[10, 20, 30], SpanValidityMeta::active_verified(1));
    for i in 0..1_025u64 {
        drafter_b.append_session_span(&[10, 20], SpanValidityMeta::active_verified(10 + i));
    }
    assert_eq!(drafter_b.session_ring().active_tokens_len(), 3 + 2 * 1_025);
    let allocs_b = measure_thread_allocs(|| {
        drafter_b.propose_into_scratch(&[10, 20], &filter, &mut scratch, &mut tree);
    });
    assert_eq!(allocs_b, 0);
    assert_tree_topological_invariants(&tree);
    assert_eq!(
        tree.nodes().first().map(|n| n.token),
        Some(30),
        "1,025 dead-end [10, 20] spans within 16,384-token capacity must NEVER hide [10, 20] -> 30"
    );

    // (c) `[10, 20, 30]` followed by `1,025` expired/quarantined 3-token `[10, 20, 99]` spans
    // (non-terminal `20` linked into the exact same `head2` chain, exceeding old 512-probe limit!).
    let mut drafter_c = InfiniteSuffixDrafter::default();
    drafter_c.append_session_span(&[10, 20, 30], SpanValidityMeta::active_verified(1));
    for i in 0..1_025u64 {
        let meta = if i % 2 == 0 {
            SpanValidityMeta::new(100 + i, 0, 50, TrustTier::L2Verified) // expired at epoch 100
        } else {
            SpanValidityMeta::l0_staging(100 + i, 0, 500) // quarantined L0Staging
        };
        drafter_c.append_session_span(&[10, 20, 99], meta);
    }
    let allocs_c = measure_thread_allocs(|| {
        drafter_c.propose_into_scratch(&[10, 20], &filter, &mut scratch, &mut tree);
    });
    assert_eq!(allocs_c, 0);
    assert_eq!(
        tree.nodes().first().map(|n| n.token),
        Some(30),
        "chain probing bounded by ring capacity must traverse >1,025 inactive same-bucket entries"
    );

    // (d) 1-token suffix mode (`min_suffix_len = 1`): `[20, 30]` followed by `1,025` dead-end `[20]` spans.
    let mut drafter_d = InfiniteSuffixDrafter::default()
        .with_config(SuffixDrafterConfig::default().with_suffix_window(1, 64));
    drafter_d.append_session_span(&[20, 30], SpanValidityMeta::active_verified(1));
    for i in 0..1_025u64 {
        drafter_d.append_session_span(&[20], SpanValidityMeta::active_verified(10 + i));
    }
    let tree_d = drafter_d.propose(&[20], &filter);
    assert_eq!(tree_d.nodes().first().map(|n| n.token), Some(30));
}

#[test]
fn bpack_4000_superseded_entities_8000_facts_scales_linearly_under_500ms_with_exact_parity() {
    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();

    const NUM_ENTITIES: usize = 4_000;
    let mut sample_probes: Vec<(Vec<TokenId>, FactId, FactId)> = Vec::new();

    for i in 0..NUM_ENTITIES {
        // Unique capitalized entity name `Worker{i}x` so every entity hashes to its own O(1) slot bucket.
        let subj = format!("Worker{i:04}x");
        // Mix exact-predicate pairs (90%) and stemmed-predicate direct-Store pairs (10%) to exercise
        // BOTH `by_exact_slot` and `by_subject_kind` O(N) hash-bucket paths!
        let (old_stmt, new_stmt) = if i % 10 == 0 {
            (
                format!("{subj} worked in Kyoto from 2020 to 2030."),
                format!("{subj} works in Osaka since 2025."),
            )
        } else {
            (
                format!("{subj} works in Kyoto (from 2020 to 2030)."),
                format!("{subj} works in Osaka (from 2025)."),
            )
        };

        let old_block = tok.encode_fact(&old_stmt);
        let old_id = fact_id_for_source(&old_block, "batch-old", None);
        let f_old = Fact {
            id: old_id,
            surface_tokens: old_block.tokens.clone(),
            folded_tokens: Vec::new(),
            word_hashes: Vec::new(),
            block: old_block,
            entities: Vec::new(),
            kind: FactKind::Assertion,
            valid_from: Some(2020),
            valid_to: Some(2030),
            validity_explicit: true,
            recorded_at: 2020,
            supersedes: None,
            superseded_by: None,
            subject: Some(subj.clone()),
            predicate: Some("works in".to_string()),
            predicate_token_seqs: Vec::new(),
            predicate_ids: Vec::new(),
            source: SourceRef {
                pack: "batch-old".to_string(),
                span: (0, old_stmt.len()),
                title: None,
            },
            relation: None,
            extra_relations: Vec::new(),
            typed_edges: Vec::new(),
            derived_from: Vec::new(),
            derivation_depth: 0,
        };

        let new_block = tok.encode_fact(&new_stmt);
        let new_id = fact_id_for_source(&new_block, "batch-new", None);
        let f_new = Fact {
            id: new_id,
            surface_tokens: new_block.tokens.clone(),
            folded_tokens: Vec::new(),
            word_hashes: Vec::new(),
            block: new_block,
            entities: Vec::new(),
            kind: FactKind::Assertion,
            valid_from: Some(2025),
            valid_to: None,
            validity_explicit: true,
            recorded_at: 2025,
            supersedes: None,
            superseded_by: None,
            subject: Some(subj.clone()),
            predicate: Some("works in".to_string()),
            predicate_token_seqs: Vec::new(),
            predicate_ids: Vec::new(),
            source: SourceRef {
                pack: "batch-new".to_string(),
                span: (0, new_stmt.len()),
                title: None,
            },
            relation: None,
            extra_relations: Vec::new(),
            typed_edges: Vec::new(),
            derived_from: Vec::new(),
            derivation_depth: 0,
        };

        index.add(&f_old);
        store.insert(f_old);
        index.add(&f_new);
        store.insert(f_new);
        store.apply_supersession(new_id, old_id);

        if i % 250 == 0 || i == NUM_ENTITIES - 1 {
            sample_probes.push((tok.encode_text(&subj), old_id, new_id));
        }
    }

    assert_eq!(store.len(), NUM_ENTITIES * 2); // 8,000 facts (4,000 superseded)
    let bpack_bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let bpack = Bpack::from_bytes(bpack_bytes).expect("open 8,000-fact bpack");

    let t0 = Instant::now();
    let global_bpack = GlobalSuffixIndex::build_from_bpack(&bpack, None, TrustTier::L2Verified);
    let build_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    eprintln!(
        "[v060_sw5_bpack_8k_supersession_scale] facts={} build_from_bpack_ms={build_ms:.2}",
        bpack.num_facts()
    );
    let budget_ms = if cfg!(debug_assertions) { 1_500.0 } else { 500.0 };
    assert!(
        build_ms < budget_ms,
        "O(N) hash-bucketed build_from_bpack on 8,000 facts (4,000 superseded) took {build_ms:.2} ms (expected < {budget_ms:.0} ms)"
    );

    let cfg = SuffixDrafterConfig::default().with_suffix_window(1, 64);
    let drafter_bpack = InfiniteSuffixDrafter::from_global(global_bpack).with_config(cfg);
    let drafter_store =
        InfiniteSuffixDrafter::from_store(&store, TrustTier::L2Verified).with_config(cfg);

    let f_2024 = ActiveEpochFilter::new(2024);
    let f_2025 = ActiveEpochFilter::new(2025);
    for (q_subj, old_id, new_id) in &sample_probes {
        let ts_2024 = drafter_store.propose(q_subj, &f_2024);
        let tb_2024 = drafter_bpack.propose(q_subj, &f_2024);
        assert_eq!(ts_2024.nodes(), tb_2024.nodes());
        assert_eq!(tb_2024.active_match_count(), 1);
        assert!(tb_2024.nodes().iter().all(|n| n.source_fact_id == *old_id));

        let ts_2025 = drafter_store.propose(q_subj, &f_2025);
        let tb_2025 = drafter_bpack.propose(q_subj, &f_2025);
        assert_eq!(ts_2025.nodes(), tb_2025.nodes());
        assert_eq!(tb_2025.active_match_count(), 1);
        assert!(tb_2025.nodes().iter().all(|n| n.source_fact_id == *new_id));
    }
}

#[test]
fn bpack_mixed_subject_hint_and_unhinted_successor_cutoff_parity() {
    let tok = O200kTokenizer::new();
    let day_2020 = days_from_civil(2020, 1, 1);
    let day_2024 = days_from_civil(2024, 6, 1);
    let day_2025 = days_from_civil(2025, 1, 1);
    let day_2026 = days_from_civil(2026, 6, 1);
    let day_2030 = days_from_civil(2030, 12, 31);

    let mk_fact = |t: &dyn Tokenizer,
                   stmt: &str,
                   pack: &str,
                   subj_hint: Option<&str>,
                   vf: Option<Day>,
                   vt: Option<Day>,
                   rec: Day|
     -> Fact {
        let block = t.encode_fact(stmt);
        let id = fact_id_for_source(&block, pack, None);
        Fact {
            id,
            surface_tokens: block.tokens.clone(),
            folded_tokens: Vec::new(),
            word_hashes: Vec::new(),
            block,
            entities: Vec::new(),
            kind: FactKind::Assertion,
            valid_from: vf,
            valid_to: vt,
            validity_explicit: true,
            recorded_at: rec,
            supersedes: None,
            superseded_by: None,
            subject: subj_hint.map(ToString::to_string),
            predicate: Some("she told to work in".to_string()),
            predicate_token_seqs: Vec::new(),
            predicate_ids: Vec::new(),
            source: SourceRef {
                pack: pack.to_string(),
                span: (0, stmt.len()),
                title: None,
            },
            relation: None,
            extra_relations: Vec::new(),
            typed_edges: Vec::new(),
            derived_from: Vec::new(),
            derivation_depth: 0,
        }
    };

    // -------------------------------------------------------------------------
    // 1. Tier 2A exact decoded-slot match with mixed subject hint (`TAG_SPAN_SCOPE`
    //    stores `hash("alice")` on Fact 0 vs. `hash("she")` on unhinted Fact 1):
    // -------------------------------------------------------------------------
    let mut store = Store::new();
    let mut index = Index::new();
    let f_kyoto = mk_fact(
        &tok,
        "She told Alice to work in Kyoto (from 2020 to 2030).",
        "mixed-old",
        Some("Alice"),
        Some(day_2020),
        Some(day_2030),
        day_2020,
    );
    let f_osaka = mk_fact(
        &tok,
        "She told Alice to work in Osaka (from 2025).",
        "mixed-new",
        None,
        Some(day_2025),
        None,
        day_2025,
    );
    let kyoto_id = f_kyoto.id;
    let osaka_id = f_osaka.id;
    let kyoto_toks = f_kyoto.block.tokens.clone();
    let osaka_toks = f_osaka.block.tokens.clone();

    index.add(&f_kyoto);
    store.insert(f_kyoto);
    index.add(&f_osaka);
    store.insert(f_osaka);
    store.apply_supersession(osaka_id, kyoto_id);
    assert_eq!(store.get(kyoto_id).unwrap().superseded_by, Some(osaka_id));
    assert_eq!(store.get(kyoto_id).unwrap().valid_to, Some(day_2030));

    let bpack = Bpack::from_bytes(compile_to_bytes(
        &store,
        &index,
        &tok,
        &BuildOptions::default(),
    ))
    .expect("open mixed-hint bpack");
    assert_eq!(bpack.num_facts(), 2);
    let h0 = bpack
        .fact_span_scope(0)
        .expect("scope 0")
        .subj_entity_hash32;
    let h1 = bpack
        .fact_span_scope(1)
        .expect("scope 1")
        .subj_entity_hash32;
    assert!(
        h0 != 0 && h1 != 0 && h0 != h1,
        "TAG_SPAN_SCOPE must hold two distinct non-zero subj_entity_hash32 values ({h0:#x} vs {h1:#x})"
    );

    let drafter_store = InfiniteSuffixDrafter::from_store(&store, TrustTier::L2Verified);
    let drafter_bpack = InfiniteSuffixDrafter::from_bpack(&bpack, None, TrustTier::L2Verified);

    let prefix = tok.encode_text("She told Alice to work in");
    let kyoto_tail = &kyoto_toks[prefix.len()..];
    let osaka_tail = &osaka_toks[prefix.len()..];
    assert!(!kyoto_tail.is_empty() && !osaka_tail.is_empty());

    // At 2024: BOTH Store and Bpack draft Kyoto and exclude Osaka identically!
    let ts_2024 = drafter_store.propose(&prefix, &ActiveEpochFilter::new(day_2024));
    let tb_2024 = drafter_bpack.propose(&prefix, &ActiveEpochFilter::new(day_2024));
    assert_eq!(ts_2024.nodes(), tb_2024.nodes());
    assert_eq!(tb_2024.active_match_count(), 1);
    assert_eq!(
        tb_2024.verify_greedy_continuation(kyoto_tail),
        kyoto_tail.len()
    );
    assert_eq!(tb_2024.verify_greedy_continuation(osaka_tail), 0);

    // At 2025 and 2026: BOTH exclude Kyoto (0 leaked Kyoto tokens) and draft Osaka identically!
    for day_post in [day_2025, day_2026] {
        let f_post = ActiveEpochFilter::new(day_post);
        let ts_post = drafter_store.propose(&prefix, &f_post);
        let tb_post = drafter_bpack.propose(&prefix, &f_post);
        assert_eq!(
            ts_post.nodes(),
            tb_post.nodes(),
            "mixed subject-hint Store vs Bpack draft trees must match at day {day_post}"
        );
        assert_eq!(tb_post.active_match_count(), 1);
        assert_eq!(
            tb_post.verify_greedy_continuation(kyoto_tail),
            0,
            "superseded Kyoto fact must NOT leak into Bpack drafts when successor lacked subject hint"
        );
        assert_eq!(
            tb_post.verify_greedy_continuation(osaka_tail),
            osaka_tail.len()
        );
    }

    // -------------------------------------------------------------------------
    // 2. Tier 2B stemmed-predicate fallback (`worked` -> `works`) with mixed subject hint:
    // -------------------------------------------------------------------------
    let mut store_stem = Store::new();
    let mut index_stem = Index::new();
    let f_stem_old = mk_fact(
        &tok,
        "She told Alice that she worked in Kyoto from 2020 to 2030.",
        "stem-old",
        Some("Alice"),
        Some(day_2020),
        Some(day_2030),
        day_2020,
    );
    let f_stem_new = mk_fact(
        &tok,
        "She told Alice that she works in Osaka since 2025.",
        "stem-new",
        None,
        Some(day_2025),
        None,
        day_2025,
    );
    let stem_old_id = f_stem_old.id;
    let stem_new_id = f_stem_new.id;
    let stem_prefix = tok.encode_text("She told Alice that she");
    let stem_old_tail = f_stem_old.block.tokens[stem_prefix.len()..].to_vec();
    let stem_new_tail = f_stem_new.block.tokens[stem_prefix.len()..].to_vec();
    index_stem.add(&f_stem_old);
    store_stem.insert(f_stem_old);
    index_stem.add(&f_stem_new);
    store_stem.insert(f_stem_new);
    store_stem.apply_supersession(stem_new_id, stem_old_id);

    let bpack_stem = Bpack::from_bytes(compile_to_bytes(
        &store_stem,
        &index_stem,
        &tok,
        &BuildOptions::default(),
    ))
    .expect("open mixed-hint stemmed bpack");
    let ds_stem = InfiniteSuffixDrafter::from_store(&store_stem, TrustTier::L2Verified);
    let db_stem = InfiniteSuffixDrafter::from_bpack(&bpack_stem, None, TrustTier::L2Verified);
    assert_eq!(
        ds_stem
            .propose(&stem_prefix, &ActiveEpochFilter::new(day_2024))
            .nodes(),
        db_stem
            .propose(&stem_prefix, &ActiveEpochFilter::new(day_2024))
            .nodes()
    );
    let tb_stem_2024 = db_stem.propose(&stem_prefix, &ActiveEpochFilter::new(day_2024));
    assert_eq!(tb_stem_2024.active_match_count(), 1);
    assert!(tb_stem_2024
        .nodes()
        .iter()
        .all(|n| n.source_fact_id == stem_old_id));
    assert_eq!(
        tb_stem_2024.verify_greedy_continuation(&stem_old_tail),
        stem_old_tail.len()
    );

    let tb_stem_2026 = db_stem.propose(&stem_prefix, &ActiveEpochFilter::new(day_2026));
    assert_eq!(
        ds_stem
            .propose(&stem_prefix, &ActiveEpochFilter::new(day_2026))
            .nodes(),
        tb_stem_2026.nodes()
    );
    assert_eq!(tb_stem_2026.active_match_count(), 1);
    assert!(tb_stem_2026
        .nodes()
        .iter()
        .all(|n| n.source_fact_id == stem_new_id));
    assert!(
        db_stem
            .propose(
                &tok.encode_text("She told Alice that she worked"),
                &ActiveEpochFilter::new(day_2026),
            )
            .is_empty(),
        "superseded worked-in-Kyoto fact must be completely excluded at 2026"
    );
    assert_eq!(
        tb_stem_2026.verify_greedy_continuation(&stem_new_tail),
        stem_new_tail.len()
    );

    // -------------------------------------------------------------------------
    // 3. Tier 3 non-invertible `u24` word-hash Tokenizer fallback with mixed subject hint:
    // -------------------------------------------------------------------------
    struct NonInvertibleU24Tokenizer;
    impl Tokenizer for NonInvertibleU24Tokenizer {
        fn id(&self) -> &str {
            "opaque-u24-wordhash:test"
        }
        fn encode_fact(&self, text: &str) -> babelea::fact::TokenBlock {
            babelea::fact::TokenBlock {
                tokens: self.encode_text(text),
            }
        }
        fn encode_text(&self, text: &str) -> Vec<TokenId> {
            text.split_whitespace()
                .map(|w| {
                    let h = babelea::fact::fnv1a(w.as_bytes()) as u32 & U24_TOKEN_MASK;
                    if h == 0 || h == self.delimiter() {
                        1
                    } else {
                        h
                    }
                })
                .collect()
        }
        fn decode(&self, tokens: &[TokenId]) -> String {
            format!("<opaque:{}>", tokens.len())
        }
        fn delimiter(&self) -> TokenId {
            U24_TOKEN_MASK
        }
    }

    let opaque_tok = NonInvertibleU24Tokenizer;
    let mut store_op = Store::new();
    let mut index_op = Index::new();
    let f_op_old = mk_fact(
        &opaque_tok,
        "She told Alice to work in Kyoto from 2020 to 2030",
        "op-old",
        Some("Alice"),
        Some(day_2020),
        Some(day_2030),
        day_2020,
    );
    let f_op_new = mk_fact(
        &opaque_tok,
        "She told Alice to work in Osaka since 2025",
        "op-new",
        None,
        Some(day_2025),
        None,
        day_2025,
    );
    let op_old_id = f_op_old.id;
    let op_new_id = f_op_new.id;
    let op_prefix = opaque_tok.encode_text("She told Alice to work in");
    let op_old_tail = f_op_old.block.tokens[op_prefix.len()..].to_vec();
    let op_new_tail = f_op_new.block.tokens[op_prefix.len()..].to_vec();
    index_op.add(&f_op_old);
    store_op.insert(f_op_old);
    index_op.add(&f_op_new);
    store_op.insert(f_op_new);
    store_op.apply_supersession(op_new_id, op_old_id);

    let bpack_op = Bpack::from_bytes(compile_to_bytes(
        &store_op,
        &index_op,
        &opaque_tok,
        &BuildOptions::default(),
    ))
    .expect("open opaque-vocab mixed-hint bpack");
    let oh0 = bpack_op.fact_span_scope(0).unwrap().subj_entity_hash32;
    let oh1 = bpack_op.fact_span_scope(1).unwrap().subj_entity_hash32;
    assert!(oh0 != 0 && oh1 != 0 && oh0 != oh1);

    let ds_op = InfiniteSuffixDrafter::from_store(&store_op, TrustTier::L2Verified);
    let db_op = InfiniteSuffixDrafter::from_bpack(&bpack_op, None, TrustTier::L2Verified);
    assert_eq!(
        ds_op
            .propose(&op_prefix, &ActiveEpochFilter::new(day_2024))
            .nodes(),
        db_op
            .propose(&op_prefix, &ActiveEpochFilter::new(day_2024))
            .nodes()
    );
    let tb_op_2026 = db_op.propose(&op_prefix, &ActiveEpochFilter::new(day_2026));
    assert_eq!(
        ds_op
            .propose(&op_prefix, &ActiveEpochFilter::new(day_2026))
            .nodes(),
        tb_op_2026.nodes()
    );
    assert_eq!(tb_op_2026.verify_greedy_continuation(&op_old_tail), 0);
    assert_eq!(
        tb_op_2026.verify_greedy_continuation(&op_new_tail),
        op_new_tail.len()
    );
}

#[test]
fn bpack_repeated_proper_noun_predicate_parity_never_prematurely_expires() {
    let tok = O200kTokenizer::new();
    let base = days_from_civil(2026, 12, 18);
    let mut store = Store::new();
    let mut index = Index::new();

    // Devin `#4971677114` reproducer:
    // - `Alice filed a report on Alice (from 2020 to 2030).` has predicate `"filed a report on alice"`
    // - `Alice filed a report on Bob (from 2023).` has predicate `"filed a report on"` (distinct!)
    // - `Alice filed a report on Alice (from 2025).` has predicate `"filed a report on alice"` (supersedes 2020..2030 at 2025!)
    let id_alice_old = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "Alice filed a report on Alice (from 2020 to 2030).",
        "rep-p1",
        base,
    )[0];
    let id_bob_2023 = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "Alice filed a report on Bob (from 2023).",
        "rep-p2",
        base,
    )[0];
    let id_alice_new = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "Alice filed a report on Alice (from 2025).",
        "rep-p3",
        base,
    )[0];

    assert_eq!(
        store.get(id_alice_old).unwrap().predicate.as_deref(),
        Some("filed a report on alice")
    );
    assert_eq!(
        store.get(id_bob_2023).unwrap().predicate.as_deref(),
        Some("filed a report on")
    );
    assert_eq!(
        store.get(id_alice_old).unwrap().superseded_by,
        Some(id_alice_new),
        "Store supersedes Alice-on-Alice at 2025, NOT by Alice-on-Bob at 2023"
    );
    assert_eq!(
        store.get(id_alice_old).unwrap().valid_to,
        Some(days_from_civil(2030, 12, 31))
    );

    let bpack = Bpack::from_bytes(compile_to_bytes(
        &store,
        &index,
        &tok,
        &BuildOptions::default(),
    ))
    .expect("open repeated-entity bpack");

    let drafter_store = InfiniteSuffixDrafter::from_store(&store, TrustTier::L2Verified);
    let drafter_bpack = InfiniteSuffixDrafter::from_bpack(&bpack, None, TrustTier::L2Verified);

    let prefix_broad = tok.encode_text("Alice filed a report on");
    let prefix_alice = tok.encode_text("Alice filed a report on Alice");
    let old_full = store.get(id_alice_old).unwrap().block.tokens.clone();
    let new_full = store.get(id_alice_new).unwrap().block.tokens.clone();
    let old_tail = &old_full[prefix_alice.len()..];
    let new_tail = &new_full[prefix_alice.len()..];
    assert!(!old_tail.is_empty() && !new_tail.is_empty());

    // At 2024 (after Bob's 2023 start, BEFORE Alice-on-Alice's 2025 handover):
    // `id_alice_old` MUST remain active in BOTH Store and Bpack!
    let f_2024 = ActiveEpochFilter::new(days_from_civil(2024, 6, 1));
    let ts_alice_2024 = drafter_store.propose(&prefix_alice, &f_2024);
    let tb_alice_2024 = drafter_bpack.propose(&prefix_alice, &f_2024);
    assert_eq!(
        ts_alice_2024.nodes(),
        tb_alice_2024.nodes(),
        "repeated proper noun must NOT prematurely expire in Bpack at 2024"
    );
    assert_eq!(tb_alice_2024.active_match_count(), 1);
    assert!(tb_alice_2024
        .nodes()
        .iter()
        .all(|n| n.source_fact_id == id_alice_old));
    assert_eq!(
        tb_alice_2024.verify_greedy_continuation(old_tail),
        old_tail.len()
    );

    let ts_broad_2024 = drafter_store.propose(&prefix_broad, &f_2024);
    let tb_broad_2024 = drafter_bpack.propose(&prefix_broad, &f_2024);
    assert_eq!(ts_broad_2024.nodes(), tb_broad_2024.nodes());
    assert_eq!(tb_broad_2024.active_match_count(), 2); // id_alice_old + id_bob_2023

    // At 2025: `id_alice_old` expires and `id_alice_new` takes over identically in Store and Bpack!
    let f_2025 = ActiveEpochFilter::new(days_from_civil(2025, 6, 1));
    let ts_alice_2025 = drafter_store.propose(&prefix_alice, &f_2025);
    let tb_alice_2025 = drafter_bpack.propose(&prefix_alice, &f_2025);
    assert_eq!(ts_alice_2025.nodes(), tb_alice_2025.nodes());
    assert_eq!(tb_alice_2025.active_match_count(), 1);
    assert!(tb_alice_2025
        .nodes()
        .iter()
        .all(|n| n.source_fact_id == id_alice_new));
    assert_eq!(
        tb_alice_2025.verify_greedy_continuation(new_tail),
        new_tail.len()
    );
}

#[test]
fn bpack_opaque_vocab_competing_single_token_prefix_different_subject_parity() {
    struct OpaqueWordHashU24Tokenizer;
    impl Tokenizer for OpaqueWordHashU24Tokenizer {
        fn id(&self) -> &str {
            "opaque-u24-wordhash:devin-4971677026"
        }
        fn encode_fact(&self, text: &str) -> babelea::fact::TokenBlock {
            babelea::fact::TokenBlock {
                tokens: self.encode_text(text),
            }
        }
        fn encode_text(&self, text: &str) -> Vec<TokenId> {
            text.split_whitespace()
                .map(|w| {
                    let h = babelea::fact::fnv1a(w.as_bytes()) as u32 & U24_TOKEN_MASK;
                    if h == 0 || h == self.delimiter() {
                        1
                    } else {
                        h
                    }
                })
                .collect()
        }
        fn decode(&self, tokens: &[TokenId]) -> String {
            format!("<opaque:{}>", tokens.len())
        }
        fn delimiter(&self) -> TokenId {
            U24_TOKEN_MASK
        }
    }

    let tok = OpaqueWordHashU24Tokenizer;
    let mk_fact =
        |stmt: &str, pack: &str, subj: &str, vf: Option<Day>, vt: Option<Day>, rec: Day| -> Fact {
            let block = tok.encode_fact(stmt);
            let id = fact_id_for_source(&block, pack, None);
            Fact {
                id,
                surface_tokens: block.tokens.clone(),
                folded_tokens: Vec::new(),
                word_hashes: Vec::new(),
                block,
                entities: Vec::new(),
                kind: FactKind::Assertion,
                valid_from: vf,
                valid_to: vt,
                validity_explicit: true,
                recorded_at: rec,
                supersedes: None,
                superseded_by: None,
                subject: Some(subj.to_string()),
                predicate: Some("audited".to_string()),
                predicate_token_seqs: Vec::new(),
                predicate_ids: Vec::new(),
                source: SourceRef {
                    pack: pack.to_string(),
                    span: (0, stmt.len()),
                    title: None,
                },
                relation: None,
                extra_relations: Vec::new(),
                typed_edges: Vec::new(),
                derived_from: Vec::new(),
                derivation_depth: 0,
            }
        };

    // -------------------------------------------------------------------------
    // 1. Devin `#4971677026` exact scenario:
    //    - `Alice audited Kyoto` (2020..=2030, subject = "Alice")
    //    - `Alice audited: Osaka` (2025.., subject = "Alice", shares 1 token `"Alice"`)
    //    - `Alice Smith audited Tokyo` (2023.., subject = "Alice Smith", ALSO shares 1 token `"Alice"`)
    // -------------------------------------------------------------------------
    let mut store = Store::new();
    let mut index = Index::new();
    let f_kyoto = mk_fact(
        "Alice audited Kyoto",
        "op-1",
        "Alice",
        Some(2020),
        Some(2030),
        2020,
    );
    let f_osaka = mk_fact(
        "Alice audited: Osaka",
        "op-2",
        "Alice",
        Some(2025),
        None,
        2025,
    );
    let f_smith = mk_fact(
        "Alice Smith audited Tokyo",
        "op-3",
        "Alice Smith",
        Some(2023),
        None,
        2023,
    );
    let kyoto_id = f_kyoto.id;
    let osaka_id = f_osaka.id;
    let smith_id = f_smith.id;

    index.add(&f_kyoto);
    store.insert(f_kyoto);
    index.add(&f_osaka);
    store.insert(f_osaka);
    index.add(&f_smith);
    store.insert(f_smith);
    store.apply_supersession(osaka_id, kyoto_id);
    assert_eq!(store.get(kyoto_id).unwrap().valid_to, Some(2030));

    let bpack = Bpack::from_bytes(compile_to_bytes(
        &store,
        &index,
        &tok,
        &BuildOptions::default(),
    ))
    .expect("open competing-subject opaque bpack");

    let cfg_1tok = SuffixDrafterConfig::default().with_suffix_window(1, 64);
    let drafter_store =
        InfiniteSuffixDrafter::from_store(&store, TrustTier::L2Verified).with_config(cfg_1tok);
    let drafter_bpack = InfiniteSuffixDrafter::from_bpack(&bpack, None, TrustTier::L2Verified)
        .with_config(cfg_1tok);

    let q_alice = tok.encode_text("Alice");
    let q_alice_audited = tok.encode_text("Alice audited");
    let kyoto_only_tok = tok.encode_text("Kyoto")[0];
    let osaka_only_tok = tok.encode_text("Osaka")[0];

    // At 2024 (after `Alice Smith` 2023, BEFORE `Alice audited: Osaka` 2025):
    // `Alice audited Kyoto` MUST STILL BE DRAFTED identically in Store and Bpack!
    let f_2024 = ActiveEpochFilter::new(2024);
    let ts_2024 = drafter_store.propose(&q_alice, &f_2024);
    let tb_2024 = drafter_bpack.propose(&q_alice, &f_2024);
    assert_eq!(
        ts_2024.nodes(),
        tb_2024.nodes(),
        "Alice Smith (2023) must NOT prematurely expire Alice audited Kyoto before 2025"
    );
    assert_eq!(tb_2024.active_match_count(), 2); // kyoto_id + smith_id
    let tb_aud_2024 = drafter_bpack.propose(&q_alice_audited, &f_2024);
    assert_eq!(tb_aud_2024.verify_greedy_continuation(&[kyoto_only_tok]), 1);

    // At 2025: `Alice audited Kyoto` expires and `Alice audited: Osaka` + `Alice Smith` remain!
    let f_2025 = ActiveEpochFilter::new(2025);
    let ts_2025 = drafter_store.propose(&q_alice, &f_2025);
    let tb_2025 = drafter_bpack.propose(&q_alice, &f_2025);
    assert_eq!(ts_2025.nodes(), tb_2025.nodes());
    assert_eq!(tb_2025.active_match_count(), 2); // osaka_id + smith_id
    assert!(tb_2025
        .nodes()
        .iter()
        .all(|n| n.source_fact_id == osaka_id || n.source_fact_id == smith_id));
    let ts_aud_2025 = drafter_store.propose(&q_alice_audited, &f_2025);
    let tb_aud_2025 = drafter_bpack.propose(&q_alice_audited, &f_2025);
    assert_eq!(ts_aud_2025.nodes(), tb_aud_2025.nodes());
    assert_eq!(tb_aud_2025.matched_suffix_len(), 1); // only 1-tok `"audited"` from `smith_id`, NOT 2-tok `"Alice audited"`!
    assert_eq!(tb_aud_2025.verify_greedy_continuation(&[kyoto_only_tok]), 0);

    // -------------------------------------------------------------------------
    // 2. Even if `Alice audited: Osaka` is tombstoned, `Alice Smith audited Tokyo`
    //    (differing `subj_hash32`, 1-token overlap) MUST NOT adopt `Alice audited Kyoto`:
    // -------------------------------------------------------------------------
    let mut tomb = babelea::bpack::Tombstone::new(bpack.num_facts());
    for d in 0..bpack.num_facts() {
        if bpack.fact_meta(d).unwrap().fact_id_hash == osaka_id {
            tomb.mark_dead(d);
        }
    }
    let drafter_tomb =
        InfiniteSuffixDrafter::from_bpack(&bpack, Some(&tomb), TrustTier::L2Verified)
            .with_config(cfg_1tok);
    assert_eq!(
        drafter_tomb
            .propose(&q_alice_audited, &f_2024)
            .verify_greedy_continuation(&[kyoto_only_tok]),
        1,
        "1-token cross-subject overlap must never cut off Kyoto even when real successor is tombstoned"
    );

    // -------------------------------------------------------------------------
    // 3. Adversarial 2-token cross-subject decoy (`lcp == 2`, `subject = "Bob"`, `2023`)
    //    vs 1-token same-subject successor (`lcp == 1`, `subject = "Alice"`, `2025`):
    //    `same_subj_hash == true` strictly outranks `same_subj_hash == false`!
    // -------------------------------------------------------------------------
    let mut store_adv = Store::new();
    let mut index_adv = Index::new();
    let fa_old = mk_fact(
        "Alice audited Kyoto",
        "adv-1",
        "Alice",
        Some(2020),
        Some(2030),
        2020,
    );
    let fa_new = mk_fact(
        "Alice audited: Osaka",
        "adv-2",
        "Alice",
        Some(2025),
        None,
        2025,
    );
    let fa_decoy = mk_fact(
        "Alice audited Tokyo",
        "adv-3",
        "Bob",
        Some(2023),
        None,
        2023,
    );
    let fa_old_id = fa_old.id;
    let fa_new_id = fa_new.id;
    index_adv.add(&fa_old);
    store_adv.insert(fa_old);
    index_adv.add(&fa_new);
    store_adv.insert(fa_new);
    index_adv.add(&fa_decoy);
    store_adv.insert(fa_decoy);
    store_adv.apply_supersession(fa_new_id, fa_old_id);

    let bpack_adv = Bpack::from_bytes(compile_to_bytes(
        &store_adv,
        &index_adv,
        &tok,
        &BuildOptions::default(),
    ))
    .expect("open adversarial 2-token decoy bpack");
    let ds_adv =
        InfiniteSuffixDrafter::from_store(&store_adv, TrustTier::L2Verified).with_config(cfg_1tok);
    let db_adv = InfiniteSuffixDrafter::from_bpack(&bpack_adv, None, TrustTier::L2Verified)
        .with_config(cfg_1tok);
    assert_eq!(
        ds_adv.propose(&q_alice, &f_2024).nodes(),
        db_adv.propose(&q_alice, &f_2024).nodes()
    );
    assert_eq!(
        ds_adv.propose(&q_alice, &f_2025).nodes(),
        db_adv.propose(&q_alice, &f_2025).nodes()
    );
    assert_eq!(
        db_adv
            .propose(&tok.encode_text("Alice audited:"), &f_2025)
            .verify_greedy_continuation(&[osaka_only_tok]),
        1
    );
}
