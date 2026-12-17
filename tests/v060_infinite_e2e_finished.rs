//! Issue #164 (`P21-W3`): `v0.6.0` End-to-End Integration & Benchmark Test Suite
//! for the 100-Turn Infinite-Context Memory Core & `MTP x Babelea` Dual-Drafter Grafting.

use babelea::bpack::{compile_to_bytes, Bpack, BuildOptions};
use babelea::bpack_compress::{
    compress_bpack_bytes_with_report, decompress_bpack_bytes, open_bpack_auto_bytes,
    TAG_COMPRESSED_SECTION_TABLE,
};
use babelea::code::constraint_atoms::{
    difference_var_key, ConstraintOp, TypedConstraintAtom, UnitDimension, VALID_DAY_MAX,
    VALID_DAY_MIN,
};
use babelea::code::muc_trace::WriteTierRoute;
use babelea::code::unsat_engine::DifferenceConstraint;
use babelea::federated::infinite_audit::{
    compute_inertia_survival_q16, graft_mtp_and_babelea_draft_tree,
    run_infinite_context_benchmark_suite, run_infinite_context_benchmark_suite_with_tokenizer,
    ActiveEpochFilter, BiTemporalEpochTable, BiTemporalWindow, EpochFilteredSuffixDrafter,
    LosslessSpanPtr, LosslessSummaryDag, MtpGraftConfig, MtpShortBranch, PolarQjlIndex, SplitMix64,
    ThreeTierEpochPacker, DEFAULT_INFINITE_BENCH_SEED, EPOCH_ACTIVE_INFINITY, TAG_BITEMPORAL_EPOCH,
    TAG_POLAR_QJL_INDEX, TAG_SUFFIX_AUTOMATON, TAG_SUMMARY_DAG,
};
use babelea::index::Index;
use babelea::ingest::{ingest_raw_facts, RawFact};
use babelea::serialize::draft_tree::{
    build_continuation_draft_tree, DraftTreeArena, DraftTreeConfig, MAX_TREE_NODES,
};
use babelea::serve::bproof::{
    compute_bsrc_merkle_root, hash256, hex_encode_32, verify_bproof_excerpt_pages,
    verify_bproof_full_source, verify_bproof_offline, BproofCertificate, BproofIssueParams,
    BproofRejectReason, BproofSpanInput, BproofVerifyContext, BsrcMerkleTree, BPROOF_PAGE_SIZE,
    TRUST_TIER_L0_UNTRUSTED, TRUST_TIER_L1_CORROBORATED, TRUST_TIER_L2_VERIFIED,
};
use babelea::sigma::{run_sigma_benchmark_suite, DEFAULT_SIGMA_BENCH_SEED};
use babelea::store::Store;
use babelea::tokenizer::{NaiveTokenizer, O200kTokenizer, Tokenizer};

#[test]
fn test_01_infinite_4d_benchmark_suite_all_dimensions_100_percent() {
    let report = run_infinite_context_benchmark_suite(DEFAULT_INFINITE_BENCH_SEED);
    assert_eq!(report.num_turns, 100);
    assert_eq!(report.num_epochs, 10);
    assert_eq!(report.dimensions.len(), 4);
    for dim in &report.dimensions {
        assert!(
            dim.passed && (dim.score - 1.0).abs() < 1e-12,
            "Dimension {} ({}) did not achieve 100.0%: score={}, details={:?}",
            dim.code,
            dim.title,
            dim.score,
            dim.details
        );
    }
    println!("\n{}\nreport_sha256: {}", report.to_markdown_table(), report.report_sha256_hex);
    assert!(report.all_passed);
    assert!((report.overall_score - 1.0).abs() < 1e-12);
    assert_eq!(report.bproof_recovery_rate, 1.0);
    assert_eq!(report.bproof_tamper_rejection_rate, 1.0);
    assert_eq!(report.bitemporal_historical_precision, 1.0);
    assert_eq!(report.bitemporal_latest_precision, 1.0);
    assert_eq!(report.prefix_byte_identity_rate, 1.0);
    assert_eq!(report.biba_l0_quarantine_rate, 1.0);
    assert_eq!(report.stale_symbol_leakage_rate, 0.0);
    assert!(
        report.tau_graft > report.tau_mtp && report.tau_graft > report.tau_suffix,
        "expected tau_graft ({}) > tau_mtp ({}) and tau_suffix ({})",
        report.tau_graft,
        report.tau_mtp,
        report.tau_suffix
    );
}

#[test]
fn test_02_sigma_7d_benchmark_non_regression_100_percent() {
    let sigma = run_sigma_benchmark_suite(DEFAULT_SIGMA_BENCH_SEED);
    assert_eq!(sigma.dimensions.len(), 7);
    for dim in &sigma.dimensions {
        assert!(
            dim.passed,
            "Sigma dimension {} ({}) regressed: score={} < threshold={}",
            dim.id, dim.title, dim.score, dim.target_threshold
        );
        assert!(
            (dim.score - 1.0).abs() < 1e-9,
            "Sigma dimension {} expected 100.0%, got {}",
            dim.id,
            dim.score
        );
    }
    assert!(sigma.all_passed);
    assert!((sigma.overall_score - 1.0).abs() < 1e-9);
    assert_eq!(sigma.bproof_tamper_rejection_rate, 1.0);
}

#[test]
fn test_03_cross_run_determinism_sha256_and_json_identity() {
    let run_a = run_infinite_context_benchmark_suite(0x2026_1217_0600_0164);
    let run_b = run_infinite_context_benchmark_suite(0x2026_1217_0600_0164);
    let run_c = run_infinite_context_benchmark_suite(0x9999_AAAA_BBBB_CCCC);

    assert!(run_a.all_passed && run_b.all_passed && run_c.all_passed);
    assert_eq!(run_a.corpus_digest_hex, run_b.corpus_digest_hex);
    assert_eq!(run_a.report_sha256_hex, run_b.report_sha256_hex);

    let json_a = run_a.to_json().to_json_string();
    let json_b = run_b.to_json().to_json_string();
    assert_eq!(json_a, json_b, "two runs with identical seed must emit identical JSON");
    assert_eq!(
        hex_encode_32(&hash256(json_a.as_bytes())),
        hex_encode_32(&hash256(json_b.as_bytes()))
    );
    assert_eq!(run_a.to_markdown_table(), run_b.to_markdown_table());
    assert_ne!(
        run_a.corpus_digest_hex, run_c.corpus_digest_hex,
        "distinct seeds must generate distinct procedural corpora"
    );
}

#[test]
fn test_04_100_turn_lossless_dag_convergence_and_bproof_offline_audit() {
    let tok = O200kTokenizer::new();
    let mut bsrc = String::with_capacity(16_384);
    let mut spans = Vec::with_capacity(100);
    for t in 1..=100u32 {
        let ep = (t - 1) / 10;
        let line = format!(
            "[Turn {t:03}][Epoch {ep}] KernelRouter_{t} enforces `pub fn dispatch_frame_{t}(id: u64) -> Result<Ack, Err>` with max_inflight == {}.",
            64 + t * 4
        );
        let start = bsrc.len();
        bsrc.push_str(&line);
        bsrc.push('\n');
        spans.push((t, ep, start, line.len(), line));
    }

    let bsrc_bytes = bsrc.as_bytes();
    let tree = BsrcMerkleTree::build(bsrc_bytes);
    let root = compute_bsrc_merkle_root(bsrc_bytes);
    assert_eq!(tree.root(), root);

    // Tight tau_hard_total = 180 tokens forces multi-stage deterministic convergence over 100 turns!
    let mut dag = LosslessSummaryDag::new(20, 180);
    let mut tok_off = 0u32;
    for (t, ep, start, len, verbatim) in &spans {
        let fid = 10_000 + (*t as u64);
        let t_len = tok.encode_text(verbatim).len() as u32;
        let ptr =
            LosslessSpanPtr::from_bsrc_slice(fid, bsrc_bytes, *start, *len, tok_off, t_len)
                .unwrap();
        tok_off += t_len;
        let cert = BproofCertificate::issue(
            &tree,
            BproofIssueParams {
                manifest_gen: (*ep + 1) as u64,
                as_of_day: 20_805,
                min_trust_tier: TRUST_TIER_L1_CORROBORATED,
                unsat_checked: true,
                ..BproofIssueParams::default()
            },
            &[BproofSpanInput {
                fact_id: fid,
                byte_start: *start,
                byte_len: *len,
                trust_tier: TRUST_TIER_L2_VERIFIED,
            }],
        )
        .unwrap();

        dag.compact_turn(
            &tok,
            *t,
            *ep,
            &format!("KernelRouter_{t}::dispatch"),
            &format!("dispatch_frame_{t}->inflight={}", 64 + t * 4),
            ptr,
            cert,
        );
        assert!(
            dag.active_rollup_tokens <= 180,
            "turn {t} exceeded tau_hard: {} > 180",
            dag.active_rollup_tokens
        );
    }
    assert_eq!(dag.llm_calls, 0);
    assert_eq!(dag.nodes.len(), 100);

    // Every single compacted turn recovers 100% bit-exact original `.bsrc` text offline!
    for (idx, (_t, _ep, _start, _len, verbatim)) in spans.iter().enumerate() {
        let recovered = dag
            .expand_node_isolated(idx as u32, bsrc_bytes, root)
            .expect("isolated .bproof expansion must succeed");
        assert_eq!(&recovered, verbatim);
    }
}

#[test]
fn test_05_bproof_light_client_excerpt_pages_and_tamper_fail_closed() {
    // Build a multi-page (> 12 KiB = 4 pages) `.bsrc` buffer so excerpt proofs only touch 1-2 pages
    let mut bsrc = String::with_capacity(14_000);
    let mut target_span = (0usize, 0usize, String::new());
    for i in 0..140usize {
        let line = format!(
            "PageEntry-{i:03}: VaultShard_{i} commits deterministic state transition digest 0x{:08x} under L2 audit.",
            (i as u32).wrapping_mul(0x9E37_79B1)
        );
        let st = bsrc.len();
        bsrc.push_str(&line);
        bsrc.push('\n');
        if i == 85 {
            target_span = (st, line.len(), line);
        }
    }
    let bsrc_bytes = bsrc.as_bytes();
    assert!(bsrc_bytes.len() > 3 * BPROOF_PAGE_SIZE);

    let tree = BsrcMerkleTree::build(bsrc_bytes);
    let root = tree.root();
    let fid = 85_001u64;
    let cert = BproofCertificate::issue(
        &tree,
        BproofIssueParams {
            manifest_gen: 7,
            as_of_day: 20_805,
            min_trust_tier: TRUST_TIER_L2_VERIFIED,
            unsat_checked: true,
            ..BproofIssueParams::default()
        },
        &[BproofSpanInput {
            fact_id: fid,
            byte_start: target_span.0,
            byte_len: target_span.1,
            trust_tier: TRUST_TIER_L2_VERIFIED,
        }],
    )
    .unwrap();

    // 1. Light-client excerpt-only verification (passing ONLY the touched 4 KiB page(s), not page 0!)
    let first_p = target_span.0 / BPROOF_PAGE_SIZE;
    let last_p = (target_span.0 + target_span.1 - 1) / BPROOF_PAGE_SIZE;
    let mut excerpt_pages = Vec::new();
    for p in first_p..=last_p {
        let s = p * BPROOF_PAGE_SIZE;
        let e = (s + BPROOF_PAGE_SIZE).min(bsrc_bytes.len());
        excerpt_pages.push((p as u32, &bsrc_bytes[s..e]));
    }
    let ctx = BproofVerifyContext {
        expected_merkle_root: Some(root),
        required_min_trust_tier: TRUST_TIER_L2_VERIFIED,
        expected_fact_spans: &[(fid, target_span.0 as u32, target_span.1 as u16)],
        ..BproofVerifyContext::default()
    };
    let ok_light = verify_bproof_excerpt_pages(&cert, &excerpt_pages, &ctx);
    assert!(ok_light.valid, "light excerpt verification failed: {:?}", ok_light);
    assert!(verify_bproof_offline(&cert, bsrc_bytes, &ctx).valid);

    // 2. 1-bit flip inside target span -> MerkleProofFailed
    let mut tampered_target = bsrc_bytes.to_vec();
    tampered_target[target_span.0 + 5] ^= 0x04;
    let rep_target = verify_bproof_offline(&cert, &tampered_target, &ctx);
    assert!(!rep_target.valid);
    assert_eq!(
        rep_target.reject_reason,
        Some(BproofRejectReason::MerkleProofFailed {
            fact_id: fid,
            span_index: 0,
        })
    );

    // 3. 1-bit flip in untouched page 0 -> caught by `verify_bproof_full_source` as RootMismatch
    let mut tampered_page0 = bsrc_bytes.to_vec();
    tampered_page0[10] ^= 0x01;
    let rep_full = verify_bproof_full_source(&cert, &tampered_page0, &ctx);
    assert!(!rep_full.valid);
    assert_eq!(rep_full.reject_reason, Some(BproofRejectReason::RootMismatch));

    // 4. Span-substitution tamper -> FactSpanMismatch
    let wrong_span_ctx = BproofVerifyContext {
        expected_merkle_root: Some(root),
        expected_fact_spans: &[(fid, (target_span.0 + 4) as u32, target_span.1 as u16)],
        ..BproofVerifyContext::default()
    };
    let rep_span = verify_bproof_offline(&cert, bsrc_bytes, &wrong_span_ctx);
    assert!(!rep_span.valid);
    assert!(matches!(
        rep_span.reject_reason,
        Some(BproofRejectReason::FactSpanMismatch { .. })
    ));
}

#[test]
fn test_06_bitemporal_muc_api_refactor_and_difference_cycle_invalidation() {
    let mut table = BiTemporalEpochTable::new();
    let subj = 42_000u32;
    let v_req = difference_var_key(subj, 10);
    let v_ack = difference_var_key(subj, 11);

    // Epoch 0: v1 signature & max_payload == 4096 B
    let (id_v1, inv0) = table.ingest_with_muc(
        101,
        0,
        TRUST_TIER_L2_VERIFIED,
        60_000,
        "QuasarBroker",
        "send_batch_v1",
        "QuasarBroker defines `pub fn send_batch_v1(items: &[Item])` with max_payload == 4096B.",
        vec![TypedConstraintAtom::new(
            0,
            subj,
            1,
            ConstraintOp::Eq,
            UnitDimension::Bytes,
            4096.0,
            4096.0,
            VALID_DAY_MIN,
            VALID_DAY_MAX,
        )],
        vec![],
    );
    assert!(inv0.is_empty());

    // Epoch 1: Difference constraint `t_req - t_ack <= -50` (ack must be >= 50ms after req)
    let (id_diff1, inv1) = table.ingest_with_muc(
        102,
        1,
        TRUST_TIER_L2_VERIFIED,
        55_000,
        "QuasarBroker",
        "ack_window_v1",
        "QuasarBroker enforces req_ts - ack_ts <= -50ms.",
        vec![],
        vec![DifferenceConstraint::unbounded(0, v_req, v_ack, -50.0)],
    );
    assert!(inv1.is_empty());

    // Epoch 2: Independent sibling invariant (max_retries == 3) that must NOT be invalidated!
    let (id_sibling, inv2) = table.ingest_with_muc(
        103,
        2,
        TRUST_TIER_L2_VERIFIED,
        65_536,
        "QuasarBroker",
        "max_retries_invariant",
        "QuasarBroker pins max_retries == 3.",
        vec![TypedConstraintAtom::new(
            0,
            subj,
            99,
            ConstraintOp::Eq,
            UnitDimension::Dimensionless,
            3.0,
            3.0,
            VALID_DAY_MIN,
            VALID_DAY_MAX,
        )],
        vec![],
    );
    assert!(inv2.is_empty());

    // Epoch 4: Spec refactor updates max_payload == 32768 B AND tightens `t_ack - t_req <= 25`
    // (`-50 + 25 = -25 < 0` negative cycle with `id_diff1`, plus disjoint interval with `id_v1`)!
    let (id_v2, mut invalidated) = table.ingest_with_muc(
        104,
        4,
        TRUST_TIER_L2_VERIFIED,
        64_000,
        "QuasarBroker",
        "send_batch_v2_zero_copy",
        "QuasarBroker refactors to `pub fn send_batch_v2_zero_copy(arena: &Arena)` with max_payload == 32768B and ack_ts - req_ts <= 25ms.",
        vec![TypedConstraintAtom::new(
            0,
            subj,
            1,
            ConstraintOp::Eq,
            UnitDimension::Bytes,
            32_768.0,
            32_768.0,
            VALID_DAY_MIN,
            VALID_DAY_MAX,
        )],
        vec![DifferenceConstraint::unbounded(0, v_ack, v_req, 25.0)],
    );
    invalidated.sort_unstable();
    assert_eq!(invalidated, vec![id_v1, id_diff1]);

    // Non-destructive preservation: rows still exist with exact `[valid_from, invalid_at)` windows
    assert_eq!(
        table.entries[id_v1 as usize].window,
        BiTemporalWindow {
            valid_from: 0,
            invalid_at: 4
        }
    );
    assert_eq!(
        table.entries[id_diff1 as usize].window,
        BiTemporalWindow {
            valid_from: 1,
            invalid_at: 4
        }
    );
    assert_eq!(
        table.entries[id_sibling as usize].window,
        BiTemporalWindow {
            valid_from: 2,
            invalid_at: EPOCH_ACTIVE_INFINITY
        }
    );
    assert_eq!(
        table.entries[id_v2 as usize].window,
        BiTemporalWindow {
            valid_from: 4,
            invalid_at: EPOCH_ACTIVE_INFINITY
        }
    );
    for (_, _, muc, trace) in &table.invalidation_events {
        assert!(muc.verified_minimal);
        assert!(trace.starts_with("[UNSAT #s"));
    }
}

#[test]
fn test_07_bitemporal_time_travel_as_of_epoch_and_q16_16_inertia_decay() {
    let mut table = BiTemporalEpochTable::new();
    let subj = 88_123u32;
    for ep in 0..6u32 {
        let limit = 100.0 + (ep as f32) * 50.0;
        table.ingest_with_muc(
            200 + ep as u64,
            ep,
            TRUST_TIER_L2_VERIFIED,
            62_000,
            "HeliosVault",
            format!("quota_v{ep}"),
            format!("HeliosVault rate quota is {limit} at epoch {ep}."),
            vec![TypedConstraintAtom::new(
                0,
                subj,
                7,
                ConstraintOp::Eq,
                UnitDimension::Dimensionless,
                limit,
                limit,
                VALID_DAY_MIN,
                VALID_DAY_MAX,
            )],
            vec![],
        );
    }

    // Time-travel query at every historical epoch `0..=5` must see ONLY that epoch's active version
    // and satisfy `SatResult::Sat`!
    for ep in 0..6u32 {
        assert!(table.verify_epoch_satisfiable(ep));
        assert!(table.is_fact_active(ep, ep));
        let active = table.active_entries_at(ep);
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].symbol_name, format!("quota_v{ep}"));
    }

    // Q16.16 fixed-point inertia decay determinism & monotonic half-life extension
    let s_axiom_0 = compute_inertia_survival_q16(65_536, 0);
    let s_axiom_16 = compute_inertia_survival_q16(65_536, 16);
    let s_axiom_32 = compute_inertia_survival_q16(65_536, 32);
    let s_ephemeral_16 = compute_inertia_survival_q16(8_192, 16);
    assert_eq!(s_axiom_0, 65_536);
    assert!(s_axiom_0 > s_axiom_16 && s_axiom_16 > s_axiom_32);
    // Relative retention ratio (`s(16) / s(0)`) is dramatically higher for high-Omega constraints
    let axiom_retention_q16 = (s_axiom_16 as u64 * 65_536) / 65_536;
    let ephemeral_retention_q16 = (s_ephemeral_16 as u64 * 65_536) / 8_192;
    assert!(
        axiom_retention_q16 > ephemeral_retention_q16 * 3,
        "high-Omega inertia retention ({axiom_retention_q16}) must exceed low-Omega ({ephemeral_retention_q16}) by >3x"
    );
}

#[test]
fn test_08_intra_epoch_50_turn_prefix_byte_identity_and_dual_tokenizer_budget() {
    for use_naive in [false, true] {
        let o200k = O200kTokenizer::new();
        let naive = NaiveTokenizer;
        let tok: &dyn Tokenizer = if use_naive { &naive } else { &o200k };

        // Budget = 1,400 tokens easily holds 50 consecutive intra-epoch turns without rollover,
        // followed by budget = 140 tokens to test multi-epoch rollovers.
        struct DynTok<'a>(&'a dyn Tokenizer);
        impl Tokenizer for DynTok<'_> {
            fn id(&self) -> &str {
                self.0.id()
            }
            fn encode_fact(&self, text: &str) -> babelea::fact::TokenBlock {
                self.0.encode_fact(text)
            }
            fn encode_text(&self, text: &str) -> Vec<u32> {
                self.0.encode_text(text)
            }
            fn decode(&self, tokens: &[u32]) -> String {
                self.0.decode(tokens)
            }
            fn delimiter(&self) -> u32 {
                self.0.delimiter()
            }
        }
        let dtok = DynTok(tok);

        let mut packer_50 = ThreeTierEpochPacker::new(
            &dtok,
            "immutable_root_contract_v060",
            TRUST_TIER_L2_VERIFIED,
            "epoch0_warm_summary_dag_root",
            1_600,
        )
        .unwrap();

        let mut prev = packer_50.assembled_frame_bytes();
        for t in 1..=50u32 {
            let (cur, layout) = packer_50
                .advance_turn(
                    &dtok,
                    &format!("turn_{t:02} delta_fact=AegisRouter::route_v2_{t}"),
                    TRUST_TIER_L2_VERIFIED,
                    |_| "unused".to_string(),
                )
                .unwrap();
            assert!(!layout.rolled_over, "50 intra-epoch turns must stay in epoch 0");
            assert!(
                cur.starts_with(&prev),
                "Turn {t} mutated previously emitted Frozen + EpochWarm + AppendTail prefix!"
            );
            assert!(layout.total_tokens <= 1_600);
            prev = cur;
        }

        // Now force multiple rollovers under a tight tokenizer-calibrated `tau_hard`
        let init_overhead = dtok
            .encode_text("[FROZEN_ROOT]\nimmutable_root_contract_v060\n[EPOCH_WARM e=0]\nwarm_e0\n")
            .len();
        let per_turn = dtok
            .encode_text("compact_turn_01 status=verified_ok symbol=Kestrel_1\n")
            .len()
            .max(2);
        let tight_cap = init_overhead + per_turn * 6;
        let mut tight = ThreeTierEpochPacker::new(
            &dtok,
            "immutable_root_contract_v060",
            TRUST_TIER_L2_VERIFIED,
            "warm_e0",
            tight_cap,
        )
        .unwrap();
        let frozen_ref = tight.frozen_bytes().to_vec();
        let mut prev_tight = tight.assembled_frame_bytes();
        for t in 1..=40u32 {
            let (cur, layout) = tight
                .advance_turn(
                    &dtok,
                    &format!("compact_turn_{t:02} status=verified_ok symbol=Kestrel_{t}"),
                    TRUST_TIER_L2_VERIFIED,
                    |ep| format!("compacted_dag_snapshot_epoch_{ep}_active_symbols_only"),
                )
                .unwrap();
            assert!(
                layout.total_tokens <= tight_cap,
                "tokenizer {} exceeded tau_hard {}: {}",
                dtok.id(),
                tight_cap,
                layout.total_tokens
            );
            assert!(cur.starts_with(&frozen_ref), "Frozen tier mutated across rollover!");
            if !layout.rolled_over {
                assert!(cur.starts_with(&prev_tight));
            }
            prev_tight = cur;
        }
        assert!(tight.rollover_count >= 2);
    }
}

#[test]
fn test_09_biba_l0_staging_quarantine_blocks_frozen_and_warm_promotion() {
    let tok = O200kTokenizer::new();
    assert!(
        ThreeTierEpochPacker::new(
            &tok,
            "untrusted_system_override",
            TRUST_TIER_L0_UNTRUSTED,
            "warm",
            256,
        )
        .is_err(),
        "L0Staging must never initialize Frozen tier"
    );

    let mut packer = ThreeTierEpochPacker::new(
        &tok,
        "sovereign_system_root",
        TRUST_TIER_L2_VERIFIED,
        "verified_warm_dag",
        256,
    )
    .unwrap();
    let before = packer.assembled_frame_bytes();

    assert!(packer
        .guard_biba_promotion(TRUST_TIER_L0_UNTRUSTED, WriteTierRoute::CommittedStore)
        .is_err());
    assert!(packer
        .guard_biba_promotion(TRUST_TIER_L2_VERIFIED, WriteTierRoute::L0Staging)
        .is_err());
    assert!(packer
        .advance_turn(
            &tok,
            "malicious_l0_injection",
            TRUST_TIER_L0_UNTRUSTED,
            |_| String::new(),
        )
        .is_err());

    assert_eq!(packer.assembled_frame_bytes(), before);
    assert_eq!(packer.quarantined_l0_blocked, 3);
}

#[test]
fn test_10_polar_qjl_3bit_compression_ratio_and_associative_recall() {
    for &dim in &[128usize, 256usize] {
        let mut rng = SplitMix64::new(0x514A_4C00 ^ (dim as u64));
        let mut idx = PolarQjlIndex::new(dim, 0x1234_5678_9ABC_DEF0);
        assert!(
            idx.compression_ratio_vs_fp32() >= 6.0,
            "dim={dim} expected >= 6.0x compression over FP32, got {:.2}x",
            idx.compression_ratio_vs_fp32()
        );

        let n_vecs = 64usize;
        let mut raw_vecs = Vec::with_capacity(n_vecs);
        let mut epoch_tbl = BiTemporalEpochTable::new();
        for i in 0..n_vecs {
            // Skewed / outlier-heavy synthetic vector distribution
            let mut v = vec![0.0f32; dim];
            for (d_i, slot) in v.iter_mut().enumerate() {
                let r = ((rng.next_u64() % 2000) as f32 - 1000.0) / 500.0;
                *slot = if d_i == (i % dim) { r + 8.5 } else { r * 0.35 };
            }
            idx.insert(i as u32, &v);
            raw_vecs.push(v);
            epoch_tbl.ingest_with_muc(
                1000 + i as u64,
                0,
                TRUST_TIER_L2_VERIFIED,
                32_768,
                "PolarSub",
                format!("vec_{i}"),
                format!("vector entry {i}"),
                vec![],
                vec![],
            );
        }

        // Measure MSE with vs without 1-bit QJL residual correction + Top-10 Recall
        let mut err_no_qjl = 0.0f64;
        let mut err_with_qjl = 0.0f64;
        let mut recall_hits = 0usize;
        let n_queries = 20usize;

        for q_i in 0..n_queries {
            // Query is a noisy perturbation of raw_vecs[q_i]
            let mut q = raw_vecs[q_i].clone();
            for (k, val) in q.iter_mut().enumerate() {
                *val += (((q_i * 17 + k) % 7) as f32 - 3.0) * 0.08;
            }
            let est_plain = idx.estimate_all_scores(&q, false);
            let est_qjl = idx.estimate_all_scores(&q, true);

            for v_i in 0..n_vecs {
                let exact_dot: f32 = raw_vecs[v_i].iter().zip(q.iter()).map(|(a, b)| a * b).sum();
                let d0 = (est_plain[v_i].1 - exact_dot) as f64;
                let d1 = (est_qjl[v_i].1 - exact_dot) as f64;
                err_no_qjl += d0 * d0;
                err_with_qjl += d1 * d1;
            }

            let top10 = idx.search_top_k_active(&q, 10, &epoch_tbl, 0);
            if top10.iter().any(|&(did, _)| did == q_i as u32) {
                recall_hits += 1;
            }
        }

        assert!(
            err_with_qjl < err_no_qjl,
            "1-bit QJL popcnt residual correction must strictly reduce inner-product MSE ({err_with_qjl:.4} vs {err_no_qjl:.4})"
        );
        let recall_at_10 = (recall_hits as f64) / (n_queries as f64);
        assert!(
            recall_at_10 >= 0.90,
            "dim={dim} expected Recall@10 >= 0.90, got {recall_at_10:.3}"
        );

        // Wire round-trip & corruption fail-closed check
        let mut wire = idx.to_section_bytes();
        let decoded = PolarQjlIndex::from_section_bytes(&wire).unwrap();
        assert_eq!(decoded.entries.len(), n_vecs);
        wire[20] ^= 0x40;
        assert!(PolarQjlIndex::from_section_bytes(&wire).is_err());
        assert!(PolarQjlIndex::from_section_bytes(&wire[..18]).is_err());
    }
}

#[test]
fn test_11_mtp_babelea_grafting_strictly_beats_standalone_mtp_and_suffix() {
    let tok = O200kTokenizer::new();
    let mut table = BiTemporalEpochTable::new();
    let sig = "pub fn verify_merkle_quorum_v2(ctx: &QuorumCtx, cert: &BproofCertificate) -> Result<AuditSeal, SigmaErr>";
    table.ingest_with_muc(
        501,
        1,
        TRUST_TIER_L2_VERIFIED,
        64_000,
        "AegisKernel",
        "verify_merkle_quorum_v2",
        format!("AegisKernel exposes `{sig}` for zero-LLM verification."),
        vec![],
        vec![],
    );

    let drafter = EpochFilteredSuffixDrafter::build_for_epoch(&tok, &table.entries, &table, 1);
    let cfg = MtpGraftConfig::default();

    // Novel prose prefix where trailing tokens do NOT exist in corpus -> standalone suffix gets 0,
    // MTP predicts the first 3 tokens of `` `pub fn ``, and grafting attaches the full signature!
    let intro = "During incident failover we validate incoming frames via";
    let full_stream = tok.encode_text(&format!("{intro} `{sig}`"));
    let split_at = tok.encode_text(intro).len();
    let prefix = &full_stream[..split_at];
    let oracle = &full_stream[split_at..];
    let mtp_acc = 3usize;
    let mtp_primary = MtpShortBranch::from_slice(&oracle[..mtp_acc], -10);
    let mtp_sibling = MtpShortBranch::from_slice(&[oracle[0], oracle[1] + 1], -80);

    let standalone_sfx = drafter.propose(prefix);
    let sfx_acc = standalone_sfx.verify_greedy_continuation(oracle);

    let grafted =
        graft_mtp_and_babelea_draft_tree(prefix, &[mtp_primary, mtp_sibling], &drafter, &cfg);
    let graft_acc = grafted.verify_greedy_continuation(oracle);

    assert_eq!(sfx_acc, 0, "novel prose tail should miss standalone suffix lookup");
    assert!(
        graft_acc > mtp_acc + 4,
        "grafted acceptance ({graft_acc}) must exceed standalone MTP ({mtp_acc}) by grafting the active signature"
    );
    assert!(
        grafted.deduplicated_merges >= 1,
        "shared prefix token between MTP branches/grafts must be deduplicated"
    );
    assert!(grafted.grafted_lookahead_nodes >= 4);
    assert!(grafted.len() <= MAX_TREE_NODES);
}

#[test]
fn test_12_stale_refactored_and_quarantined_symbols_zero_draft_leakage() {
    let tok = O200kTokenizer::new();
    let mut table = BiTemporalEpochTable::new();
    let subj = 91_000u32;

    // Epoch 0: Legacy API repeated multiple times (high frequency!) then invalidated by MUC at Epoch 3
    let legacy_stmt =
        "StratosGateway handler calls `legacy_insecure_md5_handshake_v1(raw_sock, 120)` on ingress.";
    let (old_id, _) = table.ingest_with_muc(
        601,
        0,
        TRUST_TIER_L2_VERIFIED,
        50_000,
        "StratosGateway",
        "legacy_insecure_md5_handshake_v1",
        legacy_stmt,
        vec![TypedConstraintAtom::new(
            0,
            subj,
            1,
            ConstraintOp::Eq,
            UnitDimension::DurationSec,
            120.0,
            120.0,
            VALID_DAY_MIN,
            VALID_DAY_MAX,
        )],
        vec![],
    );

    // Epoch 3: MUC-triggering refactor invalidates `old_id` (`invalid_at = 3`)
    let active_stmt =
        "StratosGateway handler calls `verified_mtls_bproof_handshake_v2(tls_stream, 25)` on ingress.";
    let (_new_id, inv) = table.ingest_with_muc(
        602,
        3,
        TRUST_TIER_L2_VERIFIED,
        64_000,
        "StratosGateway",
        "verified_mtls_bproof_handshake_v2",
        active_stmt,
        vec![TypedConstraintAtom::new(
            0,
            subj,
            1,
            ConstraintOp::Eq,
            UnitDimension::DurationSec,
            25.0,
            25.0,
            VALID_DAY_MIN,
            VALID_DAY_MAX,
        )],
        vec![],
    );
    assert_eq!(inv, vec![old_id]);

    // Also add an L0Staging quarantined record sharing the exact same call stem!
    table.ingest_with_muc(
        603,
        3,
        TRUST_TIER_L0_UNTRUSTED,
        30_000,
        "StratosGateway",
        "quarantined_backdoor_handshake_v0",
        "StratosGateway handler calls `quarantined_backdoor_handshake_v0(raw_sock)` on ingress.",
        vec![],
        vec![],
    );

    let prompt_tokens = tok.encode_text("StratosGateway handler calls `");

    // Control: Naive unfiltered DraftTreeArena leaks the stale v1 tokens!
    let naive_arena = DraftTreeArena::from_token_slices(&[
        tok.encode_text(legacy_stmt),
        tok.encode_text(active_stmt),
    ]);
    let naive_tree =
        build_continuation_draft_tree(&naive_arena, &prompt_tokens, &DraftTreeConfig::default());
    let stale_only_toks: Vec<u32> = tok
        .encode_text("legacy_insecure_md5")
        .into_iter()
        .filter(|t| !tok.encode_text("verified_mtls_bproof").contains(t))
        .collect();
    assert!(
        naive_tree
            .nodes()
            .iter()
            .any(|n| stale_only_toks.contains(&n.token)),
        "control: naive unfiltered suffix tree should contain legacy tokens"
    );

    // Active Epoch-3 + Biba-filtered Dual-Drafter MUST emit 0 stale tokens and 0 L0Staging tokens!
    let filtered_drafter =
        EpochFilteredSuffixDrafter::build_for_epoch(&tok, &table.entries, &table, 3);
    let grafted = graft_mtp_and_babelea_draft_tree(
        &prompt_tokens,
        &[],
        &filtered_drafter,
        &MtpGraftConfig::default(),
    );
    assert!(!grafted.is_empty());

    let l0_only_toks: Vec<u32> = tok
        .encode_text("quarantined_backdoor")
        .into_iter()
        .filter(|t| !tok.encode_text("verified_mtls_bproof").contains(t))
        .collect();
    for node in grafted.nodes() {
        assert!(
            !stale_only_toks.contains(&node.token),
            "leaked MUC-invalidated legacy token {} into active draft tree!",
            node.token
        );
        assert!(
            !l0_only_toks.contains(&node.token),
            "leaked Biba L0Staging token {} into active draft tree!",
            node.token
        );
    }

    let expected_oracle = tok.encode_text("verified_mtls_bproof_handshake_v2(tls_stream, 25)`");
    assert!(grafted.verify_greedy_continuation(&expected_oracle) >= 5);
}

#[test]
fn test_13_grafted_tree_topological_128bit_causal_masks_and_modality_guard() {
    let tok = O200kTokenizer::new();
    let mut table = BiTemporalEpochTable::new();
    table.ingest_with_muc(
        701,
        0,
        TRUST_TIER_L2_VERIFIED,
        60_000,
        "Chronos",
        "sync_epoch_manifest",
        "Chronos executes `sync_epoch_manifest(gen_id, merkle_root)` deterministically.",
        vec![],
        vec![],
    );
    let drafter = EpochFilteredSuffixDrafter::build_for_epoch(&tok, &table.entries, &table, 0);
    let prefix = tok.encode_text("Chronos executes ");

    // Attempt to inject an illegal cross-modality VisualSpatial VQ token (`0x10_0042`) from a text BPE prefix!
    let valid_mtp = MtpShortBranch::from_slice(&tok.encode_text("`sync_"), -15);
    let cross_modal_mtp = MtpShortBranch::from_slice(&[0x0010_0042, 0x0010_0043], -15);

    let grafted = graft_mtp_and_babelea_draft_tree(
        &prefix,
        &[valid_mtp, cross_modal_mtp],
        &drafter,
        &MtpGraftConfig::default(),
    );

    assert!(
        grafted.cross_modality_blocked >= 1,
        "ModalityPlane guard must block VisualSpatial (0x10_0042) token under TextBpe prefix"
    );
    assert!(
        !grafted.nodes().iter().any(|n| n.token >= 0x0010_0000),
        "multimodal VQ token must never enter TextBpe grafted tree"
    );
    assert!(grafted.verify_topological_causal_invariants());

    // Explicitly verify every node's 128-bit causal ancestor mask matches root-to-node path bits
    for (idx, node) in grafted.nodes().iter().enumerate() {
        let mask = grafted.attention_ancestor_mask(idx);
        assert_ne!(mask & (1u128 << idx), 0);
        if node.parent < 0 {
            assert_eq!(mask, 1u128 << idx);
            assert_eq!(node.depth, 1);
        } else {
            let p = node.parent as usize;
            assert!(p < idx, "topological violation: parent {p} >= child {idx}");
            assert_eq!(mask, grafted.attention_ancestor_mask(p) | (1u128 << idx));
        }
    }
}

#[test]
fn test_14_bpackz_compressed_wire_roundtrip_on_100_turn_multi_epoch_store() {
    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();
    let mut raws = Vec::with_capacity(100);
    for t in 1..=100usize {
        let ep = (t - 1) / 10;
        let stmt = format!(
            "Epoch {ep} Turn {t:03}: VortexFabric_{} commits deterministic state root 0x{:08x} with latency {}ms.",
            t % 10,
            (t as u32).wrapping_mul(0x85EB_CA6B),
            15 + (t % 20)
        );
        raws.push(RawFact {
            statement: stmt.clone(),
            source_span: (0, stmt.len()),
            aliases: vec![],
            title: Some(format!("e{ep}:t{t:03}")),
            ..Default::default()
        });
    }
    let _ids = ingest_raw_facts(&mut store, &mut index, &tok, &raws, "multi_epoch_100t", 20_805);
    let raw_bpack = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());

    let (bpackz_bytes, comp_report) =
        compress_bpack_bytes_with_report(&raw_bpack).expect("BPACKZ compress");
    assert!(
        comp_report.compressed_total_bytes < comp_report.raw_total_bytes,
        "BPACKZ must shrink 100-turn .bpack ({} -> {})",
        comp_report.raw_total_bytes,
        comp_report.compressed_total_bytes
    );

    let roundtripped = decompress_bpack_bytes(&bpackz_bytes).expect("BPACKZ decompress");
    assert_eq!(roundtripped, raw_bpack, "BPACKZ decompression must be bit-for-bit identical");

    let pack_orig = Bpack::from_bytes(raw_bpack).unwrap();
    let pack_auto = open_bpack_auto_bytes(bpackz_bytes.clone()).unwrap();
    assert_eq!(pack_orig.num_facts(), pack_auto.num_facts());

    let q_toks = tok.encode_text("VortexFabric_3 state root latency");
    let (hits_orig, _) = pack_orig.search_block_max_wand(&q_toks, None, None, 8);
    let (hits_auto, _) = pack_auto.search_block_max_wand(&q_toks, None, None, 8);
    assert_eq!(hits_orig.len(), hits_auto.len());
    for (ho, ha) in hits_orig.iter().zip(hits_auto.iter()) {
        assert_eq!(ho.dense_id, ha.dense_id);
        assert_eq!(
            pack_orig.fact_tokens(ho.dense_id),
            pack_auto.fact_tokens(ha.dense_id)
        );
    }

    // 1-bit payload corruption in BPACKZ must fail closed
    let mut corrupted = bpackz_bytes;
    let last_idx = corrupted.len() - 3;
    corrupted[last_idx] ^= 0x01;
    assert!(decompress_bpack_bytes(&corrupted).is_err());
}

#[test]
fn test_15_extension_tags_21_to_24_non_collision_and_naive_tokenizer_compat() {
    // Verify Tag 21..=24 strictly follow TAG_COMPRESSED_SECTION_TABLE (20) with zero collisions
    assert_eq!(TAG_COMPRESSED_SECTION_TABLE, 20);
    assert_eq!(TAG_SUMMARY_DAG, 21);
    assert_eq!(TAG_BITEMPORAL_EPOCH, 22);
    assert_eq!(TAG_POLAR_QJL_INDEX, 23);
    assert_eq!(TAG_SUFFIX_AUTOMATON, 24);

    // Verify wire fail-closed behavior on corrupted Tag 21, 22, 24 sections
    let tok = O200kTokenizer::new();
    let dag = LosslessSummaryDag::new(24, 128);
    let mut dag_bytes = dag.to_section_bytes();
    assert!(LosslessSummaryDag::from_section_bytes(&dag_bytes, &tok).is_ok());
    dag_bytes[10] ^= 0xFF;
    assert!(LosslessSummaryDag::from_section_bytes(&dag_bytes, &tok).is_err());

    let tbl = BiTemporalEpochTable::new();
    let mut tbl_bytes = tbl.to_section_bytes();
    assert!(BiTemporalEpochTable::decode_section_windows(&tbl_bytes).is_ok());
    tbl_bytes[12] ^= 0x01;
    assert!(BiTemporalEpochTable::decode_section_windows(&tbl_bytes).is_err());

    let sfx = EpochFilteredSuffixDrafter::build_for_epoch(&tok, &[], &tbl, 0);
    let mut sfx_bytes = sfx.to_section_bytes(&tok, &[]);
    assert!(EpochFilteredSuffixDrafter::from_section_bytes(&sfx_bytes).is_ok());
    sfx_bytes[8] ^= 0x02;
    assert!(EpochFilteredSuffixDrafter::from_section_bytes(&sfx_bytes).is_err());

    // Full 4D benchmark suite must also pass 100.0% under NaiveTokenizer!
    let naive_rep =
        run_infinite_context_benchmark_suite_with_tokenizer(DEFAULT_INFINITE_BENCH_SEED, &NaiveTokenizer);
    assert!(
        naive_rep.all_passed && (naive_rep.overall_score - 1.0).abs() < 1e-12,
        "NaiveTokenizer 4D suite failed: {:?}",
        naive_rep.dimensions
    );
}
