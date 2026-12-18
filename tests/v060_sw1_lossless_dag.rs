//! Phase 20 — Swarm Worker 02 Integration & Adversarial Test Suite (`Issue #155`):
//! Zero-LLM Lossless Hierarchical Summary DAG (`TAG_SUMMARY_DAG = 21`),
//! 3-level deterministic `tau_soft` / `tau_hard` convergence, `.bsrc` SHA-256
//! 8-byte reversible span commitments, and isolated sub-task expansion.

use babelea::atomize::lossless_dag::{
    decode_summary_dag_section, encode_summary_dag_section, expand_dag_node_from_bsrc,
    expand_dag_node_isolated, extract_zero_llm_skeleton, reset_sha256_byte_counter,
    sha256_bytes_hashed, sha256_prefix8, DagConfig, DagError, DagSpanCommitment, EscalationLevel,
    LosslessSpanPtr, LosslessSummaryDag, MAX_CHILDREN_PER_NODE, MAX_DAG_NODES,
    MAX_IDENTIFIER_BYTES, MAX_NODE_SUMMARY_BYTES, MAX_WIRE_CHILDREN_PER_NODE, MAX_WIRE_NODES,
    MAX_WIRE_SUMMARY_BYTES, SUMMARY_DAG_MAGIC, SUMMARY_DAG_VERSION, TAG_SUMMARY_DAG,
};
use babelea::atomize::span_scope::SpanScopeRecord;
use babelea::atomize::SentenceAtomizer;
use babelea::bpack::BsrcStore;
use babelea::ingest::Atomizer;
use babelea::serve::bproof::hash256;
use babelea::soa_compress::crc32_ieee;
use babelea::tokenizer::{NaiveTokenizer, O200kTokenizer, Tokenizer};

fn resign_wire_crc32(payload: &mut [u8]) {
    assert!(payload.len() >= 44);
    let body_end = payload.len() - 4;
    let crc = crc32_ieee(&payload[..body_end]);
    payload[body_end..].copy_from_slice(&crc.to_le_bytes());
}

#[test]
fn test_01_tag_constant_and_sha256_commitment_vectors() {
    assert_eq!(TAG_SUMMARY_DAG, 21);
    assert_eq!(SUMMARY_DAG_MAGIC, *b"SDAG");
    assert_eq!(SUMMARY_DAG_VERSION, 1);

    assert_eq!(
        sha256_prefix8(b""),
        [0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14]
    );
    assert_eq!(
        sha256_prefix8(b"abc"),
        [0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea]
    );

    let bsrc = b"header\nverbatim payload slice\ntrailer";
    let ptr: LosslessSpanPtr =
        DagSpanCommitment::from_bsrc_slice(0, bsrc, 7, 22, 10, 4).expect("valid span");
    assert_eq!(ptr.byte_end(), Some(29));
    assert_eq!(ptr.token_end(), Some(14));
    assert_eq!(ptr.verify(0, bsrc).unwrap(), b"verbatim payload slice");

    assert!(matches!(
        DagSpanCommitment::from_bsrc_slice(1, bsrc, 7, 100, 0, 1),
        Err(DagError::SpanOutOfBounds { node_id: 1, .. })
    ));
    assert!(matches!(
        DagSpanCommitment::from_bsrc_slice(2, bsrc, u64::MAX, 4, 0, 1),
        Err(DagError::SpanOutOfBounds { node_id: 2, .. })
    ));
    assert!(matches!(
        DagSpanCommitment::from_bsrc_slice(3, bsrc, 0, 4, u32::MAX, 2),
        Err(DagError::OverflowGuard(_))
    ));
}

#[test]
fn test_02_100k_plus_tokens_multisession_deterministic_convergence_under_tau_hard() {
    let tok = O200kTokenizer::new();
    let tau_soft = 320usize;
    let tau_hard = 480usize;
    let cfg = DagConfig::new(tau_soft, tau_hard)
        .unwrap()
        .with_rollup_fanout(4)
        .unwrap();
    let mut dag = LosslessSummaryDag::with_config(cfg).unwrap();

    let mut bsrc_buf: Vec<u8> = Vec::with_capacity(512 * 1024);
    let mut leaf_ids = Vec::new();
    let mut expected_turns = Vec::new();

    let mut turn_idx = 0usize;
    while (dag.total_ingested_tokens() as usize) < 105_000 {
        let session_id = turn_idx / 40;
        let turn = if turn_idx % 40 == 0 {
            format!(
                "## Session {session_id} Architecture Review\npub fn reconcile_shard_{session_id}(epoch: u64) -> Result<u32, ShardErr>\nUnless emergency_freeze_{session_id} is active, replication_factor must never drop below min_replicas = {} prior to 2027-09-15. Background chatter about sprint scheduling and coffee break notes for team alpha.",
                3 + (session_id % 5)
            )
        } else if turn_idx % 3 == 0 {
            format!(
                "第{}条 運用制約: サービス node_pool_{} は max_latency_ms = {} を厳守し、メンテナンス時間帯を除き直書きを禁止する。今日の天気は快晴で散歩日和でした。",
                (turn_idx % 19) + 1,
                turn_idx % 64,
                25 + (turn_idx % 150)
            )
        } else {
            format!(
                "Turn {turn_idx}: worker_group_{} updated batch_window_ms = {} and cache_quota_mb = {}; override retry_limit = {} when upstream_status != 200. Routine status ping from monitoring daemon.",
                turn_idx % 32,
                100 + (turn_idx % 400),
                512 + (turn_idx % 1024),
                (turn_idx % 7) + 1
            )
        };

        let leaf_id = dag.append_turn(&mut bsrc_buf, &turn, &tok).unwrap();
        leaf_ids.push(leaf_id);
        expected_turns.push(turn);

        if turn_idx % 128 == 0 {
            assert!(
                dag.active_view_tokens(&tok) <= tau_hard,
                "turn {turn_idx} exceeded tau_hard: {} > {tau_hard}",
                dag.active_view_tokens(&tok)
            );
        }
        turn_idx += 1;
    }

    let total_chars = std::str::from_utf8(&bsrc_buf).unwrap().chars().count();
    assert!(
        total_chars >= 150_000 && bsrc_buf.len() >= 200_000,
        "expected > 100k+ chars, got {total_chars} chars ({} bytes)",
        bsrc_buf.len()
    );
    assert!(
        dag.total_ingested_tokens() >= 105_000,
        "expected >= 105k tokens, got {}",
        dag.total_ingested_tokens()
    );

    let final_active_tokens = dag.active_view_tokens(&tok);
    assert!(
        final_active_tokens <= tau_hard,
        "final active tokens {final_active_tokens} exceeded tau_hard {tau_hard}"
    );
    assert!(
        dag.max_depth() >= 4,
        "expected deep multi-resolution hierarchy (>= 4 levels), got {}",
        dag.max_depth()
    );
    assert!(dag.stats().compactions_triggered > 100);

    for &sample_idx in &[0usize, expected_turns.len() / 3, expected_turns.len() - 1] {
        let lid = leaf_ids[sample_idx];
        let exp = expand_dag_node_isolated(&dag, lid, &bsrc_buf, 8192).unwrap();
        assert_eq!(exp.slices.len(), 1);
        assert_eq!(exp.slices[0].as_str().unwrap(), expected_turns[sample_idx]);
    }

    let top_root = dag.active_root_ids()[0];
    let root_exp = expand_dag_node_isolated(&dag, top_root, &bsrc_buf, bsrc_buf.len()).unwrap();
    assert!(!root_exp.slices.is_empty());
    for (idx, sl) in root_exp.slices.iter().enumerate() {
        assert_eq!(sl.as_str().unwrap(), expected_turns[idx]);
    }
}

#[test]
fn test_03_three_level_escalation_full_skeleton_to_compact_signature_to_deterministic_slice() {
    let tok = NaiveTokenizer;

    // 1. Level 1 (`FullSkeleton`) convergence regime
    {
        let mut dag_l1 = LosslessSummaryDag::new(60, 90).unwrap();
        let mut bsrc = Vec::new();
        for i in 0..5 {
            let turn = format!(
                "## Module {i}\nService engine_{i} sets worker_threads = {}. Casual chat mentions afternoon tea and sunny weather outside the office building today.",
                4 + i
            );
            dag_l1.append_turn(&mut bsrc, &turn, &tok).unwrap();
        }
        assert!(dag_l1.stats().level1_nodes_created >= 1);
        assert_eq!(dag_l1.stats().level2_escalations, 0);
        assert_eq!(dag_l1.stats().level3_escalations, 0);
        assert!(dag_l1.active_view_tokens(&tok) <= 90);
        assert!(dag_l1
            .nodes()
            .iter()
            .any(|n| n.escalation == Some(EscalationLevel::FullSkeleton)));
    }

    // 2. Level 2 (`CompactSignature`) escalation regime
    {
        let mut dag_l2 = LosslessSummaryDag::new(18, 36).unwrap();
        let mut bsrc = Vec::new();
        for i in 0..8 {
            let turn = format!(
                "## Policy Gate {i}\nUnless maintenance_window is active on cluster_alpha, gateway_router must never forward unauthenticated traffic above threshold_rps = {} prior to midnight rollover.",
                100 + i
            );
            dag_l2.append_turn(&mut bsrc, &turn, &tok).unwrap();
        }
        assert!(dag_l2.stats().level1_nodes_created >= 1);
        assert!(
            dag_l2.stats().level2_escalations >= 1,
            "expected Level-2 CompactSignature escalation, stats: {:?}",
            dag_l2.stats()
        );
        assert_eq!(
            dag_l2.stats().level3_escalations,
            0,
            "Level-2 signature should have converged without Level-3 slicing"
        );
        assert!(dag_l2.active_view_tokens(&tok) <= 36);
        let top_id = dag_l2.active_root_ids()[0];
        assert_eq!(
            dag_l2.node(top_id).unwrap().escalation,
            Some(EscalationLevel::CompactSignature)
        );
    }

    // 3. Level 3 (`DeterministicSlice`) escalation regime
    {
        let mut dag_l3 = LosslessSummaryDag::new(10, 14).unwrap();
        let mut bsrc = Vec::new();
        for i in 0..10 {
            let nums: Vec<String> = (0..8)
                .map(|k| format!("p_{i}_{k}={}", 1000 + i * 100 + k))
                .collect();
            let turn = format!(
                "Constraint batch {i}: must override {} unless bypass_flag.",
                nums.join(" ")
            );
            dag_l3.append_turn(&mut bsrc, &turn, &tok).unwrap();
            assert!(dag_l3.active_view_tokens(&tok) <= 14);
        }
        assert!(dag_l3.stats().level1_nodes_created >= 1);
        assert!(dag_l3.stats().level2_escalations >= 1);
        assert!(
            dag_l3.stats().level3_escalations >= 1,
            "expected Level-3 DeterministicSlice escalation, stats: {:?}",
            dag_l3.stats()
        );
        let top_id = dag_l3.active_root_ids()[0];
        assert_eq!(
            dag_l3.node(top_id).unwrap().escalation,
            Some(EscalationLevel::DeterministicSlice)
        );
        assert!(dag_l3.active_view_tokens(&tok) <= 14);

        let exp = expand_dag_node_isolated(&dag_l3, top_id, &bsrc, bsrc.len()).unwrap();
        assert_eq!(exp.slices.len(), 10);
        assert_eq!(exp.envelope_bytes, bsrc.as_slice());
    }
}

#[test]
fn test_04_main_context_isolation_no_flooding_and_opaque_handles() {
    let tok = O200kTokenizer::new();
    let mut dag = LosslessSummaryDag::new(96, 140).unwrap();
    let mut bsrc = Vec::new();

    for i in 0..20 {
        let clean_turn = format!(
            "## Spec Section {i}\nMust enforce `hmac_window_sec` = {}. Unrelated conversational monologue discussing weekend hiking trails and bakery pastries.",
            30 + i
        );
        dag.append_turn(&mut bsrc, &clean_turn, &tok).unwrap();
    }

    let rendered = dag.render_active_context();
    assert!(!rendered.is_empty());
    assert!(tok.encode_text(&rendered).len() <= 140);

    for line in rendered.lines() {
        assert!(
            line.starts_with("[DAG#"),
            "every active context line must start with an opaque [DAG#N] handle: {line}"
        );
        assert!(
            !line.contains("bakery pastries"),
            "filler narrative must not flood active summary view: {line}"
        );
    }
}

#[test]
fn test_05_bit_exact_bsrc_drilldown_across_all_dag_depths_and_bsrc_store() {
    let tok = O200kTokenizer::new();
    let doc = "\
## Storage Engine v0.6.0
pub fn flush_wal_segment(seg_id: u64) -> io::Result<()>
Unless `read_only_replica` is set, `wal_sync_interval_ms` must never exceed 50 ms prior to 2027-03-01.
## 第2章 キャッシュ制御
キャッシュ層 `L2BlockCache` は `max_arena_mb` = 2048 を上限とし、緊急縮退モードを除きエビクションを停止してはならない。
Release v0.6.0 overrides legacy `v0.5.9` checksum framing with 8-byte SHA-256 commitments 🦀.
All background compaction threads must yield within 2.5 ms when p99 latency > 12.0 ms.
";

    let raw_facts = SentenceAtomizer.atomize(doc);
    let spans: Vec<(usize, usize)> = raw_facts.iter().map(|f| f.source_span).collect();
    assert!(spans.len() >= 5);

    let tmp_dir = std::env::temp_dir();
    let bsrc_path = tmp_dir.join(format!("babelea_sw02_test05_{}.bsrc", std::process::id()));
    BsrcStore::write(&bsrc_path, doc).unwrap();
    let bsrc_store = BsrcStore::open(&bsrc_path).unwrap();

    let cfg = DagConfig::new(48, 72)
        .unwrap()
        .with_rollup_fanout(2)
        .unwrap();
    let mut dag = LosslessSummaryDag::with_config(cfg).unwrap();
    let leaf_ids = dag.ingest_bsrc_store(&bsrc_store, &spans, &tok).unwrap();
    assert_eq!(leaf_ids.len(), spans.len());
    assert!(dag.max_depth() >= 2);
    assert!(dag.active_view_tokens(&tok) <= 72);

    for node in dag.nodes() {
        let exp = expand_dag_node_from_bsrc(&dag, node.node_id, &bsrc_store, doc.len()).unwrap();
        assert!(!exp.slices.is_empty());
        for sl in &exp.slices {
            let span_idx = leaf_ids
                .iter()
                .position(|&id| id == sl.leaf_node_id)
                .expect("leaf_node_id must exist in leaf_ids");
            let (orig_s, orig_e) = spans[span_idx];
            assert_eq!(sl.bsrc_offset, orig_s as u64);
            assert_eq!(sl.byte_len, (orig_e - orig_s) as u32);
            assert_eq!(sl.as_str().unwrap(), &doc[orig_s..orig_e]);
        }
        let env_start = exp.envelope_bsrc_offset as usize;
        let env_end = env_start + exp.envelope_byte_len as usize;
        assert_eq!(exp.envelope_str().unwrap(), &doc[env_start..env_end]);
    }

    let _ = std::fs::remove_file(&bsrc_path);
}

#[test]
fn test_06_single_bit_bsrc_tamper_fails_closed_at_leaf_intermediate_and_root() {
    let tok = NaiveTokenizer;
    let cfg = DagConfig::new(16, 28)
        .unwrap()
        .with_rollup_fanout(2)
        .unwrap();
    let mut dag = LosslessSummaryDag::with_config(cfg).unwrap();
    let mut bsrc = Vec::new();

    for i in 0..8 {
        let turn = format!(
            "Turn {i}: cryptographic commitment guard_{i} = {} (厳守・改ざん検知).",
            1000 + i
        );
        dag.append_turn(&mut bsrc, &turn, &tok).unwrap();
    }
    assert!(dag.max_depth() >= 2);
    let root_id = dag.active_root_ids()[0];

    assert!(expand_dag_node_isolated(&dag, root_id, &bsrc, bsrc.len()).is_ok());

    let probe_offsets = [
        0usize,
        5,
        bsrc.iter().position(|&b| b == b'\n').unwrap(),
        bsrc.len() / 2,
        bsrc.len() - 1,
    ];
    for &byte_idx in &probe_offsets {
        for bit in 0..8u8 {
            let mut corrupted = bsrc.clone();
            corrupted[byte_idx] ^= 1u8 << bit;
            let res = expand_dag_node_isolated(&dag, root_id, &corrupted, corrupted.len());
            assert!(
                matches!(res, Err(DagError::CommitmentMismatch { .. })),
                "failed to detect 1-bit flip at byte {byte_idx} bit {bit}: {res:?}"
            );
        }
    }
}

#[test]
fn test_07_max_expand_bytes_cap_and_out_of_bounds_fail_closed() {
    let tok = NaiveTokenizer;
    let cfg = DagConfig::new(14, 24)
        .unwrap()
        .with_rollup_fanout(2)
        .unwrap();
    let mut dag = LosslessSummaryDag::with_config(cfg).unwrap();
    let mut bsrc = Vec::new();
    let mut exact_leaf_sum = 0usize;

    for i in 0..4 {
        let turn = format!("Turn {i}: enforce memory_cap_kb = {}.", 256 * (i + 1));
        exact_leaf_sum += turn.len();
        dag.append_turn(&mut bsrc, &turn, &tok).unwrap();
    }

    let root_id = dag.active_root_ids()[0];
    let baseline = expand_dag_node_isolated(&dag, root_id, &bsrc, usize::MAX).unwrap();
    let covered_bytes = baseline.total_slice_bytes;
    assert!(covered_bytes > 0 && covered_bytes <= exact_leaf_sum);

    let ok_exact = expand_dag_node_isolated(&dag, root_id, &bsrc, covered_bytes).unwrap();
    assert_eq!(ok_exact.total_slice_bytes, covered_bytes);

    let err_cap = expand_dag_node_isolated(&dag, root_id, &bsrc, covered_bytes - 1).unwrap_err();
    assert_eq!(
        err_cap,
        DagError::MaxExpandBytesExceeded {
            node_id: root_id,
            requested_bytes: covered_bytes,
            max_expand_bytes: covered_bytes - 1,
        }
    );

    assert!(matches!(
        expand_dag_node_isolated(&dag, root_id, &bsrc, 0),
        Err(DagError::MaxExpandBytesExceeded { .. })
    ));

    let truncated_bsrc = &bsrc[..bsrc.len() / 2];
    assert!(matches!(
        expand_dag_node_isolated(&dag, root_id, truncated_bsrc, usize::MAX),
        Err(DagError::SpanOutOfBounds { .. })
    ));

    assert_eq!(
        expand_dag_node_isolated(&dag, 999_999, &bsrc, usize::MAX),
        Err(DagError::UnknownNodeId(999_999))
    );
}

#[test]
fn test_08_wire_codec_roundtrip_and_crc32_corruption_rejection() {
    let tok = O200kTokenizer::new();
    let mut dag = LosslessSummaryDag::new(64, 96).unwrap();
    let mut bsrc = Vec::new();

    for i in 0..18 {
        let turn = format!(
            "## Wire Epoch {i}\nUnless fallback_active, `shard_epoch_{i}` must keep quorum_votes >= {} prior to 2027-12-31.",
            3 + (i % 4)
        );
        dag.append_turn(&mut bsrc, &turn, &tok).unwrap();
    }

    let wire = encode_summary_dag_section(&dag).unwrap();
    assert_eq!(&wire[0..4], &SUMMARY_DAG_MAGIC);
    assert_eq!(wire[4], SUMMARY_DAG_VERSION);
    assert_eq!(
        u32::from_le_bytes(wire[8..12].try_into().unwrap()),
        TAG_SUMMARY_DAG
    );

    let decoded = decode_summary_dag_section(&wire).unwrap();
    assert_eq!(decoded, dag);
    assert_eq!(decoded.render_active_context(), dag.render_active_context());

    let root_id = decoded.active_root_ids()[0];
    let exp_orig = expand_dag_node_isolated(&dag, root_id, &bsrc, bsrc.len()).unwrap();
    let exp_dec = expand_dag_node_isolated(&decoded, root_id, &bsrc, bsrc.len()).unwrap();
    assert_eq!(exp_dec, exp_orig);

    let mut bad_magic = wire.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        decode_summary_dag_section(&bad_magic),
        Err(DagError::InvalidMagic)
    );

    let mut bad_ver = wire.clone();
    bad_ver[4] = 99;
    assert_eq!(
        decode_summary_dag_section(&bad_ver),
        Err(DagError::UnsupportedVersion(99))
    );

    for pos in [
        5usize,
        14,
        28,
        wire.len() / 2,
        wire.len() - 5,
        wire.len() - 1,
    ] {
        let mut flipped = wire.clone();
        flipped[pos] ^= 0x01;
        assert!(
            matches!(
                decode_summary_dag_section(&flipped),
                Err(DagError::Crc32Mismatch { .. })
            ),
            "expected Crc32Mismatch at byte {pos}"
        );
    }
}

#[test]
fn test_09_adversarial_cyclic_and_non_topological_wire_payload_rejection() {
    let tok = NaiveTokenizer;
    let mut dag = LosslessSummaryDag::new(3, 12).unwrap();
    let mut bsrc = Vec::new();
    dag.append_turn(&mut bsrc, "alpha beta gamma delta epsilon", &tok)
        .unwrap();
    assert!(dag.nodes().len() >= 2);

    let clean_wire = encode_summary_dag_section(&dag).unwrap();
    assert!(decode_summary_dag_section(&clean_wire).is_ok());

    let node0_summary_len = dag.node(0).unwrap().summary_text.len();
    let node0_wire_len = 64 + node0_summary_len;
    let node1_start = 44 + node0_wire_len;
    assert_eq!(
        u32::from_le_bytes(clean_wire[node1_start..node1_start + 4].try_into().unwrap()),
        1
    );
    let node1_child_count_off = node1_start + 56;
    assert_eq!(
        u32::from_le_bytes(
            clean_wire[node1_child_count_off..node1_child_count_off + 4]
                .try_into()
                .unwrap()
        ),
        1
    );
    let node1_child0_off = node1_child_count_off + 4;

    let mut self_loop = clean_wire.clone();
    self_loop[node1_child0_off..node1_child0_off + 4].copy_from_slice(&1u32.to_le_bytes());
    resign_wire_crc32(&mut self_loop);
    assert_eq!(
        decode_summary_dag_section(&self_loop),
        Err(DagError::TopologicalViolation {
            parent_id: 1,
            child_id: 1,
        })
    );

    let mut forward_edge = clean_wire.clone();
    forward_edge[node1_child0_off..node1_child0_off + 4].copy_from_slice(&5u32.to_le_bytes());
    resign_wire_crc32(&mut forward_edge);
    assert_eq!(
        decode_summary_dag_section(&forward_edge),
        Err(DagError::TopologicalViolation {
            parent_id: 1,
            child_id: 5,
        })
    );

    let mut dup_child = Vec::new();
    dup_child.extend_from_slice(&clean_wire[..node1_child_count_off]);
    dup_child.extend_from_slice(&2u32.to_le_bytes());
    dup_child.extend_from_slice(&0u32.to_le_bytes());
    dup_child.extend_from_slice(&0u32.to_le_bytes());
    dup_child.extend_from_slice(&clean_wire[node1_child0_off + 4..]);
    resign_wire_crc32(&mut dup_child);
    assert_eq!(
        decode_summary_dag_section(&dup_child),
        Err(DagError::DuplicateChildEdge {
            parent_id: 1,
            child_id: 0,
        })
    );
}

#[test]
fn test_10_adversarial_overflow_bomb_and_truncated_wire_rejection() {
    assert!(matches!(
        decode_summary_dag_section(&[0u8; 12]),
        Err(DagError::TruncatedWire { .. })
    ));

    let empty_dag = LosslessSummaryDag::new(16, 32).unwrap();
    let empty_wire = encode_summary_dag_section(&empty_dag).unwrap();
    assert_eq!(decode_summary_dag_section(&empty_wire).unwrap(), empty_dag);

    let mut huge_nodes = empty_wire.clone();
    huge_nodes[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
    resign_wire_crc32(&mut huge_nodes);
    assert!(matches!(
        decode_summary_dag_section(&huge_nodes),
        Err(DagError::OverflowGuard(_))
    ));

    let mut fake_50k = empty_wire.clone();
    fake_50k[20..24].copy_from_slice(&50_000u32.to_le_bytes());
    fake_50k[24..28].copy_from_slice(&1u32.to_le_bytes());
    resign_wire_crc32(&mut fake_50k);
    assert!(matches!(
        decode_summary_dag_section(&fake_50k),
        Err(DagError::TruncatedWire { .. })
    ));

    let tok = NaiveTokenizer;
    let mut single = LosslessSummaryDag::new(32, 64).unwrap();
    let mut bsrc = Vec::new();
    single.append_turn(&mut bsrc, "hello world", &tok).unwrap();
    let mut comm_overflow = encode_summary_dag_section(&single).unwrap();
    comm_overflow[56..64].copy_from_slice(&u64::MAX.to_le_bytes());
    comm_overflow[64..68].copy_from_slice(&16u32.to_le_bytes());
    resign_wire_crc32(&mut comm_overflow);
    assert!(matches!(
        decode_summary_dag_section(&comm_overflow),
        Err(DagError::OverflowGuard(_))
    ));

    let mut wrong_tag = empty_wire.clone();
    wrong_tag[8..12].copy_from_slice(&15u32.to_le_bytes());
    resign_wire_crc32(&mut wrong_tag);
    assert!(matches!(
        decode_summary_dag_section(&wrong_tag),
        Err(DagError::InvalidHeader(_))
    ));

    let mut with_trailing = Vec::from(&empty_wire[..empty_wire.len() - 4]);
    with_trailing.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0x00, 0x00, 0x00, 0x00]);
    resign_wire_crc32(&mut with_trailing);
    assert_eq!(
        decode_summary_dag_section(&with_trailing),
        Err(DagError::TrailingBytes(3))
    );
}

#[test]
fn test_11_cross_run_and_streaming_vs_batch_byte_determinism() {
    let tok = O200kTokenizer::new();
    let mut raw_doc = String::new();
    let mut spans = Vec::new();

    for i in 0..80 {
        if i % 10 == 0 {
            raw_doc.push_str(&format!("## Deterministic Milestone {}\n", i / 10));
        }
        let s = raw_doc.len();
        raw_doc.push_str(&format!(
            "Turn {i}: `consensus_node_{}` sets `heartbeat_ms` = {} and must not drop below quorum = {} 厳守.",
            i % 9,
            150 + i * 5,
            3 + (i % 3)
        ));
        let e = raw_doc.len();
        raw_doc.push('\n');
        spans.push((s, e));
    }
    let bsrc_bytes = raw_doc.as_bytes();

    let mut dag_run1 = LosslessSummaryDag::new(110, 160).unwrap();
    for &sp in &spans {
        dag_run1.ingest_span(bsrc_bytes, sp, &tok).unwrap();
    }
    let wire1 = encode_summary_dag_section(&dag_run1).unwrap();

    let mut dag_run2 = LosslessSummaryDag::new(110, 160).unwrap();
    for &sp in &spans {
        dag_run2.ingest_span(bsrc_bytes, sp, &tok).unwrap();
    }
    let wire2 = encode_summary_dag_section(&dag_run2).unwrap();

    let mut dag_batch = LosslessSummaryDag::new(110, 160).unwrap();
    dag_batch
        .ingest_spans_batch(bsrc_bytes, &spans, &tok)
        .unwrap();
    let wire_batch = encode_summary_dag_section(&dag_batch).unwrap();

    assert_eq!(wire1, wire2);
    assert_eq!(wire1, wire_batch);
    assert_eq!(hash256(&wire1), hash256(&wire_batch));
}

#[test]
fn test_12_multilingual_cjk_utf8_boundary_safety_under_extreme_level3_slicing() {
    let tok_bpe = O200kTokenizer::new();
    let tok_naive = NaiveTokenizer;

    let tricky_utf8 = "## 第99章 マルチバイト境界検証 🧪\n「超長大識別子_αβγ_検証エンジン」は 2027-12-31 以前のプロトコル v0.5.0 を使用してはならない 🦀🔥。訂正: max_shards=128, min_quorum=7, timeout_ms=450, retry_cap=3, burst_limit=9999.";
    let scope = SpanScopeRecord::default();

    for budget in 1..=24 {
        let sliced_bpe = extract_zero_llm_skeleton(
            tricky_utf8,
            Some("第99章 マルチバイト境界検証 🧪"),
            Some(&scope),
            EscalationLevel::DeterministicSlice,
            budget,
            &tok_bpe,
        );
        assert!(
            tok_bpe.encode_text(&sliced_bpe).len() <= budget,
            "BPE slice exceeded budget {budget}: {}",
            tok_bpe.encode_text(&sliced_bpe).len()
        );

        let sliced_naive = extract_zero_llm_skeleton(
            tricky_utf8,
            None,
            Some(&scope),
            EscalationLevel::DeterministicSlice,
            budget,
            &tok_naive,
        );
        assert!(tok_naive.encode_text(&sliced_naive).len() <= budget);
    }

    let mut dag = LosslessSummaryDag::new(8, 12).unwrap();
    let mut bsrc = Vec::new();
    for _ in 0..6 {
        dag.append_turn(&mut bsrc, tricky_utf8, &tok_bpe).unwrap();
        assert!(dag.active_view_tokens(&tok_bpe) <= 12);
    }
    let root_id = dag.active_root_ids()[0];
    let exp = expand_dag_node_isolated(&dag, root_id, &bsrc, bsrc.len()).unwrap();
    assert_eq!(exp.slices.len(), 6);
    for sl in &exp.slices {
        assert_eq!(sl.as_str().unwrap(), tricky_utf8);
    }
}

#[test]
fn test_13_2000_plus_tight_budget_turns_logarithmic_depth_and_linear_sha256_bytes() {
    let tok = NaiveTokenizer;
    let total_turns = 2_200usize;

    let mut dag = LosslessSummaryDag::new(10, 14).unwrap();
    let mut bsrc = Vec::with_capacity(total_turns * 80);
    let mut expected_turns = Vec::with_capacity(total_turns);

    reset_sha256_byte_counter();
    let mut hashed_at_1000 = 0u64;

    for i in 0..total_turns {
        // Exact Devin Review worst-case pattern: every single turn exceeds both tau_soft (10)
        // and tau_hard (14), forcing Level-1 + Level-2 + Level-3 convergence on every turn.
        let turn = format!(
            "limit {} 100 101 102 103 104 105 106 107 108 109 110 111 112 113",
            1000 + i
        );
        dag.append_turn(&mut bsrc, &turn, &tok).unwrap();
        expected_turns.push(turn);

        if i + 1 == 1_000 {
            hashed_at_1000 = sha256_bytes_hashed();
        }
    }
    let ingest_hashed_total = sha256_bytes_hashed();

    assert!(
        dag.active_view_tokens(&tok) <= 14,
        "active view tokens {} exceeded tau_hard 14",
        dag.active_view_tokens(&tok)
    );
    assert!(
        dag.max_depth() <= 32,
        "expected O(log N) balanced depth <= 32 for {total_turns} turns, got {}",
        dag.max_depth()
    );
    assert!(
        dag.max_depth() >= 4,
        "expected genuine hierarchical depth >= 4, got {}",
        dag.max_depth()
    );

    // Linear O(N) hashed-byte invariant during ingestion:
    // Old quadratic O(N^2) implementation hashed ~450+ MiB for 2,200 turns;
    // balanced Merkle roll-up hashes each raw .bsrc byte once plus small fixed-size Merkle nodes.
    let bsrc_len_u64 = bsrc.len() as u64;
    assert!(
        ingest_hashed_total <= bsrc_len_u64 * 8,
        "expected O(N) linear ingest hashed bytes (<= {}), got {ingest_hashed_total}",
        bsrc_len_u64 * 8
    );
    let scaling_ratio = (ingest_hashed_total as f64) / (hashed_at_1000.max(1) as f64);
    assert!(
        scaling_ratio < 2.8,
        "expected linear ~2.2x hashed-byte growth from 1000->2200 turns (quadratic would be 4.84x), got {scaling_ratio:.2}x"
    );

    // Single-pass linear O(N) verification during full root isolated expansion:
    let root_id = dag.active_root_ids()[0];
    reset_sha256_byte_counter();
    let exp = expand_dag_node_isolated(&dag, root_id, &bsrc, bsrc.len()).unwrap();
    let expand_hashed_total = sha256_bytes_hashed();

    assert_eq!(exp.slices.len(), total_turns);
    assert_eq!(exp.envelope_bytes, bsrc.as_slice());
    for (idx, sl) in exp.slices.iter().enumerate() {
        assert_eq!(sl.as_str().unwrap(), expected_turns[idx]);
    }
    assert!(
        expand_hashed_total <= bsrc_len_u64 * 3,
        "expected single-pass leaf + Merkle expansion hashed bytes (<= {}), got {expand_hashed_total}",
        bsrc_len_u64 * 3
    );

    // Verify wire round-trip + resumed streaming appends preserve O(log N) depth:
    let wire = encode_summary_dag_section(&dag).unwrap();
    let mut resumed = decode_summary_dag_section(&wire).unwrap();
    assert_eq!(resumed, dag);
    for extra in 0..128usize {
        let turn = format!(
            "limit {} 100 101 102 103 104 105 106 107 108 109 110 111 112 113",
            50_000 + extra
        );
        resumed.append_turn(&mut bsrc, &turn, &tok).unwrap();
    }
    assert!(resumed.max_depth() <= 32);
    assert!(resumed.active_view_tokens(&tok) <= 14);

    // Also verify minimum fanout = 2 across 2,048 tight-budget turns stays <= 32 depth:
    let cfg_f2 = DagConfig::new(10, 14)
        .unwrap()
        .with_rollup_fanout(2)
        .unwrap();
    let mut dag_f2 = LosslessSummaryDag::with_config(cfg_f2).unwrap();
    let mut bsrc_f2 = Vec::with_capacity(2048 * 72);
    for i in 0..2_048usize {
        let turn = format!(
            "limit {} 100 101 102 103 104 105 106 107 108 109 110 111 112 113",
            i
        );
        dag_f2.append_turn(&mut bsrc_f2, &turn, &tok).unwrap();
    }
    assert!(
        dag_f2.max_depth() <= 32,
        "fanout=2 max_depth {} exceeded 32 on 2,048 turns",
        dag_f2.max_depth()
    );
    assert!(dag_f2.active_view_tokens(&tok) <= 14);
}

#[test]
fn test_14_5mib_inline_base64_data_url_roundtrip_and_symmetric_wire_limits() {
    assert_eq!(MAX_DAG_NODES, MAX_WIRE_NODES);
    assert_eq!(MAX_CHILDREN_PER_NODE, MAX_WIRE_CHILDREN_PER_NODE);
    assert_eq!(MAX_NODE_SUMMARY_BYTES, MAX_WIRE_SUMMARY_BYTES);
    assert_eq!(MAX_NODE_SUMMARY_BYTES, 16 * 1024);
    assert_eq!(MAX_IDENTIFIER_BYTES, 128);

    let tok = NaiveTokenizer;
    let payload_len = 5 * 1024 * 1024 + 256 * 1024; // ~5.25 MiB Base64 blob (> old 4 MiB wire cap)
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut b64_blob = String::with_capacity(payload_len + 2);
    for i in 0..payload_len {
        b64_blob.push(alphabet[(i * 7 + 3) & 63] as char);
    }
    b64_blob.push_str("==");

    let huge_turn = format!(
        "## Architecture Diagram
Embedded screenshot ![ClusterTopology_v2](data:image/png;base64,{b64_blob}) requires max_frame_kb = 4096 unless emergency_strip is active."
    );
    // Also test a multi-megabyte unspaced `key=value` / identifier blob without `;base64,`:
    let raw_hex_blob = format!("oversized_token_{}=99", "A1b2C3d4".repeat(200_000));

    let mut dag = LosslessSummaryDag::new(18, 32).unwrap();
    let mut bsrc = Vec::with_capacity(huge_turn.len() + raw_hex_blob.len() + 256);
    dag.append_turn(&mut bsrc, &huge_turn, &tok).unwrap();
    dag.append_turn(&mut bsrc, &raw_hex_blob, &tok).unwrap();
    dag.append_turn(
        &mut bsrc,
        "Follow-up turn: enforce replica_quorum >= 3.",
        &tok,
    )
    .unwrap();

    for node in dag.nodes() {
        assert!(
            node.summary_text.len() <= MAX_NODE_SUMMARY_BYTES,
            "node {} summary len {} exceeded MAX_NODE_SUMMARY_BYTES ({MAX_NODE_SUMMARY_BYTES})",
            node.node_id,
            node.summary_text.len()
        );
        assert!(
            !node.summary_text.contains(&b64_blob[..256]),
            "giant Base64 payload leaked into skeletal summary"
        );
    }
    assert!(dag
        .node(0)
        .unwrap()
        .summary_text
        .contains("ClusterTopology_v2"));
    assert!(dag.node(0).unwrap().summary_text.contains("4096"));

    // Wire encode + decode + isolated lossless expansion of the 5.25 MiB turn must round-trip 100%:
    let wire = encode_summary_dag_section(&dag).expect("encode 5 MiB Base64 DAG");
    let decoded = decode_summary_dag_section(&wire).expect("decode 5 MiB Base64 DAG");
    assert_eq!(decoded, dag);

    let root_id = decoded.active_root_ids()[0];
    let exp = expand_dag_node_isolated(&decoded, root_id, &bsrc, bsrc.len()).unwrap();
    assert_eq!(exp.slices.len(), 3);
    assert_eq!(exp.slices[0].as_str().unwrap(), huge_turn);
    assert_eq!(exp.slices[1].as_str().unwrap(), raw_hex_blob);

    // Flipping 1 bit deep inside the 5.25 MiB Base64 payload in .bsrc must still fail closed:
    let mut tampered = bsrc.clone();
    tampered[2 * 1024 * 1024 + 137] ^= 0x04;
    assert!(matches!(
        expand_dag_node_isolated(&decoded, root_id, &tampered, tampered.len()),
        Err(DagError::CommitmentMismatch { .. })
    ));

    // Verify decoder rejects crafted wire payloads exceeding MAX_NODE_SUMMARY_BYTES:
    let mut small_dag = LosslessSummaryDag::new(32, 64).unwrap();
    let mut small_bsrc = Vec::new();
    small_dag
        .append_turn(&mut small_bsrc, "alpha = 10", &tok)
        .unwrap();
    let clean_small_wire = encode_summary_dag_section(&small_dag).unwrap();
    let body_end = clean_small_wire.len() - 4;
    let summary_len_off = 44 + 60; // header(40) + 1 root(4) + fixed node prefix before summary_len(60)
    let mut oversized_summary_wire = Vec::from(&clean_small_wire[..summary_len_off]);
    let illegal_len = (MAX_NODE_SUMMARY_BYTES + 1) as u32;
    oversized_summary_wire.extend_from_slice(&illegal_len.to_le_bytes());
    oversized_summary_wire.resize(
        oversized_summary_wire.len() + MAX_NODE_SUMMARY_BYTES + 1,
        b'x',
    );
    let _ = body_end;
    oversized_summary_wire.extend_from_slice(&0u32.to_le_bytes());
    resign_wire_crc32(&mut oversized_summary_wire);
    assert!(matches!(
        decode_summary_dag_section(&oversized_summary_wire),
        Err(DagError::OverflowGuard(_))
    ));
}

#[test]
fn test_15_digit_grouping_commas_stay_intact_across_skeleton_and_dag_rollups() {
    let tok = O200kTokenizer::new();
    let sentence = "The rate limit is 5,000 requests.";
    let l1 = extract_zero_llm_skeleton(
        sentence,
        None,
        None,
        EscalationLevel::FullSkeleton,
        64,
        &tok,
    );
    assert!(
        l1.contains("5,000"),
        "expected '5,000' intact in FullSkeleton, got: {l1}"
    );
    assert!(
        !l1.contains("5; 000"),
        "digit-grouping comma must never split into '5; 000', got: {l1}"
    );

    let l2 = extract_zero_llm_skeleton(
        sentence,
        None,
        None,
        EscalationLevel::CompactSignature,
        32,
        &tok,
    );
    assert!(
        l2.contains("5,000"),
        "expected '5,000' intact in CompactSignature, got: {l2}"
    );

    let mut dag = LosslessSummaryDag::new(40, 80).unwrap();
    let mut bsrc = Vec::new();
    dag.append_turn(&mut bsrc, sentence, &tok).unwrap();
    dag.append_turn(
        &mut bsrc,
        "Regional quota is 1,234,567 events, and burst cap >= 25,000 ops/sec.",
        &tok,
    )
    .unwrap();
    let rendered = dag.render_active_context();
    assert!(rendered.contains("5,000"), "rendered: {rendered}");
    assert!(rendered.contains("1,234,567"), "rendered: {rendered}");
    assert!(rendered.contains("25,000"), "rendered: {rendered}");
    assert!(!rendered.contains("5; 000"), "rendered: {rendered}");
    assert!(!rendered.contains("1; 234"), "rendered: {rendered}");
}

#[test]
fn test_16_leading_and_trailing_conditional_guard_clauses_preserve_main_action() {
    let tok = O200kTokenizer::new();

    let cases = [
        (
            "Unless maintenance is active, bypass the cache.",
            "Unless maintenance is active",
            "bypass the cache",
        ),
        (
            "Bypass the cache, unless maintenance is active.",
            "Bypass the cache",
            "unless maintenance is active",
        ),
        (
            "If primary quorum is degraded, reject write transactions.",
            "If primary quorum is degraded",
            "reject write transactions",
        ),
        (
            "Reject write transactions, if primary quorum is degraded.",
            "Reject write transactions",
            "if primary quorum is degraded",
        ),
        (
            "Provided that signature verification succeeds, admit the webhook.",
            "Provided that signature verification succeeds",
            "admit the webhook",
        ),
        (
            "Admit the webhook, only if signature verification succeeds.",
            "Admit the webhook",
            "only if signature verification succeeds",
        ),
        (
            "Drain worker queues, in case upstream failover triggers.",
            "Drain worker queues",
            "in case upstream failover triggers",
        ),
        (
            "メンテナンスが有効でない限り、キャッシュをバイパスする。",
            "メンテナンスが有効でない限り",
            "キャッシュをバイパスする",
        ),
        (
            "Until migration completes, bypass the cache.",
            "Until migration completes",
            "bypass the cache",
        ),
        (
            "Before deploying, drain workers.",
            "Before deploying",
            "drain workers",
        ),
        (
            "Without a valid token, reject the request.",
            "Without a valid token",
            "reject the request",
        ),
        (
            "Except in maintenance mode, serve from cache.",
            "Except in maintenance mode",
            "serve from cache",
        ),
        (
            "メンテナンス終了まで、キャッシュを迂回する。",
            "メンテナンス終了まで",
            "キャッシュを迂回する",
        ),
    ];

    for (input, expected_a, expected_b) in cases {
        let skel =
            extract_zero_llm_skeleton(input, None, None, EscalationLevel::FullSkeleton, 96, &tok);
        assert!(
            skel.contains(expected_a) && skel.contains(expected_b),
            "input: {input:?} -> skeleton lost paired clause: {skel:?}"
        );
    }

    // Parenthetical + 3-clause leading/trailing guarded sentences (including periods/commas inside parens
    // and >320-char long guarded sentences):
    let multi_cases: &[(&str, &[&str])] = &[
        (
            "Unless maintenance (scheduled window) is active, log a notice, bypass the cache.",
            &[
                "Unless maintenance (scheduled window) is active",
                "log a notice",
                "bypass the cache",
            ],
        ),
        (
            "Unless maintenance (e.g. scheduled downtime, hotfix) is active, log a notice, bypass the cache.",
            &[
                "Unless maintenance (e.g. scheduled downtime, hotfix) is active",
                "log a notice",
                "bypass the cache",
            ],
        ),
        (
            "Bypass the cache, clear local state, unless maintenance is active.",
            &[
                "Bypass the cache",
                "clear local state",
                "unless maintenance is active",
            ],
        ),
    ];
    for &(input, needles) in multi_cases {
        let full_summary =
            extract_zero_llm_skeleton(input, None, None, EscalationLevel::FullSkeleton, 128, &tok);
        for &needle in needles {
            assert!(
                full_summary.contains(needle),
                "input {input:?} lost {needle:?} in full_summary {full_summary:?}"
            );
        }

        let mut single_dag = LosslessSummaryDag::new(128, 192).unwrap();
        let mut sb = Vec::new();
        let lid = single_dag.append_turn(&mut sb, input, &tok).unwrap();
        let leaf_summary = &single_dag.node(lid).unwrap().summary_text;
        for &needle in needles {
            assert!(
                leaf_summary.contains(needle),
                "leaf full_summary for {input:?} lost {needle:?}: {leaf_summary:?}"
            );
        }
    }

    let long_guarded = format!(
        "Unless primary regional cluster maintenance ({}) is currently active across availability zones, emit a structured audit warning to the compliance stream, bypass the distributed read-through cache.",
        "scheduled maintenance window with extended quorum draining and operator verification "
            .repeat(3)
    );
    assert!(long_guarded.chars().count() > 320);
    let long_skel = extract_zero_llm_skeleton(
        &long_guarded,
        None,
        None,
        EscalationLevel::FullSkeleton,
        256,
        &tok,
    );
    assert!(long_skel.contains("Unless primary regional cluster maintenance"));
    assert!(long_skel.contains("emit a structured audit warning"));
    assert!(long_skel.contains("bypass the distributed read-through cache"));

    // Verify coupled conditional + main action survives multi-turn DAG Level-1 roll-ups,
    // while unrelated filler in separate sentences is still filtered out:
    let rollup_turns = [
        "Unless maintenance is active, bypass the cache. Unrelated chat about afternoon coffee pastries and weekend hiking plans in the mountains.",
        "Rotate session keys, when audit mode is enabled. Side note about sunny weather and casual lunch table reservations downtown today.",
        "Drop unverified packets, except during loopback diagnostics. Casual hallway conversation regarding office plants and ergonomic chairs.",
        "Whenever leader lease expires, halt local commits. Extra background chatter about team trivia night and board games.",
    ];
    let uncompacted_view_tokens = {
        let mut probe_dag = LosslessSummaryDag::new(4096, 8192).unwrap();
        let mut probe_bsrc = Vec::new();
        for turn in rollup_turns {
            probe_dag.append_turn(&mut probe_bsrc, turn, &tok).unwrap();
        }
        probe_dag.active_view_tokens(&tok)
    };
    let tau_hard = uncompacted_view_tokens.saturating_sub(2).max(16);
    let tau_soft = uncompacted_view_tokens.saturating_sub(6).max(12);
    let mut dag = LosslessSummaryDag::new(tau_soft, tau_hard).unwrap();
    let mut bsrc = Vec::new();
    for turn in rollup_turns {
        dag.append_turn(&mut bsrc, turn, &tok).unwrap();
    }

    assert!(
        dag.stats().level1_nodes_created >= 1,
        "expected Level-1 FullSkeleton rollup, stats: {:?}",
        dag.stats()
    );
    assert_eq!(dag.stats().level2_escalations, 0);
    let ctx = dag.render_active_context();
    assert!(ctx.contains("bypass the cache"), "ctx: {ctx}");
    assert!(ctx.contains("Rotate session keys"), "ctx: {ctx}");
    assert!(ctx.contains("Drop unverified packets"), "ctx: {ctx}");
    assert!(ctx.contains("halt local commits"), "ctx: {ctx}");
    assert!(!ctx.contains("afternoon coffee"), "ctx: {ctx}");
}

#[test]
fn test_17_mid_line_heading_streaming_vs_batch_exact_scope_and_wire_parity() {
    let tok = O200kTokenizer::new();

    // 1. Exact Devin Finding 5 document: "## Limits. Quota is 10.\n"
    let doc = "## Limits. Quota is 10.\n";
    let spans: Vec<(usize, usize)> = SentenceAtomizer
        .atomize(doc)
        .into_iter()
        .map(|f| f.source_span)
        .collect();
    assert_eq!(spans.len(), 2);

    let mut dag_stream = LosslessSummaryDag::new(32, 64).unwrap();
    for &sp in &spans {
        dag_stream.ingest_span(doc.as_bytes(), sp, &tok).unwrap();
    }

    let mut dag_batch = LosslessSummaryDag::new(32, 64).unwrap();
    dag_batch
        .ingest_spans_batch(doc.as_bytes(), &spans, &tok)
        .unwrap();

    assert_eq!(dag_stream.nodes(), dag_batch.nodes());
    assert_eq!(dag_stream.node(1).unwrap().scope.heading_span_len, 0);
    assert!(!dag_stream.node(1).unwrap().summary_text.contains("Limits"));
    assert_eq!(
        encode_summary_dag_section(&dag_stream).unwrap(),
        encode_summary_dag_section(&dag_batch).unwrap()
    );

    // 2. Mixed multi-line + mid-line heading + unterminated EOF line stress check:
    let mixed_doc = "## Limits. Quota is 10. Burst is 20.
## True Heading
First scoped rule sets max_conn = 100. Second mid-line rule sets min_conn = 4.
[SectionConfig]
Inline config timeout_ms = 250 unless fallback_mode is set.";
    let mixed_spans: Vec<(usize, usize)> = SentenceAtomizer
        .atomize(mixed_doc)
        .into_iter()
        .map(|f| f.source_span)
        .collect();
    assert!(mixed_spans.len() >= 6);

    let mut mix_stream = LosslessSummaryDag::new(40, 72).unwrap();
    for &sp in &mixed_spans {
        mix_stream
            .ingest_span(mixed_doc.as_bytes(), sp, &tok)
            .unwrap();
    }
    let mut mix_batch = LosslessSummaryDag::new(40, 72).unwrap();
    mix_batch
        .ingest_spans_batch(mixed_doc.as_bytes(), &mixed_spans, &tok)
        .unwrap();

    assert_eq!(mix_stream, mix_batch);
    assert_eq!(
        encode_summary_dag_section(&mix_stream).unwrap(),
        encode_summary_dag_section(&mix_batch).unwrap()
    );
}

#[test]
fn test_18_empty_and_whitespace_turns_never_panic_and_roundtrip_losslessly() {
    let turns = ["", "First turn.", "", "   ", "Second turn."];

    // 1. Both spacious budget (multi-root leaf frontier) and ultra-tight budget (Stage 1/2/3 compaction)
    for (tau_soft, tau_hard) in [(64usize, 128usize), (3usize, 8usize)] {
        let tok = NaiveTokenizer;
        let mut dag = LosslessSummaryDag::new(tau_soft, tau_hard).unwrap();
        let mut bsrc = Vec::new();
        let mut leaf_ids = Vec::new();

        for &turn in &turns {
            let lid = dag.append_turn(&mut bsrc, turn, &tok).unwrap();
            leaf_ids.push(lid);
            assert!(dag.active_view_tokens(&tok) <= tau_hard);
        }
        // Appending trailing empty turns at non-empty EOF must also succeed cleanly:
        let trailing_empty_id = dag.append_turn(&mut bsrc, "", &tok).unwrap();
        leaf_ids.push(trailing_empty_id);

        let wire = encode_summary_dag_section(&dag).unwrap();
        let decoded = decode_summary_dag_section(&wire).unwrap();
        assert_eq!(decoded, dag);

        // Individual leaf expansion:
        let expected_all = ["", "First turn.", "", "   ", "Second turn.", ""];
        for (idx, &lid) in leaf_ids.iter().enumerate() {
            let exp = expand_dag_node_isolated(&decoded, lid, &bsrc, usize::MAX).unwrap();
            assert_eq!(exp.slices.len(), 1);
            assert_eq!(exp.slices[0].as_str().unwrap(), expected_all[idx]);
        }

        // Across all active roots, every turn (including empty and whitespace turns) expands in exact order:
        let mut collected = Vec::new();
        for &rid in decoded.active_root_ids() {
            let exp = expand_dag_node_isolated(&decoded, rid, &bsrc, usize::MAX).unwrap();
            for sl in exp.slices {
                collected.push(sl.as_str().unwrap().to_string());
            }
        }
        assert_eq!(collected, expected_all);

        // Batch ingestion over the exact leaf spans produces identical SDAG wire bytes:
        let spans: Vec<(usize, usize)> = leaf_ids
            .iter()
            .map(|&lid| {
                let c = decoded.node(lid).unwrap().commitment;
                let s = c.bsrc_offset as usize;
                let e = s + c.byte_len as usize;
                (s, e)
            })
            .collect();
        let mut batch_dag = LosslessSummaryDag::new(tau_soft, tau_hard).unwrap();
        batch_dag.ingest_spans_batch(&bsrc, &spans, &tok).unwrap();
        assert_eq!(encode_summary_dag_section(&batch_dag).unwrap(), wire);
    }
}

#[test]
fn test_19_cjk_declarative_kanji_compounds_never_false_trigger_cond() {
    let tok = NaiveTokenizer;

    // Negative cases: kanji compounds ending in 間は / 際は / 時は, demonstratives, and なければならない
    for declarative in [
        "所要時間は 5 分です。",
        "ログ保持期間は 90 日です。",
        "空き空間は 12 ブロック、対象人間は 3 名です。",
        "実際は 500 リクエストでした。",
        "最終更新日時は 2026-12-18、定時は 09:00 です。",
        "この間は 5 件でした。",
        "TLS検証を有効にしなければならない。",
    ] {
        let mut dag = LosslessSummaryDag::new(4, 16).unwrap();
        let mut bsrc = Vec::new();
        dag.append_turn(&mut bsrc, declarative, &tok).unwrap();
        let rendered = dag.render_active_context();
        assert!(
            !rendered.contains("?COND"),
            "declarative fact {declarative:?} falsely tagged ?COND in active context: {rendered:?}"
        );
    }

    // Positive cases: hiragana attributive + 間は and の間は MUST tag ?COND and preserve action
    for (guarded, guard_part, action_part) in [
        (
            "処理が続く間は接続を閉じない。",
            "処理が続く間は",
            "接続を閉じない",
        ),
        (
            "同期が動いている間は、キャッシュを破棄しない。",
            "同期が動いている間は",
            "キャッシュを破棄しない",
        ),
        (
            "メンテナンスの間は接続を拒否する。",
            "メンテナンスの間は",
            "接続を拒否する",
        ),
    ] {
        let full = extract_zero_llm_skeleton(
            guarded,
            None,
            None,
            EscalationLevel::FullSkeleton,
            128,
            &tok,
        );
        assert!(
            full.contains(guard_part) && full.contains(action_part),
            "guarded {guarded:?} lost guard or action in FullSkeleton: {full:?}"
        );

        // Force Stage-2 CompactSignature inside DAG and verify ?COND is emitted:
        let mut dag = LosslessSummaryDag::new(2, 12).unwrap();
        let mut bsrc = Vec::new();
        dag.append_turn(&mut bsrc, guarded, &tok).unwrap();
        let ctx = dag.render_active_context();
        assert!(
            ctx.contains("?COND"),
            "expected ?COND in CompactSignature for {guarded:?}, got: {ctx:?}"
        );
    }
}

#[test]
fn test_20_long_conditional_rules_preserve_clause_final_outcomes_and_actions() {
    let tok = O200kTokenizer::new();

    // 1. Exact Devin #4971168139 (>320 chars, 115-char condition ending in "failed" + 2 actions):
    let rule_350 = "If the migration report from the secondary region shows that the final verification of the restored database failed, immediately transition the primary global write coordinator into strict read-only protection lockdown across all availability zones, dispatch an automated high-severity paging alert to the database reliability engineering rotation.";
    assert!(rule_350.chars().count() > 320);

    let full_350 = extract_zero_llm_skeleton(
        rule_350,
        None,
        None,
        EscalationLevel::FullSkeleton,
        256,
        &tok,
    );
    assert!(
        full_350.contains("restored database failed"),
        "clause-final 'failed' was truncated from FullSkeleton: {full_350:?}"
    );
    assert!(
        full_350.contains("read-only protection lockdown"),
        "first action lost: {full_350:?}"
    );
    assert!(
        full_350.contains("paging alert"),
        "second action lost: {full_350:?}"
    );

    let mut dag = LosslessSummaryDag::new(256, 384).unwrap();
    let mut bsrc = Vec::new();
    let lid = dag.append_turn(&mut bsrc, rule_350, &tok).unwrap();
    assert!(dag
        .node(lid)
        .unwrap()
        .summary_text
        .contains("restored database failed"));
    assert!(dag
        .node(lid)
        .unwrap()
        .summary_text
        .contains("read-only protection lockdown"));

    // 2. Ultra-long (>650 chars, >512 cap) guarded rule where the condition clause itself is >260 chars
    // and ends with "verification of the restored database failed":
    let ultra_cond = format!(
        "If the cross-region disaster recovery migration report generated by {} shows that the final cryptographic verification of the restored database failed, switch the cluster routing plane into strict read-only mode immediately, block all background schema compaction jobs until manual operator sign-off.",
        "the secondary archival validation pipeline across continental replica shards ".repeat(5)
    );
    assert!(ultra_cond.chars().count() > 550);
    let full_ultra = extract_zero_llm_skeleton(
        &ultra_cond,
        None,
        None,
        EscalationLevel::FullSkeleton,
        300,
        &tok,
    );
    assert!(
        full_ultra.contains("If the cross-region"),
        "condition head lost: {full_ultra:?}"
    );
    assert!(
        full_ultra.contains("restored database failed"),
        "condition tail 'restored database failed' lost on >512-char sentence: {full_ultra:?}"
    );
    assert!(
        full_ultra.contains("read-only mode"),
        "governed action lost on >512-char sentence: {full_ultra:?}"
    );
}

#[test]
fn test_21_parenthetical_numeric_limits_past_120_chars_preserved_in_full_summary() {
    let tok = O200kTokenizer::new();

    // 1. Exact Devin #4971168245 non-conditional sentence (145 chars, "(with a maximum of 500 connections)." past char 120):
    let doc_145 = "The service can be configured through the standard deployment interface described in the administrator guide (with a maximum of 500 connections).";
    assert!(doc_145.find("500").unwrap() > 120);

    let full_145 = extract_zero_llm_skeleton(
        doc_145,
        None,
        None,
        EscalationLevel::FullSkeleton,
        128,
        &tok,
    );
    assert!(
        full_145.contains("500 connections"),
        "expected '500 connections' in FullSkeleton, got: {full_145:?}"
    );

    let mut dag = LosslessSummaryDag::new(128, 192).unwrap();
    let mut bsrc = Vec::new();
    let lid0 = dag.append_turn(&mut bsrc, doc_145, &tok).unwrap();
    assert!(
        dag.node(lid0)
            .unwrap()
            .summary_text
            .contains("500 connections"),
        "leaf summary lost parenthetical limit: {:?}",
        dag.node(lid0).unwrap().summary_text
    );

    // 2. Even longer (>300 chars) non-conditional prose with trailing parenthetical numeric limit:
    let doc_320 = format!(
        "The distributed ingress proxy service can be configured through {} (with a maximum of 500 connections).",
        "the standard enterprise deployment and declarative configuration interface documented in chapter seven of the operations manual ".repeat(2).trim()
    );
    assert!(doc_320.chars().count() > 280);
    let full_320 = extract_zero_llm_skeleton(
        &doc_320,
        None,
        None,
        EscalationLevel::FullSkeleton,
        160,
        &tok,
    );
    assert!(
        full_320.contains("500 connections"),
        "expected '500 connections' preserved via middle elision on >280-char sentence, got: {full_320:?}"
    );
}

#[test]
fn test_22_cjk_activity_chu_and_english_participial_guards_preserve_actions() {
    let tok = O200kTokenizer::new();

    // 1. Positive guarded rules: Japanese <activity>中は and English Pending / Given / Failing
    // must populate salient_clauses with BOTH condition and action (even when paired with a
    // second numeric sentence so fallback_clause is not used!):
    let guarded_cases = [
        (
            "メンテナンス中は、接続を拒否する。",
            "メンテナンス中は",
            "接続を拒否する",
        ),
        (
            "作業中は、設定を変更しない。",
            "作業中は",
            "設定を変更しない",
        ),
        ("作業中は電源を切らない。", "作業中は", "電源を切らない"),
        (
            "Pending approval, keep the service offline.",
            "Pending approval",
            "keep the service offline",
        ),
        (
            "Keep the service offline, pending approval.",
            "Keep the service offline",
            "pending approval",
        ),
        (
            "Given a valid token, allow the request.",
            "Given a valid token",
            "allow the request",
        ),
        (
            "Failing verification, abort the deployment.",
            "Failing verification",
            "abort the deployment",
        ),
        (
            "Failing approval, abort the rollout.",
            "Failing approval",
            "abort the rollout",
        ),
    ];

    for (rule, expected_guard, expected_action) in guarded_cases {
        let standalone =
            extract_zero_llm_skeleton(rule, None, None, EscalationLevel::FullSkeleton, 128, &tok);
        assert!(
            standalone.contains(expected_guard) && standalone.contains(expected_action),
            "standalone rule {rule:?} lost guard or action: {standalone:?}"
        );

        // Also test alongside a second numeric sentence in the same turn (proving it enters
        // `salient_clauses` directly rather than relying on `fallback_clause`):
        let multi_sent_turn = format!("{rule} Retry limit is 3.");
        let mut dag = LosslessSummaryDag::new(128, 192).unwrap();
        let mut bsrc = Vec::new();
        let lid = dag.append_turn(&mut bsrc, &multi_sent_turn, &tok).unwrap();
        let leaf_sum = &dag.node(lid).unwrap().summary_text;
        assert!(
            leaf_sum.contains(expected_guard)
                && leaf_sum.contains(expected_action)
                && leaf_sum.contains("3"),
            "multi-sentence turn {multi_sent_turn:?} lost guarded rule in leaf summary: {leaf_sum:?}"
        );
    }

    // 2. Negative declarative sentences must NOT emit ?COND:
    let naive = NaiveTokenizer;
    for decl in [
        "所要時間は 5 分です。",
        "世の中は広い。",
        "心の中は穏やかです。",
        "日中は 25 度です。",
        "午前中は 50 件でした。",
        "Pending requests are 5.",
        "Given parameters are 4.",
        "Failing pods are 3.",
    ] {
        let mut dag = LosslessSummaryDag::new(2, 14).unwrap();
        let mut bsrc = Vec::new();
        dag.append_turn(&mut bsrc, decl, &naive).unwrap();
        let ctx = dag.render_active_context();
        assert!(
            !ctx.contains("?COND"),
            "declarative {decl:?} falsely emitted ?COND: {ctx:?}"
        );
    }
}

#[test]
fn test_23_round5_combined_cond_temp_past_observation_lexical_chu_and_noun_lists() {
    let tok = O200kTokenizer::new();
    let naive = NaiveTokenizer;

    // 1. (#4971636894) Single-clause Japanese rule combining <activity>中は and 承認なしでは
    // must retain BOTH ?COND and @TEMP (plus !NEG) when compressed in the DAG, and full text in FullSkeleton.
    let combined_ja = "作業中は承認なしでは設定を変更しない。";
    let full_combined = extract_zero_llm_skeleton(
        combined_ja,
        None,
        None,
        EscalationLevel::FullSkeleton,
        128,
        &tok,
    );
    assert!(
        full_combined.contains("作業中は承認なしでは設定を変更しない"),
        "FullSkeleton dropped combined rule: {full_combined:?}"
    );
    {
        let mut dag = LosslessSummaryDag::new(2, 14).unwrap();
        let mut bsrc = Vec::new();
        dag.append_turn(&mut bsrc, combined_ja, &naive).unwrap();
        let ctx = dag.render_active_context();
        assert!(
            ctx.contains("!NEG") && ctx.contains("?COND") && ctx.contains("@TEMP"),
            "expected !NEG, ?COND, and @TEMP together for {combined_ja:?}, got: {ctx:?}"
        );
    }

    // 2. (#4971637097) Past-tense observations with or without 読点 must NOT emit @TEMP,
    // whereas operational rules with 読点 ("作業中は、設定を変更しない。") MUST emit @TEMP and keep action.
    for past_obs in [
        "作業中はサーバーが静かでした。",
        "作業中は、サーバーが静かでした。",
        "作業中はサーバーが静かだった。",
        "作業中は、サーバーが静かだった。",
        "メンテナンス中は、遅延が発生していました。",
    ] {
        let mut dag = LosslessSummaryDag::new(2, 14).unwrap();
        let mut bsrc = Vec::new();
        dag.append_turn(&mut bsrc, past_obs, &naive).unwrap();
        let ctx = dag.render_active_context();
        assert!(
            !ctx.contains("@TEMP"),
            "past observation {past_obs:?} falsely emitted @TEMP: {ctx:?}"
        );
    }
    {
        let active_with_comma = "作業中は、設定を変更しない。";
        let mut dag = LosslessSummaryDag::new(2, 14).unwrap();
        let mut bsrc = Vec::new();
        dag.append_turn(&mut bsrc, active_with_comma, &naive)
            .unwrap();
        let ctx = dag.render_active_context();
        assert!(
            ctx.contains("@TEMP") && ctx.contains("!NEG"),
            "active rule {active_with_comma:?} lost @TEMP or !NEG: {ctx:?}"
        );
        let full_rule = extract_zero_llm_skeleton(
            active_with_comma,
            None,
            None,
            EscalationLevel::FullSkeleton,
            128,
            &tok,
        );
        assert!(
            full_rule.contains("作業中は") && full_rule.contains("設定を変更しない"),
            "FullSkeleton lost guard or action on {active_with_comma:?}: {full_rule:?}"
        );
    }

    // 3. (#4971637191) Lexical -中 words ("東京一極集中は...") vs genuine activity stem ("作業中は...").
    for lexical in [
        "東京一極集中は住宅価格を押し上げる。",
        "一極集中はインフラ負荷を高める。",
        "議論に熱中は禁物です。",
    ] {
        let mut dag = LosslessSummaryDag::new(2, 14).unwrap();
        let mut bsrc = Vec::new();
        dag.append_turn(&mut bsrc, lexical, &naive).unwrap();
        let ctx = dag.render_active_context();
        assert!(
            !ctx.contains("@TEMP"),
            "lexical -中 sentence {lexical:?} falsely emitted @TEMP: {ctx:?}"
        );
    }

    // 4. (#4971637003) English coordinate noun lists ("Pending requests, completed jobs, and failed tasks total 12.")
    // paired with sentence-initial and sentence-final participial conditional clauses.
    for noun_list in [
        "Pending requests, completed jobs, and failed tasks total 12.",
        "Completed jobs, pending requests, and failed tasks total 12.",
        "Completed jobs, failed tasks, and pending requests total 12.",
        "Pending requests: 5, completed jobs: 7.",
    ] {
        let mut dag = LosslessSummaryDag::new(2, 14).unwrap();
        let mut bsrc = Vec::new();
        dag.append_turn(&mut bsrc, noun_list, &naive).unwrap();
        let ctx = dag.render_active_context();
        assert!(
            !ctx.contains("?COND"),
            "noun list {noun_list:?} falsely emitted ?COND: {ctx:?}"
        );
    }

    for (cond_rule, guard_part, action_part) in [
        (
            "Pending approval, keep the service offline.",
            "Pending approval",
            "keep the service offline",
        ),
        (
            "Keep the service offline, pending approval.",
            "Keep the service offline",
            "pending approval",
        ),
        (
            "Pending security review, the endpoint remains disabled.",
            "Pending security review",
            "the endpoint remains disabled",
        ),
        (
            "The endpoint remains disabled, pending security review.",
            "The endpoint remains disabled",
            "pending security review",
        ),
    ] {
        let full = extract_zero_llm_skeleton(
            cond_rule,
            None,
            None,
            EscalationLevel::FullSkeleton,
            128,
            &tok,
        );
        assert!(
            full.contains(guard_part) && full.contains(action_part),
            "FullSkeleton for {cond_rule:?} missing part: {full:?}"
        );
        let mut dag = LosslessSummaryDag::new(2, 14).unwrap();
        let mut bsrc = Vec::new();
        dag.append_turn(&mut bsrc, cond_rule, &naive).unwrap();
        let ctx = dag.render_active_context();
        assert!(
            ctx.contains("?COND"),
            "CompactSignature for {cond_rule:?} missing ?COND: {ctx:?}"
        );
    }
}
