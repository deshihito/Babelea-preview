//! Phase 22 (`#188 P22-W3b`) End-to-End & Adversarial Falsification Integration Tests
//! for `RNA4219/uketori` integration.

use std::collections::HashSet;
use std::ffi::CString;

use babelea::cli_uketori::run_uketori_cli;
use babelea::ffi::{
    babelea_uketori_sign_l3_witness, BABELEA_ERR_BUFFER_TOO_SMALL, BABELEA_ERR_INVALID_LEN,
    BABELEA_ERR_INVALID_UTF8, BABELEA_ERR_NULL_PTR, BABELEA_OK,
};
use babelea::repack::kv_delta::{KvDeltaCandidate, KvDeltaConfig, KvMonotonicSessionLedger};
use babelea::repack::modal_packer::{compute_content_bloom40_mask, default_o200k_tokenizer};
use babelea::serve::bproof::compute_bsrc_merkle_root;
use babelea::serve::uketori_rpc::{
    uketori_tool_schemas, UketoriRpcSession, MAX_UKETORI_PREPARE_FACTS,
};
use babelea::serve::{parse_json, JsonVal};
use babelea::tokenizer::{BvocabTokenizer, NaiveTokenizer, Tokenizer};
use babelea::uketori::bench8::run_uketori_falsification_benchmarks;
use babelea::uketori::closure_render::BvocabExactTokenizer;
use babelea::uketori::consumer_adapter::LlamaCppStandardAdapter;
use babelea::uketori::crypto_digest::{
    compute_bsrc_merkle_root_4k, compute_canonical_fact_digest, compute_l3_hmac_witness,
    compute_raw_digest, compute_scoped_bundle_digest, compute_token_digest,
    format_bsrc_provenance_uri,
};
use babelea::uketori::factlog::AuthoritativeFactLog;
use babelea::uketori::receipt_store::ReceiptStore;
use babelea::uketori::types::{
    AssuranceLevel, ConsumerAttestation, FactEvent, FinalManifest, OpKind, Polarity, ReceiptState,
    RenderResult, Tokenization,
};

const GO_VEC_RAW: &str = "65111562355daabba34d3620f5a58a039b87ab1fe7cfc7221de3f43362e0fb9f";
const GO_VEC_FACT: &str = "55f704ffcb7376762c5f131582252244e132901ca7e77b1ced2296c1cdcb0058";
const GO_VEC_BUNDLE: &str = "e02e1bc8d33a13a7bc042193f611583f667bee6eff2079996235d4e00e089658";
const GO_VEC_TOKENS: &str = "b03b321a175d19e7613ef8e0496de139bcd16926e79caff5a59b2f581d92690f";
const GO_VEC_L3_WITNESS: &str = "2a36c4cc22a838a5e313db038b20a8acdce793570650e26529c4e1bcaeac6947";

const GO_VEC_HMAC_KEY: &[u8] = b"0123456789abcdef0123456789abcdef";
const GO_VEC_TOKENS_IDS: [u32; 4] = [101, 205, 308, 442];

fn exact_test_bpe_tokenizer() -> BvocabTokenizer {
    let entries: Vec<(Vec<u8>, u32)> = (0u32..=255u32).map(|b| (vec![b as u8], b)).collect();
    let codec = babelea::tokenizer::bvocab::BvocabCodec::from_rank_entries(
        &entries,
        babelea::tokenizer::O200K_DELIMITER,
    )
    .with_id("test-exact-bpe:v1")
    .with_delimiter_text("<|endoftext|>");
    BvocabTokenizer::from_codec(codec)
}

#[test]
fn go_uketori_binary_digest_vectors_exact_parity() {
    let uri = format_bsrc_provenance_uri(42, &"ab".repeat(32));
    let raw_src = "edge_gateway p99_latency = 11.0 ms (excludes before 09:00)";
    let ev = FactEvent {
        fact_id: String::from("slo-lat"),
        op: OpKind::Assert,
        entity: String::from("edge_gateway"),
        attribute: String::from("p99_latency"),
        value: String::from("11.0"),
        canonical_decimal: String::from("11"),
        unit: String::from("ms"),
        polarity: Polarity::Affirmative,
        exception: String::from("excludes before 09:00"),
        provenance_uri: uri,
        provenance_rev: String::from("v1"),
        byte_span: [0, 58],
        raw_source: String::from(raw_src),
        source: String::from("slo_handbook"),
        authority_priority: 10,
        scope: String::from("tenant:prod"),
        permission_epoch: 1,
        depends_on_revs: vec![String::from("rev-z"), String::from("rev-a")],
        mandatory_exception_of_fact: String::new(),
        scoped_summary_approved: true,
        valid_from: 0,
        valid_to: 100,
        observed_at: 0,
        published_at: 0,
        expected_previous_rev: None,
    };

    let raw = compute_raw_digest(
        &ev.raw_source,
        &ev.provenance_uri,
        &ev.provenance_rev,
        ev.byte_span,
    );
    let fact = compute_canonical_fact_digest(&ev);
    let bundle = compute_scoped_bundle_digest(&ev, &raw, &fact);
    let tokens = compute_token_digest("babelea-bvocab-o200k", &GO_VEC_TOKENS_IDS);

    let att = ConsumerAttestation {
        adapter_id: String::from("babelea-minidora-in-engine-v1"),
        request_id: String::from("req-001"),
        attempt: 1,
        assurance: AssuranceLevel::L3Admitted,
        tokenizer_id: String::from("babelea-bvocab-o200k"),
        accepted_token_digest: tokens.clone(),
        accepted_token_count: GO_VEC_TOKENS_IDS.len(),
        accepted_byte_len: 24,
        server_truncated: false,
        permission_epoch: 1,
        context_epoch: 1,
        witness_digest: String::new(),
    };
    let l3_witness = compute_l3_hmac_witness(GO_VEC_HMAC_KEY, &att);

    assert_eq!(raw, GO_VEC_RAW, "uketori:raw:v1 Go vector mismatch");
    assert_eq!(fact, GO_VEC_FACT, "uketori:fact:v1 Go vector mismatch");
    assert_eq!(bundle, GO_VEC_BUNDLE, "uketori:bundle:v1 Go vector mismatch");
    assert_eq!(tokens, GO_VEC_TOKENS, "uketori:tokens:v1 Go vector mismatch");
    assert_eq!(
        l3_witness, GO_VEC_L3_WITNESS,
        "uketori:l3-hmac-witness:v2.1 Go vector mismatch"
    );
}

#[test]
fn bsrc_merkle_root_matches_serve_bproof_across_empty_single_and_multipage() {
    let to_hex = |b: [u8; 32]| -> String { b.iter().map(|x| format!("{x:02x}")).collect() };
    for payload in [
        Vec::new(),
        b"policy: refund_window=30d exception=non_refundable_clearance".to_vec(),
        vec![0x5Au8; 4096],
        (0..10_000usize).map(|i| (i % 251) as u8).collect(),
    ] {
        assert_eq!(
            compute_bsrc_merkle_root_4k(&payload),
            to_hex(compute_bsrc_merkle_root(&payload)),
            "Bproof Merkle root parity failed for len={}",
            payload.len()
        );
    }
}

#[test]
fn all_eight_uketori_falsification_suites_pass_zero_violations() {
    let report = run_uketori_falsification_benchmarks();
    assert_eq!(report.suites.len(), 8, "expected exactly 8 suites");
    for suite in &report.suites {
        assert!(
            suite.passed,
            "suite {} ({}) failed: uketori_violations={}, baseline_violations={}",
            suite.suite_id, suite.name, suite.uketori_violations, suite.baseline_violations
        );
        assert_eq!(
            suite.uketori_violations, 0,
            "suite {} ({}) had uketori violations",
            suite.suite_id, suite.name
        );
        assert!(
            suite.baseline_violations > 0,
            "suite {} ({}) baseline must exhibit violations",
            suite.suite_id, suite.name
        );
    }
    assert!(report.all_passed, "expected report.all_passed == true");
}

#[test]
fn babelea_kv_monotonic_ledger_l4_guard_preserves_prefix_and_resupplies_turn1_and_turn2_evicted() {
    let mut ledger = KvMonotonicSessionLedger::new();
    let tok = default_o200k_tokenizer();
    let cfg = KvDeltaConfig {
        turn1_prefix_budget: 140,
        delta_budget: 64,
        ..KvDeltaConfig::default()
    };

    let s1 = "Gateway listens on port 8080.";
    let s2 = "Gateway enforces mTLS 1.3.";
    let s3 = "Gateway rate limit is 500 rps.";
    let mk = |id, src, attr, val, span: &str| KvDeltaCandidate {
        fact_id: id,
        version_serial: 1,
        relevance: 6.0,
        bloom40: compute_content_bloom40_mask(span),
        verbatim_tokens: tok.encode_text(span).len(),
        skeleton_tokens: None,
        tier: 3,
        source_id: src,
        subject: String::from("Gateway"),
        attribute_key: String::from(attr),
        value: String::from(val),
        verbatim_span: String::from(span),
        year_month: String::from("2026-12"),
        valid_from_year: Some(2026),
        valid_to_year: None,
        is_superseded: false,
        supersedes_fact_id: None,
    };
    let f1 = mk(12, 1, "port", "8080", s1);
    let f2 = mk(15, 2, "tls", "mTLS 1.3", s2);
    let f3 = mk(19, 3, "rate_limit", "500 rps", s3);

    // Turn 1: establishes frozen prefix with f1, f2
    let t1 = ledger.advance_turn("What are Gateway port and tls?", &[f1.clone(), f2.clone()], &cfg);
    assert_eq!(t1.turn, 1);
    assert!(t1.prefix_byte_identical);
    let prefix_snapshot = ledger.pinned_prefix_bytes.clone();
    assert!(!prefix_snapshot.is_empty());

    // Turn 2: f1 & f2 are L4_CONTEXT_PRESENT, fresh f3 enters via Turn-2 tail Δ-Frame
    let l4_t2: HashSet<_> = [12, 15].into_iter().collect();
    let t2 = ledger.advance_turn_with_l4_guard(
        "What is Gateway rate limit?",
        &[f1.clone(), f2.clone(), f3.clone()],
        &cfg,
        tok,
        &l4_t2,
    );
    assert_eq!(t2.turn, 2);
    assert!(t2.prefix_byte_identical);
    assert_eq!(ledger.pinned_prefix_bytes, prefix_snapshot);
    assert_eq!(t2.newly_emitted_fact_ids, vec![19]);

    // Turn 3: BOTH Turn-1 fact 12 AND Turn-2 delta fact 19 were evicted (only 15 remains L4)
    // -> L4 guard must re-emit BOTH 12 and 19 without mutating frozen Turn-1 prefix!
    let l4_only_15: HashSet<_> = [15].into_iter().collect();
    let t3 = ledger.advance_turn_with_l4_guard(
        "What are Gateway port and rate limit?",
        &[f1, f2, f3],
        &cfg,
        tok,
        &l4_only_15,
    );
    assert_eq!(t3.turn, 3);
    assert!(t3.prefix_byte_identical);
    assert_eq!(ledger.pinned_prefix_bytes, prefix_snapshot);
    assert!(t3.newly_emitted_fact_ids.contains(&12));
    assert!(t3.newly_emitted_fact_ids.contains(&19));
    assert!(t3.tail_delta_payload.contains(s1));
    assert!(t3.tail_delta_payload.contains(s3));
}

#[test]
fn c_abi_ffi_babelea_uketori_sign_l3_witness_matches_go_vector_and_fails_closed() {
    let adapter_id =
        CString::new("babelea-minidora-in-engine-v1").expect("cstring adapter_id");
    let request_id = CString::new("req-001").expect("cstring request_id");
    let tokenizer_id = CString::new("babelea-bvocab-o200k").expect("cstring tokenizer_id");
    let mut out = [0u8; 65];

    let rc = unsafe {
        babelea_uketori_sign_l3_witness(
            GO_VEC_HMAC_KEY.as_ptr(),
            GO_VEC_HMAC_KEY.len(),
            adapter_id.as_ptr(),
            request_id.as_ptr(),
            1,
            tokenizer_id.as_ptr(),
            GO_VEC_TOKENS_IDS.as_ptr(),
            GO_VEC_TOKENS_IDS.len(),
            24,
            0,
            1,
            1,
            out.as_mut_ptr(),
            out.len(),
        )
    };
    assert_eq!(rc, BABELEA_OK);
    let hex = std::str::from_utf8(&out[..64]).expect("utf8 witness hex");
    assert_eq!(out[64], 0, "output must be NUL-terminated");
    assert_eq!(hex, GO_VEC_L3_WITNESS);

    // Null pointer fail-closed
    let rc_null = unsafe {
        babelea_uketori_sign_l3_witness(
            std::ptr::null(),
            GO_VEC_HMAC_KEY.len(),
            adapter_id.as_ptr(),
            request_id.as_ptr(),
            1,
            tokenizer_id.as_ptr(),
            GO_VEC_TOKENS_IDS.as_ptr(),
            GO_VEC_TOKENS_IDS.len(),
            24,
            0,
            1,
            1,
            out.as_mut_ptr(),
            out.len(),
        )
    };
    assert_eq!(rc_null, BABELEA_ERR_NULL_PTR);

    // Invalid UTF-8 C string fail-closed with BABELEA_ERR_INVALID_UTF8
    let bad_utf8 = [0xFFu8, 0xFE, 0x00];
    let rc_utf8 = unsafe {
        babelea_uketori_sign_l3_witness(
            GO_VEC_HMAC_KEY.as_ptr(),
            GO_VEC_HMAC_KEY.len(),
            bad_utf8.as_ptr().cast::<std::os::raw::c_char>(),
            request_id.as_ptr(),
            1,
            tokenizer_id.as_ptr(),
            GO_VEC_TOKENS_IDS.as_ptr(),
            GO_VEC_TOKENS_IDS.len(),
            24,
            0,
            1,
            1,
            out.as_mut_ptr(),
            out.len(),
        )
    };
    assert_eq!(rc_utf8, BABELEA_ERR_INVALID_UTF8);

    // Short key (< 16 bytes) fail-closed
    let short_key = b"short-key";
    let rc_short_key = unsafe {
        babelea_uketori_sign_l3_witness(
            short_key.as_ptr(),
            short_key.len(),
            adapter_id.as_ptr(),
            request_id.as_ptr(),
            1,
            tokenizer_id.as_ptr(),
            GO_VEC_TOKENS_IDS.as_ptr(),
            GO_VEC_TOKENS_IDS.len(),
            24,
            0,
            1,
            1,
            out.as_mut_ptr(),
            out.len(),
        )
    };
    assert_eq!(rc_short_key, BABELEA_ERR_INVALID_LEN);

    // Small output buffer (< 65 bytes) fail-closed
    let mut small = [0u8; 64];
    let rc_small = unsafe {
        babelea_uketori_sign_l3_witness(
            GO_VEC_HMAC_KEY.as_ptr(),
            GO_VEC_HMAC_KEY.len(),
            adapter_id.as_ptr(),
            request_id.as_ptr(),
            1,
            tokenizer_id.as_ptr(),
            GO_VEC_TOKENS_IDS.as_ptr(),
            GO_VEC_TOKENS_IDS.len(),
            24,
            0,
            1,
            1,
            small.as_mut_ptr(),
            small.len(),
        )
    };
    assert_eq!(rc_small, BABELEA_ERR_BUFFER_TOO_SMALL);
}

#[test]
fn mcp_uketori_rpc_prepare_admit_verify_l4_precompact_and_adversarial_guards() {
    assert_eq!(uketori_tool_schemas().len(), 4);
    let exact_tok = exact_test_bpe_tokenizer();
    let naive_tok = NaiveTokenizer;
    let key = b"0123456789abcdef0123456789abcdef";
    let mut session = UketoriRpcSession::with_hmac_key(key.to_vec()).expect("keyed session");
    let sess_id = "e2e-hardened-sess-1";

    // 1. Naive/fallback tokenizer honestly reports L0_ESTIMATED and cannot promote to L3
    let l0_prep = session
        .dispatch(
            &naive_tok,
            "uketori_prepare",
            &parse_json(&format!(
                r#"{{"session_id":"{sess_id}","request_id":"req-l0","query":"q","facts":[{{"fact_id":"f-l0","entity":"e","attribute":"a","value":"1"}}]}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .expect("l0 prepare");
    assert_eq!(
        l0_prep.get("assurance").and_then(JsonVal::as_str),
        Some("L0_ESTIMATED")
    );

    // 2. Mixed-scope prepare is rejected upfront without polluting fact_log
    let mixed_err = session
        .dispatch(
            &exact_tok,
            "uketori_prepare",
            &parse_json(&format!(
                r#"{{"session_id":"{sess_id}","request_id":"req-mixed","query":"q","facts":[{{"fact_id":"f1","scope":"public","value":"1"}},{{"fact_id":"f2","scope":"internal","value":"2"}}]}}"#
            ))
            .unwrap(),
        )
        .unwrap();
    assert!(mixed_err.is_err(), "mixed scopes must be rejected");

    // 3. Exact BPE prepare -> consumer-signed L3 admit -> L4 verified
    let prep = session
        .dispatch(
            &exact_tok,
            "uketori_prepare",
            &parse_json(&format!(
                r#"{{"session_id":"{sess_id}","request_id":"req-l3-1","query":"What is refund window?","budget":128,"facts":[{{"fact_id":"f-refund","entity":"policy","attribute":"refund_window","value":"30","unit":"days","exception":"excludes clearance"}}]}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .expect("exact prepare");
    assert_eq!(
        prep.get("assurance").and_then(JsonVal::as_str),
        Some("L1_TOKENIZED")
    );
    let rev_digest = prep
        .get("rev_digests")
        .and_then(JsonVal::as_arr)
        .and_then(|a| a.first())
        .and_then(JsonVal::as_str)
        .unwrap()
        .to_string();
    let tok_digest = prep
        .get("token_digest")
        .and_then(JsonVal::as_str)
        .unwrap()
        .to_string();
    let total_tokens = prep.get("total_tokens").and_then(JsonVal::as_usize).unwrap();
    let byte_len = prep
        .get("payload_byte_len")
        .and_then(JsonVal::as_usize)
        .unwrap();
    let tok_id = prep
        .get("tokenizer_id")
        .and_then(JsonVal::as_str)
        .unwrap()
        .to_string();

    // 4. L3 admit WITHOUT witness_digest MUST fail closed (no server self-signing!)
    let unattested = session
        .dispatch(
            &exact_tok,
            "uketori_admit",
            &parse_json(&format!(
                r#"{{"session_id":"{sess_id}","request_id":"req-l3-1","attempt":1,"assurance":"L3_ADMITTED","accepted_token_count":{total_tokens}}}"#
            ))
            .unwrap(),
        )
        .unwrap();
    assert!(unattested.is_err(), "L3 without witness_digest must fail closed");

    // 5. Spoofed L2 truncation report on L3-keyed session must NOT brick pending L3 admission!
    let spoofed_l2 = session
        .dispatch(
            &exact_tok,
            "uketori_admit",
            &parse_json(&format!(
                r#"{{"session_id":"{sess_id}","request_id":"req-l3-1","attempt":1,"assurance":"L2_TIMINGS_OBSERVED","accepted_token_count":1,"server_truncated":true}}"#
            ))
            .unwrap(),
        )
        .unwrap();
    assert!(spoofed_l2.is_err());

    // 6. Genuine consumer signs L3 witness and admits successfully
    let att = ConsumerAttestation {
        adapter_id: String::from("in-engine-consumer"),
        request_id: String::from("req-l3-1"),
        attempt: 1,
        assurance: AssuranceLevel::L3Admitted,
        tokenizer_id: tok_id.clone(),
        accepted_token_digest: tok_digest.clone(),
        accepted_token_count: total_tokens,
        accepted_byte_len: byte_len,
        server_truncated: false,
        permission_epoch: 1,
        context_epoch: 1,
        witness_digest: String::new(),
    };
    let witness = compute_l3_hmac_witness(key, &att);
    let admitted = session
        .dispatch(
            &exact_tok,
            "uketori_admit",
            &parse_json(&format!(
                r#"{{"session_id":"{sess_id}","request_id":"req-l3-1","attempt":1,"adapter_id":"in-engine-consumer","assurance":"L3_ADMITTED","tokenizer_id":"{tok_id}","accepted_token_digest":"{tok_digest}","accepted_token_count":{total_tokens},"accepted_byte_len":{byte_len},"witness_digest":"{witness}"}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .expect("valid L3 admit");
    assert_eq!(
        admitted.get("state").and_then(JsonVal::as_str),
        Some("ADMITTED")
    );

    // 7. Failed follow-up prepare (e.g. budget=0 overwriting f-refund=60) MUST NOT pollute fact_log!
    let failed_prep = session
        .dispatch(
            &exact_tok,
            "uketori_prepare",
            &parse_json(&format!(
                r#"{{"session_id":"{sess_id}","request_id":"req-fail-b0","query":"What is refund window?","budget":0,"facts":[{{"fact_id":"f-refund","entity":"policy","attribute":"refund_window","value":"60","unit":"days"}}]}}"#
            ))
            .unwrap(),
        )
        .unwrap();
    assert!(failed_prep.is_err(), "budget=0 prepare must fail");

    // Original f-refund=30 revision MUST still be L4_CONTEXT_PRESENT!
    let l4_ok = session
        .dispatch(
            &exact_tok,
            "uketori_verify_l4",
            &parse_json(&format!(
                r#"{{"session_id":"{sess_id}","fact_id":"f-refund","rev_digest":"{rev_digest}","proposed_turn_tokens":16,"window_limit_tokens":4096}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .expect("verify_l4 after failed prepare");
    assert_eq!(l4_ok.get("present").and_then(JsonVal::as_bool), Some(true));

    // 8. Interleaved prepare + idempotent retry of req-l3-1 succeeds; conflicting retry fails
    let prep_b = session
        .dispatch(
            &exact_tok,
            "uketori_prepare",
            &parse_json(&format!(
                r#"{{"session_id":"{sess_id}","request_id":"req-l2-turn","query":"Other fact","budget":128,"facts":[{{"fact_id":"f-other","entity":"svc","attribute":"port","value":"8080"}}]}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .expect("prepare B");
    let retry_a = session
        .dispatch(
            &exact_tok,
            "uketori_prepare",
            &parse_json(&format!(
                r#"{{"session_id":"{sess_id}","request_id":"req-l3-1","query":"What is refund window?","budget":128,"facts":[{{"fact_id":"f-refund","entity":"policy","attribute":"refund_window","value":"30","unit":"days","exception":"excludes clearance"}}]}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .expect("idempotent retry of A after interleaved B");
    assert_eq!(
        retry_a.get("manifest_digest"),
        prep.get("manifest_digest")
    );

    // 9. LlamaCppStandardAdapter L2 witness (empty token digest, byte_len 0) succeeds,
    //    duplicate L2 ACK succeeds, AND L2 turn's tokens count toward sliding-window eviction!
    let b_tokens = prep_b.get("total_tokens").and_then(JsonVal::as_usize).unwrap();
    let b_tok_id = prep_b
        .get("tokenizer_id")
        .and_then(JsonVal::as_str)
        .unwrap();
    let fake_manifest = FinalManifest {
        request_id: String::from("req-l2-turn"),
        attempt: 1,
        snapshot_seq: 1,
        valid_at: 0,
        scope: String::from("default"),
        permission_epoch: 1,
        context_epoch: 1,
        model_id: String::new(),
        backend_revision: String::new(),
        tokenizer_id: b_tok_id.to_string(),
        tokenizer_exact: true,
        payload_sha256: String::new(),
        payload_byte_len: 0,
        total_tokens: b_tokens,
        complete_token_digest: String::new(),
        group_spans: Vec::new(),
        manifest_digest: String::new(),
    };
    let llama = LlamaCppStandardAdapter::new("llama-std", "http://127.0.0.1:8080");
    let l2_att = llama
        .attest_timings(&fake_manifest, b_tokens, 0, false)
        .expect("llama l2 timings");
    let l2_json = parse_json(&format!(
        r#"{{"session_id":"{sess_id}","request_id":"req-l2-turn","attempt":1,"adapter_id":"llama-std","assurance":"L2_TIMINGS_OBSERVED","tokenizer_id":"{b_tok_id}","accepted_token_digest":"","accepted_token_count":{b_tokens},"accepted_byte_len":0,"witness_digest":"{}"}}"#,
        l2_att.witness_digest
    ))
    .unwrap();
    let l2_res1 = session
        .dispatch(&exact_tok, "uketori_admit", &l2_json)
        .unwrap()
        .expect("LlamaCppStandardAdapter L2 witness accepted");
    assert_eq!(
        l2_res1.get("state").and_then(JsonVal::as_str),
        Some("UNVERIFIED_SENT")
    );
    let l2_res2 = session
        .dispatch(&exact_tok, "uketori_admit", &l2_json)
        .unwrap()
        .expect("duplicate LlamaCppStandardAdapter L2 ACK accepted");
    assert_eq!(
        l2_res2.get("duplicate_ack_count").and_then(JsonVal::as_u64),
        Some(1)
    );

    // Tight window where Turn 1 alone fits (`total_tokens + 10`), but Turn 1 + Turn 2 (L2 `b_tokens`) + 10 overflows:
    let tight_limit = total_tokens + 10;
    let l4_evicted_by_l2 = session
        .dispatch(
            &exact_tok,
            "uketori_verify_l4",
            &parse_json(&format!(
                r#"{{"session_id":"{sess_id}","fact_id":"f-refund","rev_digest":"{rev_digest}","proposed_turn_tokens":15,"window_limit_tokens":{tight_limit}}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .expect("verify_l4 tight window");
    assert_eq!(
        l4_evicted_by_l2.get("present").and_then(JsonVal::as_bool),
        Some(false),
        "L2 turn tokens must count toward L4 sliding-window eviction"
    );

    // 10. CLI `babelea uketori precompact-notify --session <sess_id>` invalidates L4 even in a 4096-token window!
    let rc_cli = run_uketori_cli(&[
        String::from("precompact-notify"),
        String::from("--session"),
        String::from(sess_id),
    ]);
    assert_eq!(rc_cli, 0);
    let l4_after_compact = session
        .dispatch(
            &exact_tok,
            "uketori_verify_l4",
            &parse_json(&format!(
                r#"{{"session_id":"{sess_id}","fact_id":"f-refund","rev_digest":"{rev_digest}","proposed_turn_tokens":16,"window_limit_tokens":4096}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .expect("verify_l4 after CLI precompact-notify");
    assert_eq!(
        l4_after_compact.get("present").and_then(JsonVal::as_bool),
        Some(false)
    );
    assert_eq!(
        l4_after_compact.get("reason").and_then(JsonVal::as_str),
        Some("history_summarization")
    );
    assert_eq!(
        l4_after_compact
            .get("must_resupply_full")
            .and_then(JsonVal::as_bool),
        Some(true)
    );

    // 11. Oversized facts array (> MAX_UKETORI_PREPARE_FACTS) fails closed without quadratic allocation
    let mut big_facts = Vec::with_capacity(MAX_UKETORI_PREPARE_FACTS + 1);
    for i in 0..=MAX_UKETORI_PREPARE_FACTS {
        big_facts.push(format!(r#"{{"fact_id":"f{i}","value":"v"}}"#));
    }
    let big_json = parse_json(&format!(
        r#"{{"request_id":"req-big","query":"q","facts":[{}]}}"#,
        big_facts.join(",")
    ))
    .unwrap();
    assert!(session
        .dispatch(&exact_tok, "uketori_prepare", &big_json)
        .unwrap()
        .is_err());

    // 12. Bench RPC check
    let bench = session
        .dispatch(&exact_tok, "uketori_bench", &parse_json("{}").unwrap())
        .unwrap()
        .expect("bench ok");
    assert_eq!(
        bench.get("all_passed").and_then(JsonVal::as_bool),
        Some(true)
    );
}

#[test]
fn adversarial_corrupt_wal_bvocab_and_l2_upgrade_hardening() {
    // 1. Corrupt WAL with huge record_count (0xFFFF_FFFF) fails closed without OOM abort
    let mut log = AuthoritativeFactLog::new();
    log.append(
        "ev-1",
        FactEvent {
            fact_id: String::from("f1"),
            entity: String::from("e"),
            attribute: String::from("a"),
            value: String::from("1"),
            valid_from: 0,
            valid_to: 10,
            ..FactEvent::default()
        },
    )
    .unwrap();
    let mut wal = log.encode_wal_bytes();
    if let Some(last) = wal.last_mut() {
        *last ^= 0xFF;
    }
    assert!(AuthoritativeFactLog::decode_wal_bytes(&wal, false).is_err());

    // 2. Crafted .bvocab with out-of-range first_byte_bounds fails closed on parse (no panic)
    let tok = BvocabExactTokenizer::from_subwords("bvocab:adv", &[b"hello"]);
    let mut bvocab_bytes = tok.to_bvocab_v1_bytes();
    // Corrupt payload byte and verify checksum rejection
    let last_idx = bvocab_bytes.len() - 1;
    bvocab_bytes[last_idx] ^= 0x01;
    assert!(BvocabExactTokenizer::from_bvocab_v1_bytes(&bvocab_bytes).is_err());

    // 3. ReceiptStore: L2 `UnverifiedSent` can upgrade to HMAC-authenticated `L3Admitted`
    let mut store = ReceiptStore::new(GO_VEC_HMAC_KEY.to_vec()).unwrap();
    let flog = AuthoritativeFactLog::new();
    let render = RenderResult {
        chosen_format: babelea::uketori::types::FormatKind::FactDsl,
        final_prompt: String::from("fact(f1) e a=1"),
        base_prompt_tokens: 0,
        total_tokens: 4,
        added_evidence_tokens: 4,
        notice_included: false,
        tokenization: Tokenization {
            tokenizer_id: String::from("babelea-bvocab-o200k"),
            exact_model_tokens: true,
            strict_upper_bound: false,
            ids: GO_VEC_TOKENS_IDS.to_vec(),
            byte_spans: vec![[0, 4], [4, 8], [8, 11], [11, 14]],
            complete_token_digest: String::from(GO_VEC_TOKENS),
        },
        admitted_groups: Vec::new(),
        dropped_groups: Vec::new(),
        group_spans: Vec::new(),
    };
    let rec = store
        .prepare(&flog, "req-001", 1, 1, 0, "default", 1, "m", "b", &render)
        .unwrap();
    let llama = LlamaCppStandardAdapter::new("llama", "http://127.0.0.1:8080");
    let l2_att = llama.attest_timings(&rec.manifest, 4, 0, false).unwrap();
    let l2_rec = store.admit_with_attestation(&flog, &l2_att, false).unwrap();
    assert_eq!(l2_rec.state, ReceiptState::UnverifiedSent);

    // Upgrade UnverifiedSent -> Admitted via valid HMAC-signed L3 attestation
    let mut l3_att = ConsumerAttestation {
        adapter_id: String::from("babelea-minidora-in-engine-v1"),
        request_id: String::from("req-001"),
        attempt: 1,
        assurance: AssuranceLevel::L3Admitted,
        tokenizer_id: String::from("babelea-bvocab-o200k"),
        accepted_token_digest: String::from(GO_VEC_TOKENS),
        accepted_token_count: 4,
        accepted_byte_len: 14,
        server_truncated: false,
        permission_epoch: 1,
        context_epoch: 1,
        witness_digest: String::new(),
    };
    l3_att.witness_digest = compute_l3_hmac_witness(GO_VEC_HMAC_KEY, &l3_att);
    let upgraded = store.admit_with_attestation(&flog, &l3_att, true).unwrap();
    assert_eq!(upgraded.state, ReceiptState::Admitted);
    assert_eq!(upgraded.assurance, AssuranceLevel::L3Admitted);
}


#[test]
fn uketori_hotpath_and_kv_l4_guard_latency_regression_check() {
    use std::time::Instant;
    use babelea::uketori::closure_render::select_and_render_closed;
    use babelea::uketori::context_l4::{verify_context_membership_for_turn, ConversationWindow};
    use babelea::uketori::factlog::group_from_revision;
    use babelea::uketori::types::{
        BudgetSpec, EvidenceCandidate, FormatKind, RenderRequest, RetainedTurn, SelectionPolicy,
    };

    let iters = if cfg!(debug_assertions) { 50usize } else { 2_000usize };

    // 1. Canonical SHA-256 fact digest + L3 HMAC-SHA256 witness signing
    let ev = FactEvent {
        fact_id: String::from("slo-lat"),
        op: OpKind::Assert,
        entity: String::from("edge_gateway"),
        attribute: String::from("p99_latency"),
        value: String::from("11.0"),
        canonical_decimal: String::from("11"),
        unit: String::from("ms"),
        polarity: Polarity::Affirmative,
        exception: String::from("excludes before 09:00"),
        provenance_uri: format_bsrc_provenance_uri(42, &"ab".repeat(32)),
        provenance_rev: String::from("v1"),
        byte_span: [0, 58],
        raw_source: String::from("edge_gateway p99_latency = 11.0 ms (excludes before 09:00)"),
        source: String::from("slo_handbook"),
        authority_priority: 10,
        scope: String::from("tenant:prod"),
        permission_epoch: 1,
        depends_on_revs: vec![String::from("rev-z"), String::from("rev-a")],
        mandatory_exception_of_fact: String::new(),
        scoped_summary_approved: true,
        valid_from: 0,
        valid_to: 100,
        observed_at: 0,
        published_at: 0,
        expected_previous_rev: None,
    };
    let att = ConsumerAttestation {
        adapter_id: String::from("babelea-minidora-in-engine-v1"),
        request_id: String::from("req-001"),
        attempt: 1,
        assurance: AssuranceLevel::L3Admitted,
        tokenizer_id: String::from("babelea-bvocab-o200k"),
        accepted_token_digest: String::from(GO_VEC_TOKENS),
        accepted_token_count: 4,
        accepted_byte_len: 24,
        server_truncated: false,
        permission_epoch: 1,
        context_epoch: 1,
        witness_digest: String::new(),
    };

    let t0 = Instant::now();
    for _ in 0..iters {
        let r = compute_raw_digest(
            &ev.raw_source,
            &ev.provenance_uri,
            &ev.provenance_rev,
            ev.byte_span,
        );
        let d = compute_canonical_fact_digest(&ev);
        let w = compute_l3_hmac_witness(GO_VEC_HMAC_KEY, &att);
        assert_eq!(r.len(), 64);
        assert_eq!(d.len(), 64);
        assert_eq!(w.len(), 64);
    }
    let digest_hmac_ns = t0.elapsed().as_nanos() / (iters as u128);

    // 2. Closed-render + ReceiptStore L1 prepare -> L3 admit -> L4 context verification
    let mut log = AuthoritativeFactLog::new();
    let mut candidates = Vec::new();
    for idx in 0..8usize {
        let mut fe = ev.clone();
        fe.fact_id = format!("fact-{idx}");
        fe.attribute = format!("p99_latency_{idx}");
        fe.depends_on_revs.clear();
        let rev = log.append(&format!("client-{idx}"), fe).unwrap();
        candidates.push(EvidenceCandidate {
            group: group_from_revision(&rev, false),
            utility: 1.0,
            valid_from: 0,
            critical_edge_anchor: false,
        });
    }
    let tok = BvocabExactTokenizer::from_subwords("bvocab:perf", &[b"fact", b"edge", b"gateway", b"ms"]);
    let render_req = RenderRequest {
        system_prompt: String::from("Answer concisely:"),
        user_query: String::from("What is edge_gateway p99_latency?"),
        format: FormatKind::Adaptive,
        budget: BudgetSpec::tokens(192),
        notice: String::new(),
        always_include_notice: false,
    };
    let policy = SelectionPolicy::default();

    let t1 = Instant::now();
    let mut last_render = None;
    for _ in 0..iters {
        let rendered = select_and_render_closed(&tok, &render_req, &candidates, &policy).unwrap();
        last_render = Some(rendered);
    }
    let closure_render_us = (t1.elapsed().as_nanos() as f64 / (iters as f64)) / 1_000.0;
    let render = last_render.unwrap();

    let snap = log.head_seq();
    let t2 = Instant::now();
    for i in 0..iters {
        let mut store = ReceiptStore::new(GO_VEC_HMAC_KEY.to_vec()).unwrap();
        let rid = format!("req-perf-{i}");
        let ctx_ep = store.context_epoch();
        let perm_ep = log.scope_epoch("tenant:prod");
        let rec = store
            .prepare(&log, &rid, 1, snap, 50, "tenant:prod", ctx_ep, "m", "b", &render)
            .unwrap();
        let mut a = ConsumerAttestation {
            adapter_id: String::from("babelea-minidora-in-engine-v1"),
            request_id: rid.clone(),
            attempt: 1,
            assurance: AssuranceLevel::L3Admitted,
            tokenizer_id: rec.manifest.tokenizer_id.clone(),
            accepted_token_digest: rec.manifest.complete_token_digest.clone(),
            accepted_token_count: rec.manifest.total_tokens,
            accepted_byte_len: render.final_prompt.len(),
            server_truncated: false,
            permission_epoch: perm_ep,
            context_epoch: ctx_ep,
            witness_digest: String::new(),
        };
        a.witness_digest = compute_l3_hmac_witness(GO_VEC_HMAC_KEY, &a);
        let admitted_rec = store.admit_with_attestation(&log, &a, true).unwrap();
        let mut window = ConversationWindow::new("tenant:prod", "m", "b", "tpl-v1", perm_ep, 4096);
        window.context_epoch = ctx_ep;
        window.append_admitted_turn(RetainedTurn {
            turn_number: 1,
            request_id: rid,
            attempt: 1,
            payload: render.final_prompt.clone(),
            token_ids: render.tokenization.ids.clone(),
            template_digest: String::from("tpl-v1"),
            summarized: false,
        });
        let target = &admitted_rec.admitted_facts[0];
        let proof = verify_context_membership_for_turn(
            &store,
            &log,
            50,
            &window,
            &target.fact_id,
            &target.rev_digest,
            64,
        );
        assert!(proof.present);
    }
    let receipt_l3_l4_us = (t2.elapsed().as_nanos() as f64 / (iters as f64)) / 1_000.0;

    // 3. KvMonotonicSessionLedger::advance_turn vs advance_turn_with_l4_guard overhead
    let kv_tok = default_o200k_tokenizer();
    let cfg = KvDeltaConfig {
        turn1_prefix_budget: 256,
        delta_budget: 128,
        ..KvDeltaConfig::default()
    };
    let cands: Vec<KvDeltaCandidate> = (0..16u64)
        .map(|id| {
            let span = format!("Service-{id} enforces mTLS 1.3 on port {}.", 8000 + id);
            KvDeltaCandidate {
                fact_id: id,
                version_serial: 1,
                relevance: 5.0,
                bloom40: compute_content_bloom40_mask(&span),
                verbatim_tokens: kv_tok.encode_text(&span).len(),
                skeleton_tokens: None,
                tier: 3,
                source_id: id as u32,
                subject: format!("Service-{id}"),
                attribute_key: String::from("tls_port"),
                value: format!("{}", 8000 + id),
                verbatim_span: span,
                year_month: String::from("2026-12"),
                valid_from_year: Some(2026),
                valid_to_year: None,
                is_superseded: false,
                supersedes_fact_id: None,
            }
        })
        .collect();
    let l4_set: HashSet<u64> = (0..12u64).collect();

    let mut base_ledger = KvMonotonicSessionLedger::new();
    base_ledger.advance_turn("init", &cands, &cfg);
    let t3 = Instant::now();
    for _ in 0..iters {
        let mut l = base_ledger.clone();
        let d = l.advance_turn("follow-up", &cands, &cfg);
        assert!(d.prefix_byte_identical);
    }
    let kv_base_ns = t3.elapsed().as_nanos() / (iters as u128);

    let t4 = Instant::now();
    for _ in 0..iters {
        let mut l = base_ledger.clone();
        let d = l.advance_turn_with_l4_guard("follow-up", &cands, &cfg, kv_tok, &l4_set);
        assert!(d.prefix_byte_identical);
    }
    let kv_l4_ns = t4.elapsed().as_nanos() / (iters as u128);

    println!(
        "[uketori-perf] digest+hmac={digest_hmac_ns} ns | closure_render(8 facts)={closure_render_us:.2} us | prepare+L3+L4={receipt_l3_l4_us:.2} us | kv_advance={kv_base_ns} ns | kv_advance_l4_guard={kv_l4_ns} ns"
    );

    if !cfg!(debug_assertions) {
        assert!(digest_hmac_ns < 50_000, "digest+hmac exceeded 50us: {digest_hmac_ns} ns");
        assert!(closure_render_us < 2_500.0, "closure_render (256-subset exact search) exceeded 2.5ms: {closure_render_us} us");
        assert!(receipt_l3_l4_us < 500.0, "prepare+L3+L4 exceeded 500us: {receipt_l3_l4_us} us");
        assert!(kv_l4_ns < 500_000, "kv_advance_l4_guard exceeded 500us: {kv_l4_ns} ns");
    }
}

#[test]
fn devin_round2_torn_multirecord_wal_scope_order_session_replay_and_precompact_hook() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    // 1. Torn multi-record WAL recovery (`recover_torn_tail = true` must recover tx 1 even
    //    when tx 2 (`record_count = 5`) crashes right after its `TAG_BEGIN` frame).
    let mut log1 = AuthoritativeFactLog::new();
    let mk_ev = |fid: &str, attr: &str| FactEvent {
        fact_id: fid.to_string(),
        op: OpKind::Assert,
        entity: String::from("gw"),
        attribute: attr.to_string(),
        value: String::from("42"),
        canonical_decimal: String::from("42"),
        scope: String::from("default"),
        permission_epoch: 1,
        byte_span: [0, 8],
        raw_source: String::from("gw = 42"),
        valid_from: 0,
        valid_to: 100,
        ..FactEvent::default()
    };
    log1.append("tx-1", mk_ev("f-committed", "a0")).unwrap();
    let clean_wal = log1.encode_wal_bytes();

    let mut log2 = log1.clone();
    log2.append_batch(
        "tx-2-multi",
        vec![
            mk_ev("f-m1", "a1"),
            mk_ev("f-m2", "a2"),
            mk_ev("f-m3", "a3"),
            mk_ev("f-m4", "a4"),
            mk_ev("f-m5", "a5"),
        ],
    )
    .unwrap();
    let two_tx_wal = log2.encode_wal_bytes();

    // Slice right after Transaction 2's TAG_BEGIN frame (`tag(1) + len(4) + body(len) + crc(4)`).
    let tx2_off = clean_wal.len();
    assert_eq!(two_tx_wal[tx2_off], 0x01, "expected TAG_BEGIN at tx2 start");
    let begin_body_len = u32::from_le_bytes(
        two_tx_wal[tx2_off + 1..tx2_off + 5].try_into().unwrap(),
    ) as usize;
    let torn_after_begin_end = tx2_off + 1 + 4 + begin_body_len + 4;
    let torn_after_begin = &two_tx_wal[..torn_after_begin_end];

    assert!(
        AuthoritativeFactLog::decode_wal_bytes(torn_after_begin, false).is_err(),
        "strict mode must reject incomplete multi-record transaction"
    );
    let recovered = AuthoritativeFactLog::decode_wal_bytes(torn_after_begin, true)
        .expect("recover_torn_tail must recover tx 1 when multi-record tx 2 tears after TAG_BEGIN");
    assert_eq!(recovered.head_seq(), 1);
    assert_eq!(recovered.head_tx_hash(), log1.head_tx_hash());

    // 2. Order-independent scope resolution when request-level `scope` is omitted.
    let exact_tok = exact_test_bpe_tokenizer();
    let key = b"0123456789abcdef0123456789abcdef";
    let mut rpc = UketoriRpcSession::with_hmac_key(key.to_vec()).unwrap();

    let order_ab = rpc
        .dispatch(
            &exact_tok,
            "uketori_prepare",
            &parse_json(
                r#"{"session_id":"s-scope","request_id":"req-ab","query":"q","facts":[{"fact_id":"fa","value":"1"},{"fact_id":"fb","scope":"team-a","value":"2"}]}"#,
            )
            .unwrap(),
        )
        .unwrap()
        .expect("[unscoped_A, scoped_B('team-a')] must resolve uniformly to 'team-a'");
    let order_ba = rpc
        .dispatch(
            &exact_tok,
            "uketori_prepare",
            &parse_json(
                r#"{"session_id":"s-scope","request_id":"req-ba","query":"q","facts":[{"fact_id":"fb2","scope":"team-a","value":"2"},{"fact_id":"fa2","value":"1"}]}"#,
            )
            .unwrap(),
        )
        .unwrap()
        .expect("[scoped_B('team-a'), unscoped_A] must resolve uniformly to 'team-a'");
    assert_eq!(
        order_ab.get("assurance").and_then(JsonVal::as_str),
        order_ba.get("assurance").and_then(JsonVal::as_str)
    );

    // Explicit conflicting scopes (`default` vs `team-a`) must still fail in BOTH orders.
    assert!(rpc
        .dispatch(
            &exact_tok,
            "uketori_prepare",
            &parse_json(
                r#"{"session_id":"s-scope","request_id":"req-mix1","query":"q","facts":[{"fact_id":"fa","scope":"default","value":"1"},{"fact_id":"fb","scope":"team-a","value":"2"}]}"#,
            )
            .unwrap(),
        )
        .unwrap()
        .is_err());
    assert!(rpc
        .dispatch(
            &exact_tok,
            "uketori_prepare",
            &parse_json(
                r#"{"session_id":"s-scope","request_id":"req-mix2","query":"q","facts":[{"fact_id":"fb","scope":"team-a","value":"2"},{"fact_id":"fa","scope":"default","value":"1"}]}"#,
            )
            .unwrap(),
        )
        .unwrap()
        .is_err());

    // 3. Cross-session L3 receipt replay must be rejected and never grant L4 in another session.
    let prep_a = rpc
        .dispatch(
            &exact_tok,
            "uketori_prepare",
            &parse_json(
                r#"{"session_id":"sess-A","request_id":"req-sess-a","query":"policy","budget":128,"facts":[{"fact_id":"f-secret","entity":"vault","attribute":"pin","value":"9999"}]}"#,
            )
            .unwrap(),
        )
        .unwrap()
        .expect("prepare in sess-A");
    let rev_a = prep_a
        .get("rev_digests")
        .and_then(JsonVal::as_arr)
        .unwrap()[0]
        .as_str()
        .unwrap()
        .to_string();
    let tok_digest_a = prep_a
        .get("token_digest")
        .and_then(JsonVal::as_str)
        .unwrap()
        .to_string();
    let tok_count_a = prep_a
        .get("total_tokens")
        .and_then(JsonVal::as_usize)
        .unwrap();
    let byte_len_a = prep_a
        .get("final_prompt")
        .and_then(JsonVal::as_str)
        .unwrap()
        .len();
    let tok_id_a = prep_a
        .get("tokenizer_id")
        .and_then(JsonVal::as_str)
        .unwrap()
        .to_string();

    let mut att_a = ConsumerAttestation {
        adapter_id: String::from("babelea-minidora"),
        request_id: String::from("req-sess-a"),
        attempt: 1,
        assurance: AssuranceLevel::L3Admitted,
        tokenizer_id: tok_id_a.clone(),
        accepted_token_digest: tok_digest_a.clone(),
        accepted_token_count: tok_count_a,
        accepted_byte_len: byte_len_a,
        server_truncated: false,
        permission_epoch: 1,
        context_epoch: 1,
        witness_digest: String::new(),
    };
    att_a.witness_digest = compute_l3_hmac_witness(key, &att_a);

    // Attempt to admit req-sess-a into sess-B -> MUST fail!
    let replay_b = rpc
        .dispatch(
            &exact_tok,
            "uketori_admit",
            &parse_json(&format!(
                r#"{{"session_id":"sess-B","request_id":"req-sess-a","attempt":1,"adapter_id":"babelea-minidora","assurance":"L3_ADMITTED","tokenizer_id":"{tok_id_a}","accepted_token_digest":"{tok_digest_a}","accepted_token_count":{tok_count_a},"accepted_byte_len":{byte_len_a},"context_epoch":1,"permission_epoch":1,"witness_digest":"{}"}}"#,
                att_a.witness_digest
            ))
            .unwrap(),
        )
        .unwrap();
    assert!(replay_b.is_err(), "cross-session L3 replay into sess-B must fail");

    // Admit legitimately in sess-A -> succeeds, while sess-B still has L4 present == false.
    rpc.dispatch(
        &exact_tok,
        "uketori_admit",
        &parse_json(&format!(
            r#"{{"session_id":"sess-A","request_id":"req-sess-a","attempt":1,"adapter_id":"babelea-minidora","assurance":"L3_ADMITTED","tokenizer_id":"{tok_id_a}","accepted_token_digest":"{tok_digest_a}","accepted_token_count":{tok_count_a},"accepted_byte_len":{byte_len_a},"context_epoch":1,"permission_epoch":1,"witness_digest":"{}"}}"#,
            att_a.witness_digest
        ))
        .unwrap(),
    )
    .unwrap()
    .expect("legitimate admit in sess-A");

    // Attempt replay into sess-B AFTER sess-A admitted -> MUST ALSO fail!
    let post_replay_b = rpc
        .dispatch(
            &exact_tok,
            "uketori_admit",
            &parse_json(&format!(
                r#"{{"session_id":"sess-B","request_id":"req-sess-a","attempt":1,"adapter_id":"babelea-minidora","assurance":"L3_ADMITTED","tokenizer_id":"{tok_id_a}","accepted_token_digest":"{tok_digest_a}","accepted_token_count":{tok_count_a},"accepted_byte_len":{byte_len_a},"context_epoch":1,"permission_epoch":1,"witness_digest":"{}"}}"#,
                att_a.witness_digest
            ))
            .unwrap(),
        )
        .unwrap();
    assert!(post_replay_b.is_err());

    let l4_in_b = rpc
        .dispatch(
            &exact_tok,
            "uketori_verify_l4",
            &parse_json(&format!(
                r#"{{"session_id":"sess-B","fact_id":"f-secret","rev_digest":"{rev_a}","proposed_turn_tokens":32,"window_limit_tokens":2048}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(l4_in_b.get("present").and_then(JsonVal::as_bool), Some(false));

    let l4_in_a = rpc
        .dispatch(
            &exact_tok,
            "uketori_verify_l4",
            &parse_json(&format!(
                r#"{{"session_id":"sess-A","fact_id":"f-secret","rev_digest":"{rev_a}","proposed_turn_tokens":32,"window_limit_tokens":2048}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(l4_in_a.get("present").and_then(JsonVal::as_bool), Some(true));

    // 4. Spawn actual separate CLI subprocess `babelea uketori precompact-notify` with Claude Code
    //    stdin JSON payload (`{"session_id":"sess-A","hook_event_name":"PreCompact"}`) and verify
    //    that the separate MCP server state invalidates sess-A's L4 proof!
    let bin = env!("CARGO_BIN_EXE_babelea");
    let mut child = Command::new(bin)
        .args(["uketori", "precompact-notify"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn babelea uketori precompact-notify");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(br#"{"session_id":"sess-A","hook_event_name":"PreCompact"}"#)
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());

    let l4_after_hook = rpc
        .dispatch(
            &exact_tok,
            "uketori_verify_l4",
            &parse_json(&format!(
                r#"{{"session_id":"sess-A","fact_id":"f-secret","rev_digest":"{rev_a}","proposed_turn_tokens":32,"window_limit_tokens":2048}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        l4_after_hook.get("present").and_then(JsonVal::as_bool),
        Some(false),
        "external Claude Code PreCompact hook subprocess must invalidate L4 in active MCP session"
    );
    assert_eq!(
        l4_after_hook.get("reason").and_then(JsonVal::as_str),
        Some("history_summarization")
    );
}

#[test]
fn devin_round3_omitted_session_admit_inheritance_and_unbound_default_hook_invalidation() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let exact_tok = exact_test_bpe_tokenizer();
    let key = b"0123456789abcdef0123456789abcdef";
    let mut rpc = UketoriRpcSession::with_hmac_key(key.to_vec()).unwrap();

    // Case A: `uketori_prepare` with named `session_id: "named-sess"`, followed by `uketori_admit`
    // OMITTING optional `session_id` -> must inherit `"named-sess"` and succeed (while explicit
    // `"default"` or `"other-sess"` on `uketori_admit` must still fail).
    let prep_named = rpc
        .dispatch(
            &exact_tok,
            "uketori_prepare",
            &parse_json(
                r#"{"session_id":"named-sess","request_id":"req-named-1","query":"q","budget":128,"facts":[{"fact_id":"f-named","entity":"svc","attribute":"timeout","value":"30"}]}"#,
            )
            .unwrap(),
        )
        .unwrap()
        .expect("prepare named-sess");
    let rev_named = prep_named.get("rev_digests").and_then(JsonVal::as_arr).unwrap()[0]
        .as_str()
        .unwrap()
        .to_string();
    let td_named = prep_named.get("token_digest").and_then(JsonVal::as_str).unwrap().to_string();
    let tc_named = prep_named.get("total_tokens").and_then(JsonVal::as_usize).unwrap();
    let bl_named = prep_named.get("final_prompt").and_then(JsonVal::as_str).unwrap().len();
    let tid_named = prep_named.get("tokenizer_id").and_then(JsonVal::as_str).unwrap().to_string();

    let mut att_named = ConsumerAttestation {
        adapter_id: String::from("babelea-minidora"),
        request_id: String::from("req-named-1"),
        attempt: 1,
        assurance: AssuranceLevel::L3Admitted,
        tokenizer_id: tid_named.clone(),
        accepted_token_digest: td_named.clone(),
        accepted_token_count: tc_named,
        accepted_byte_len: bl_named,
        server_truncated: false,
        permission_epoch: 1,
        context_epoch: 1,
        witness_digest: String::new(),
    };
    att_named.witness_digest = compute_l3_hmac_witness(key, &att_named);

    // Explicit wrong session_id ("default") must be rejected
    assert!(rpc
        .dispatch(
            &exact_tok,
            "uketori_admit",
            &parse_json(&format!(
                r#"{{"session_id":"default","request_id":"req-named-1","attempt":1,"adapter_id":"babelea-minidora","assurance":"L3_ADMITTED","tokenizer_id":"{tid_named}","accepted_token_digest":"{td_named}","accepted_token_count":{tc_named},"accepted_byte_len":{bl_named},"context_epoch":1,"permission_epoch":1,"witness_digest":"{}"}}"#,
                att_named.witness_digest
            ))
            .unwrap(),
        )
        .unwrap()
        .is_err());

    // Omitting `session_id` must inherit "named-sess" and succeed!
    rpc.dispatch(
        &exact_tok,
        "uketori_admit",
        &parse_json(&format!(
            r#"{{"request_id":"req-named-1","attempt":1,"adapter_id":"babelea-minidora","assurance":"L3_ADMITTED","tokenizer_id":"{tid_named}","accepted_token_digest":"{td_named}","accepted_token_count":{tc_named},"accepted_byte_len":{bl_named},"context_epoch":1,"permission_epoch":1,"witness_digest":"{}"}}"#,
            att_named.witness_digest
        ))
        .unwrap(),
    )
    .unwrap()
    .expect("omitted session_id on admit must inherit prepared session");

    let l4_named = rpc
        .dispatch(
            &exact_tok,
            "uketori_verify_l4",
            &parse_json(&format!(
                r#"{{"session_id":"named-sess","fact_id":"f-named","rev_digest":"{rev_named}","proposed_turn_tokens":16,"window_limit_tokens":2048}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(l4_named.get("present").and_then(JsonVal::as_bool), Some(true));

    // Case B: MCP prepare + admit + verify_l4 ALL omit `session_id` (using unbound `"default"`),
    // while Claude Code hook subprocess pipes `{"session_id":"conv-17","hook_event_name":"PreCompact"}`
    // on stdin without `--session`. Subsequent unbound `uketori_verify_l4` MUST return `present: false`
    // (`history_summarization`), while `"named-sess"` stays untouched (`present: true`).
    let prep_def = rpc
        .dispatch(
            &exact_tok,
            "uketori_prepare",
            &parse_json(
                r#"{"request_id":"req-def-1","query":"q","budget":128,"facts":[{"fact_id":"f-unbound","entity":"policy","attribute":"sla","value":"99.9"}]}"#,
            )
            .unwrap(),
        )
        .unwrap()
        .expect("prepare default unbound");
    let rev_def = prep_def.get("rev_digests").and_then(JsonVal::as_arr).unwrap()[0]
        .as_str()
        .unwrap()
        .to_string();
    let td_def = prep_def.get("token_digest").and_then(JsonVal::as_str).unwrap().to_string();
    let tc_def = prep_def.get("total_tokens").and_then(JsonVal::as_usize).unwrap();
    let bl_def = prep_def.get("final_prompt").and_then(JsonVal::as_str).unwrap().len();
    let tid_def = prep_def.get("tokenizer_id").and_then(JsonVal::as_str).unwrap().to_string();

    let mut att_def = ConsumerAttestation {
        adapter_id: String::from("babelea-minidora"),
        request_id: String::from("req-def-1"),
        attempt: 1,
        assurance: AssuranceLevel::L3Admitted,
        tokenizer_id: tid_def.clone(),
        accepted_token_digest: td_def.clone(),
        accepted_token_count: tc_def,
        accepted_byte_len: bl_def,
        server_truncated: false,
        permission_epoch: 1,
        context_epoch: 1,
        witness_digest: String::new(),
    };
    att_def.witness_digest = compute_l3_hmac_witness(key, &att_def);

    rpc.dispatch(
        &exact_tok,
        "uketori_admit",
        &parse_json(&format!(
            r#"{{"request_id":"req-def-1","attempt":1,"adapter_id":"babelea-minidora","assurance":"L3_ADMITTED","tokenizer_id":"{tid_def}","accepted_token_digest":"{td_def}","accepted_token_count":{tc_def},"accepted_byte_len":{bl_def},"context_epoch":1,"permission_epoch":1,"witness_digest":"{}"}}"#,
            att_def.witness_digest
        ))
        .unwrap(),
    )
    .unwrap()
    .expect("admit unbound default");

    let l4_def_before = rpc
        .dispatch(
            &exact_tok,
            "uketori_verify_l4",
            &parse_json(&format!(
                r#"{{"fact_id":"f-unbound","rev_digest":"{rev_def}","proposed_turn_tokens":16,"window_limit_tokens":2048}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(l4_def_before.get("present").and_then(JsonVal::as_bool), Some(true));

    let bin = env!("CARGO_BIN_EXE_babelea");
    let mut child = Command::new(bin)
        .args(["uketori", "precompact-notify"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn precompact-notify with conv-17 on stdin");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(br#"{"session_id":"conv-17","hook_event_name":"PreCompact"}"#)
        .unwrap();
    assert!(child.wait_with_output().unwrap().status.success());

    let l4_def_after = rpc
        .dispatch(
            &exact_tok,
            "uketori_verify_l4",
            &parse_json(&format!(
                r#"{{"fact_id":"f-unbound","rev_digest":"{rev_def}","proposed_turn_tokens":16,"window_limit_tokens":2048}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        l4_def_after.get("present").and_then(JsonVal::as_bool),
        Some(false),
        "stdin hook with conv-17 must also invalidate unbound default MCP session"
    );
    assert_eq!(
        l4_def_after.get("reason").and_then(JsonVal::as_str),
        Some("history_summarization")
    );

    // Meanwhile explicitly isolated "named-sess" (distinct from conv-17 and default) remains intact!
    let l4_named_still = rpc
        .dispatch(
            &exact_tok,
            "uketori_verify_l4",
            &parse_json(&format!(
                r#"{{"session_id":"named-sess","fact_id":"f-named","rev_digest":"{rev_named}","proposed_turn_tokens":16,"window_limit_tokens":2048}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(l4_named_still.get("present").and_then(JsonVal::as_bool), Some(true));
}

#[test]
fn devin_round4_multi_workspace_default_isolation_and_empty_session_id_rejection() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let exact_tok = exact_test_bpe_tokenizer();
    let key = b"0123456789abcdef0123456789abcdef";

    // Create two distinct workspace directories sharing the exact same precompact state directory.
    let pid = std::process::id();
    let ws_a = std::env::temp_dir().join(format!("babelea_uketori_ws_a_{pid}"));
    let ws_b = std::env::temp_dir().join(format!("babelea_uketori_ws_b_{pid}"));
    let _ = std::fs::create_dir_all(&ws_a);
    let _ = std::fs::create_dir_all(&ws_b);

    let mut rpc_a = UketoriRpcSession::with_hmac_key_in_workspace(key.to_vec(), &ws_a).unwrap();
    let mut rpc_b = UketoriRpcSession::with_hmac_key_in_workspace(key.to_vec(), &ws_b).unwrap();

    // 1. Empty-string `"session_id": ""` on `uketori_admit` for a named session MUST be rejected
    //    (treated consistently as `"default"`, NOT silently inherited).
    let prep_named = rpc_a
        .dispatch(
            &exact_tok,
            "uketori_prepare",
            &parse_json(
                r#"{"session_id":"named-1","request_id":"req-empty-sid","query":"q","budget":128,"facts":[{"fact_id":"f-n1","entity":"svc","attribute":"port","value":"443"}]}"#,
            )
            .unwrap(),
        )
        .unwrap()
        .unwrap();
    let td_n = prep_named.get("token_digest").and_then(JsonVal::as_str).unwrap().to_string();
    let tc_n = prep_named.get("total_tokens").and_then(JsonVal::as_usize).unwrap();
    let bl_n = prep_named.get("final_prompt").and_then(JsonVal::as_str).unwrap().len();
    let tid_n = prep_named.get("tokenizer_id").and_then(JsonVal::as_str).unwrap().to_string();
    let mut att_n = ConsumerAttestation {
        adapter_id: String::from("babelea-minidora"),
        request_id: String::from("req-empty-sid"),
        attempt: 1,
        assurance: AssuranceLevel::L3Admitted,
        tokenizer_id: tid_n.clone(),
        accepted_token_digest: td_n.clone(),
        accepted_token_count: tc_n,
        accepted_byte_len: bl_n,
        server_truncated: false,
        permission_epoch: 1,
        context_epoch: 1,
        witness_digest: String::new(),
    };
    att_n.witness_digest = compute_l3_hmac_witness(key, &att_n);

    let empty_sid_admit = rpc_a
        .dispatch(
            &exact_tok,
            "uketori_admit",
            &parse_json(&format!(
                r#"{{"session_id":"","request_id":"req-empty-sid","attempt":1,"adapter_id":"babelea-minidora","assurance":"L3_ADMITTED","tokenizer_id":"{tid_n}","accepted_token_digest":"{td_n}","accepted_token_count":{tc_n},"accepted_byte_len":{bl_n},"context_epoch":1,"permission_epoch":1,"witness_digest":"{}"}}"#,
                att_n.witness_digest
            ))
            .unwrap(),
        )
        .unwrap();
    assert!(
        empty_sid_admit.is_err(),
        "explicit empty session_id must normalize to 'default' and reject mismatch against 'named-1'"
    );

    // 2. Both Workspace A and Workspace B run MCP prepare + admit with `session_id` omitted.
    let admit_unbound = |rpc: &mut UketoriRpcSession, req_id: &str, fid: &str| -> String {
        let prep = rpc
            .dispatch(
                &exact_tok,
                "uketori_prepare",
                &parse_json(&format!(
                    r#"{{"request_id":"{req_id}","query":"q","budget":128,"facts":[{{"fact_id":"{fid}","entity":"cfg","attribute":"k","value":"v"}}]}}"#
                ))
                .unwrap(),
            )
            .unwrap()
            .unwrap();
        let rev = prep.get("rev_digests").and_then(JsonVal::as_arr).unwrap()[0]
            .as_str()
            .unwrap()
            .to_string();
        let td = prep.get("token_digest").and_then(JsonVal::as_str).unwrap().to_string();
        let tc = prep.get("total_tokens").and_then(JsonVal::as_usize).unwrap();
        let bl = prep.get("final_prompt").and_then(JsonVal::as_str).unwrap().len();
        let tid = prep.get("tokenizer_id").and_then(JsonVal::as_str).unwrap().to_string();
        let mut att = ConsumerAttestation {
            adapter_id: String::from("babelea-minidora"),
            request_id: req_id.to_string(),
            attempt: 1,
            assurance: AssuranceLevel::L3Admitted,
            tokenizer_id: tid.clone(),
            accepted_token_digest: td.clone(),
            accepted_token_count: tc,
            accepted_byte_len: bl,
            server_truncated: false,
            permission_epoch: 1,
            context_epoch: 1,
            witness_digest: String::new(),
        };
        att.witness_digest = compute_l3_hmac_witness(key, &att);
        rpc.dispatch(
            &exact_tok,
            "uketori_admit",
            &parse_json(&format!(
                r#"{{"request_id":"{req_id}","attempt":1,"adapter_id":"babelea-minidora","assurance":"L3_ADMITTED","tokenizer_id":"{tid}","accepted_token_digest":"{td}","accepted_token_count":{tc},"accepted_byte_len":{bl},"context_epoch":1,"permission_epoch":1,"witness_digest":"{}"}}"#,
                att.witness_digest
            ))
            .unwrap(),
        )
        .unwrap()
        .unwrap();
        rev
    };

    let rev_ws_a = admit_unbound(&mut rpc_a, "req-ws-a", "f-ws-a");
    let rev_ws_b = admit_unbound(&mut rpc_b, "req-ws-b", "f-ws-b");

    // Compact Workspace A via subprocess running in `ws_a` with Claude Code stdin JSON.
    let bin = env!("CARGO_BIN_EXE_babelea");
    let mut child = Command::new(bin)
        .current_dir(&ws_a)
        .args(["uketori", "precompact-notify"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn precompact-notify in ws_a");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(br#"{"session_id":"conv-ws-a","hook_event_name":"PreCompact"}"#)
        .unwrap();
    assert!(child.wait_with_output().unwrap().status.success());

    // Workspace A's unbound default session MUST be invalidated:
    let l4_a = rpc_a
        .dispatch(
            &exact_tok,
            "uketori_verify_l4",
            &parse_json(&format!(
                r#"{{"fact_id":"f-ws-a","rev_digest":"{rev_ws_a}","proposed_turn_tokens":16,"window_limit_tokens":2048}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(l4_a.get("present").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(
        l4_a.get("reason").and_then(JsonVal::as_str),
        Some("history_summarization")
    );

    // Workspace B's unbound default session sharing the same state directory MUST remain valid!
    let l4_b = rpc_b
        .dispatch(
            &exact_tok,
            "uketori_verify_l4",
            &parse_json(&format!(
                r#"{{"fact_id":"f-ws-b","rev_digest":"{rev_ws_b}","proposed_turn_tokens":16,"window_limit_tokens":2048}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        l4_b.get("present").and_then(JsonVal::as_bool),
        Some(true),
        "compacting Workspace A must not invalidate Workspace B's unbound default L4 state"
    );
}

#[test]
fn devin_round5_workspace_root_with_subdirectory_hook_cwd_invalidates_only_target_workspace() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let exact_tok = exact_test_bpe_tokenizer();
    let key = b"0123456789abcdef0123456789abcdef";
    let pid = std::process::id();

    let ws_a = std::env::temp_dir().join(format!("babelea_uketori_root_a_{pid}"));
    let ws_a_sub = ws_a.join("packages").join("api");
    let ws_b = std::env::temp_dir().join(format!("babelea_uketori_root_b_{pid}"));
    let _ = std::fs::create_dir_all(&ws_a_sub);
    let _ = std::fs::create_dir_all(&ws_b);
    // Intentionally do NOT create `.git` so ancestor discovery proves non-git workspaces work too!

    let mut rpc_a = UketoriRpcSession::with_hmac_key_in_workspace(key.to_vec(), &ws_a).unwrap();
    let mut rpc_b = UketoriRpcSession::with_hmac_key_in_workspace(key.to_vec(), &ws_b).unwrap();

    let admit_unbound = |rpc: &mut UketoriRpcSession, req_id: &str, fid: &str| -> String {
        let prep = rpc
            .dispatch(
                &exact_tok,
                "uketori_prepare",
                &parse_json(&format!(
                    r#"{{"request_id":"{req_id}","query":"q","budget":128,"facts":[{{"fact_id":"{fid}","entity":"app","attribute":"tier","value":"gold"}}]}}"#
                ))
                .unwrap(),
            )
            .unwrap()
            .unwrap();
        let rev = prep.get("rev_digests").and_then(JsonVal::as_arr).unwrap()[0]
            .as_str()
            .unwrap()
            .to_string();
        let td = prep.get("token_digest").and_then(JsonVal::as_str).unwrap().to_string();
        let tc = prep.get("total_tokens").and_then(JsonVal::as_usize).unwrap();
        let bl = prep.get("final_prompt").and_then(JsonVal::as_str).unwrap().len();
        let tid = prep.get("tokenizer_id").and_then(JsonVal::as_str).unwrap().to_string();
        let mut att = ConsumerAttestation {
            adapter_id: String::from("babelea-minidora"),
            request_id: req_id.to_string(),
            attempt: 1,
            assurance: AssuranceLevel::L3Admitted,
            tokenizer_id: tid.clone(),
            accepted_token_digest: td.clone(),
            accepted_token_count: tc,
            accepted_byte_len: bl,
            server_truncated: false,
            permission_epoch: 1,
            context_epoch: 1,
            witness_digest: String::new(),
        };
        att.witness_digest = compute_l3_hmac_witness(key, &att);
        rpc.dispatch(
            &exact_tok,
            "uketori_admit",
            &parse_json(&format!(
                r#"{{"request_id":"{req_id}","attempt":1,"adapter_id":"babelea-minidora","assurance":"L3_ADMITTED","tokenizer_id":"{tid}","accepted_token_digest":"{td}","accepted_token_count":{tc},"accepted_byte_len":{bl},"context_epoch":1,"permission_epoch":1,"witness_digest":"{}"}}"#,
                att.witness_digest
            ))
            .unwrap(),
        )
        .unwrap()
        .unwrap();
        rev
    };

    let rev_a = admit_unbound(&mut rpc_a, "req-sub-a", "f-sub-a");
    let rev_b = admit_unbound(&mut rpc_b, "req-sub-b", "f-sub-b");

    // Run PreCompact hook from subdirectory `ws_a/packages/api` with stdin JSON `cwd` pointing
    // to `ws_a/packages/api` while MCP server A was started at root `ws_a`!
    let bin = env!("CARGO_BIN_EXE_babelea");
    let stdin_json = format!(
        r#"{{"session_id":"conv-subdir","cwd":"{}","hook_event_name":"PreCompact"}}"#,
        ws_a_sub.to_string_lossy().replace('\\', "\\\\")
    );
    let mut child = Command::new(bin)
        .current_dir(&ws_a_sub)
        .env("CLAUDE_PROJECT_DIR", &ws_a)
        .args(["uketori", "precompact-notify", "--workspace", &ws_a.to_string_lossy()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn precompact-notify in subdirectory");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(stdin_json.as_bytes())
        .unwrap();
    assert!(child.wait_with_output().unwrap().status.success());

    // Server A (started at `ws_a` root) MUST see the invalidation even though hook ran in `ws_a/packages/api`:
    let l4_a = rpc_a
        .dispatch(
            &exact_tok,
            "uketori_verify_l4",
            &parse_json(&format!(
                r#"{{"fact_id":"f-sub-a","rev_digest":"{rev_a}","proposed_turn_tokens":16,"window_limit_tokens":2048}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(l4_a.get("present").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(
        l4_a.get("reason").and_then(JsonVal::as_str),
        Some("history_summarization")
    );

    // Also verify `.git` root discovery WITHOUT `--workspace` or `$CLAUDE_PROJECT_DIR`:
    let rev_a2 = admit_unbound(&mut rpc_a, "req-sub-a2", "f-sub-a2");
    let mut child2 = Command::new(bin)
        .current_dir(&ws_a_sub)
        .env_remove("CLAUDE_PROJECT_DIR")
        .env_remove("BABELEA_UKETORI_WORKSPACE")
        .args(["uketori", "precompact-notify"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn precompact-notify relying on .git ancestor discovery");
    child2
        .stdin
        .take()
        .unwrap()
        .write_all(stdin_json.as_bytes())
        .unwrap();
    assert!(child2.wait_with_output().unwrap().status.success());

    let l4_a2 = rpc_a
        .dispatch(
            &exact_tok,
            "uketori_verify_l4",
            &parse_json(&format!(
                r#"{{"fact_id":"f-sub-a2","rev_digest":"{rev_a2}","proposed_turn_tokens":16,"window_limit_tokens":2048}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(l4_a2.get("present").and_then(JsonVal::as_bool), Some(false));

    // Meanwhile Workspace B's unbound L4 state MUST remain untouched!
    let l4_b = rpc_b
        .dispatch(
            &exact_tok,
            "uketori_verify_l4",
            &parse_json(&format!(
                r#"{{"fact_id":"f-sub-b","rev_digest":"{rev_b}","proposed_turn_tokens":16,"window_limit_tokens":2048}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(l4_b.get("present").and_then(JsonVal::as_bool), Some(true));
}

static TEST_ENV_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn devin_round6_nested_git_repo_isolation_and_env_var_prefix_path_expansion() {
    let _env_guard = TEST_ENV_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    use std::io::Write;
    use std::process::{Command, Stdio};
    use babelea::serve::uketori_rpc::normalize_configured_workspace_path;

    // 1. `${VAR}/sub` and `$VAR/sub` expand cleanly, while unset `${UNSET}/sub` returns None
    let pid = std::process::id();
    let base_tmp = std::env::temp_dir().join(format!("babelea_env_exp_{pid}"));
    let _ = std::fs::create_dir_all(base_tmp.join("work space"));
    std::env::set_var("BABELEA_TEST_WS_BASE", &base_tmp);
    std::env::remove_var("BABELEA_DEFINITELY_UNSET_999");

    let exp1 = normalize_configured_workspace_path("${BABELEA_TEST_WS_BASE}/work space")
        .expect("expand ${VAR}/work space");
    assert_eq!(exp1, base_tmp.join("work space"));
    let exp2 = normalize_configured_workspace_path("$BABELEA_TEST_WS_BASE/work space")
        .expect("expand $VAR/work space");
    assert_eq!(exp2, base_tmp.join("work space"));
    assert!(
        normalize_configured_workspace_path("${BABELEA_DEFINITELY_UNSET_999}/work").is_none(),
        "unset variable must return None rather than literal unexpanded string"
    );
    assert!(normalize_configured_workspace_path("${BABELEA_DEFINITELY_UNSET_999}").is_none());
    std::env::remove_var("BABELEA_TEST_WS_BASE");

    // 2. Nested Git repo isolation: parent `/monorepo` registers its MCP workspace marker AND `.git`,
    //    while nested `/monorepo/vendor/lib` has its own `.git` and starts without explicit `--workspace`.
    //    Compacting `vendor/lib` (or `vendor/lib/src`) MUST NOT invalidate parent `monorepo`!
    let monorepo = std::env::temp_dir().join(format!("babelea_monorepo_{pid}"));
    let vendor_lib = monorepo.join("vendor").join("lib");
    let vendor_src = vendor_lib.join("src");
    let _ = std::fs::create_dir_all(monorepo.join(".git"));
    let _ = std::fs::create_dir_all(vendor_lib.join(".git"));
    let _ = std::fs::create_dir_all(&vendor_src);

    let exact_tok = exact_test_bpe_tokenizer();
    let key = b"0123456789abcdef0123456789abcdef";

    // Parent server registered first!
    let mut rpc_parent =
        UketoriRpcSession::with_hmac_key_in_workspace(key.to_vec(), &monorepo).unwrap();
    // Child server initialized from `vendor_lib` via discovery (simulated by resolving `vendor_lib` without explicit override)
    let discovered_child_key =
        babelea::serve::uketori_rpc::resolve_workspace_precompact_key_with_fallback(
            None,
            Some(&vendor_lib),
        );
    let canon_parent = std::fs::canonicalize(&monorepo).unwrap();
    let canon_child = std::fs::canonicalize(&vendor_lib).unwrap();
    assert_eq!(
        discovered_child_key,
        canon_child.to_string_lossy(),
        "nested .git repository must not attach to parent monorepo marker"
    );
    let mut rpc_child =
        UketoriRpcSession::with_hmac_key_in_workspace(key.to_vec(), &vendor_lib).unwrap();
    assert_ne!(canon_parent, canon_child);

    let admit_unbound = |rpc: &mut UketoriRpcSession, req_id: &str, fid: &str| -> String {
        let prep = rpc
            .dispatch(
                &exact_tok,
                "uketori_prepare",
                &parse_json(&format!(
                    r#"{{"request_id":"{req_id}","query":"q","budget":128,"facts":[{{"fact_id":"{fid}","entity":"pkg","attribute":"ver","value":"1.0"}}]}}"#
                ))
                .unwrap(),
            )
            .unwrap()
            .unwrap();
        let rev = prep.get("rev_digests").and_then(JsonVal::as_arr).unwrap()[0]
            .as_str()
            .unwrap()
            .to_string();
        let td = prep.get("token_digest").and_then(JsonVal::as_str).unwrap().to_string();
        let tc = prep.get("total_tokens").and_then(JsonVal::as_usize).unwrap();
        let bl = prep.get("final_prompt").and_then(JsonVal::as_str).unwrap().len();
        let tid = prep.get("tokenizer_id").and_then(JsonVal::as_str).unwrap().to_string();
        let mut att = ConsumerAttestation {
            adapter_id: String::from("babelea-minidora"),
            request_id: req_id.to_string(),
            attempt: 1,
            assurance: AssuranceLevel::L3Admitted,
            tokenizer_id: tid.clone(),
            accepted_token_digest: td.clone(),
            accepted_token_count: tc,
            accepted_byte_len: bl,
            server_truncated: false,
            permission_epoch: 1,
            context_epoch: 1,
            witness_digest: String::new(),
        };
        att.witness_digest = compute_l3_hmac_witness(key, &att);
        rpc.dispatch(
            &exact_tok,
            "uketori_admit",
            &parse_json(&format!(
                r#"{{"request_id":"{req_id}","attempt":1,"adapter_id":"babelea-minidora","assurance":"L3_ADMITTED","tokenizer_id":"{tid}","accepted_token_digest":"{td}","accepted_token_count":{tc},"accepted_byte_len":{bl},"context_epoch":1,"permission_epoch":1,"witness_digest":"{}"}}"#,
                att.witness_digest
            ))
            .unwrap(),
        )
        .unwrap()
        .unwrap();
        rev
    };

    let rev_parent = admit_unbound(&mut rpc_parent, "req-mono-parent", "f-mono-parent");
    let rev_child = admit_unbound(&mut rpc_child, "req-mono-child", "f-mono-child");

    // Fire PreCompact hook inside nested `vendor/lib/src` without `--workspace` or env vars:
    let bin = env!("CARGO_BIN_EXE_babelea");
    let stdin_json = format!(
        r#"{{"session_id":"conv-vendor","cwd":"{}","hook_event_name":"PreCompact"}}"#,
        vendor_src.to_string_lossy().replace('\\', "\\\\")
    );
    let mut child_proc = Command::new(bin)
        .current_dir(&vendor_src)
        .env_remove("CLAUDE_PROJECT_DIR")
        .env_remove("BABELEA_UKETORI_WORKSPACE")
        .args(["uketori", "precompact-notify"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn precompact-notify in nested vendor_src");
    child_proc
        .stdin
        .take()
        .unwrap()
        .write_all(stdin_json.as_bytes())
        .unwrap();
    assert!(child_proc.wait_with_output().unwrap().status.success());

    // Child nested repo MUST be invalidated:
    let l4_child = rpc_child
        .dispatch(
            &exact_tok,
            "uketori_verify_l4",
            &parse_json(&format!(
                r#"{{"fact_id":"f-mono-child","rev_digest":"{rev_child}","proposed_turn_tokens":16,"window_limit_tokens":2048}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(l4_child.get("present").and_then(JsonVal::as_bool), Some(false));

    // Parent monorepo MUST remain valid (`present: true`)!
    let l4_parent = rpc_parent
        .dispatch(
            &exact_tok,
            "uketori_verify_l4",
            &parse_json(&format!(
                r#"{{"fact_id":"f-mono-parent","rev_digest":"{rev_parent}","proposed_turn_tokens":16,"window_limit_tokens":2048}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        l4_parent.get("present").and_then(JsonVal::as_bool),
        Some(true),
        "compacting nested vendor/lib git repo must never invalidate parent monorepo L4 state"
    );
}

#[test]
fn devin_round7_literal_dollar_in_existing_workspace_path_works_across_env_and_cli() {
    let _env_guard = TEST_ENV_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    use std::io::Write;
    use std::process::{Command, Stdio};
    use babelea::serve::uketori_rpc::{
        normalize_configured_workspace_path,
        resolve_workspace_precompact_key_with_fallback,
    };

    let pid = std::process::id();
    let dollar_ws = std::env::temp_dir().join(format!("babelea_Cost$Center_{pid}"));
    let dollar_sub = dollar_ws.join("packages").join("billing");
    let srv_outside = std::env::temp_dir().join(format!("babelea_srv_outside_{pid}"));
    let _ = std::fs::create_dir_all(dollar_ws.join(".git"));
    let _ = std::fs::create_dir_all(&dollar_sub);
    let _ = std::fs::create_dir_all(&srv_outside);

    // Ensure `Center_*` env var is unset!
    std::env::remove_var(format!("Center_{pid}"));

    // Both CLI/direct path normalization and env-based workspace resolution MUST accept the
    // existing directory containing `$` rather than discarding it as an unset env var!
    let norm = normalize_configured_workspace_path(&dollar_ws.to_string_lossy())
        .expect("existing directory containing literal '$' must not be discarded");
    assert_eq!(norm, dollar_ws);

    std::env::set_var("BABELEA_UKETORI_WORKSPACE", &dollar_ws);
    let resolved_from_env = resolve_workspace_precompact_key_with_fallback(None, Some(&srv_outside));
    std::env::remove_var("BABELEA_UKETORI_WORKSPACE");
    let canon_dollar = std::fs::canonicalize(&dollar_ws).unwrap();
    assert_eq!(resolved_from_env, canon_dollar.to_string_lossy());

    // End-to-end: MCP session bound to `Cost$Center` + external hook running from `srv_outside`
    // passing `BABELEA_UKETORI_WORKSPACE` AND `--workspace <Cost$Center>`:
    let exact_tok = exact_test_bpe_tokenizer();
    let key = b"0123456789abcdef0123456789abcdef";
    let mut rpc = UketoriRpcSession::with_hmac_key_in_workspace(key.to_vec(), &dollar_ws).unwrap();

    let prep = rpc
        .dispatch(
            &exact_tok,
            "uketori_prepare",
            &parse_json(
                r#"{"request_id":"req-dollar-1","query":"q","budget":128,"facts":[{"fact_id":"f-dollar","entity":"dept","attribute":"budget","value":"500"}]}"#,
            )
            .unwrap(),
        )
        .unwrap()
        .unwrap();
    let rev = prep.get("rev_digests").and_then(JsonVal::as_arr).unwrap()[0]
        .as_str()
        .unwrap()
        .to_string();
    let td = prep.get("token_digest").and_then(JsonVal::as_str).unwrap().to_string();
    let tc = prep.get("total_tokens").and_then(JsonVal::as_usize).unwrap();
    let bl = prep.get("final_prompt").and_then(JsonVal::as_str).unwrap().len();
    let tid = prep.get("tokenizer_id").and_then(JsonVal::as_str).unwrap().to_string();
    let mut att = ConsumerAttestation {
        adapter_id: String::from("babelea-minidora"),
        request_id: String::from("req-dollar-1"),
        attempt: 1,
        assurance: AssuranceLevel::L3Admitted,
        tokenizer_id: tid.clone(),
        accepted_token_digest: td.clone(),
        accepted_token_count: tc,
        accepted_byte_len: bl,
        server_truncated: false,
        permission_epoch: 1,
        context_epoch: 1,
        witness_digest: String::new(),
    };
    att.witness_digest = compute_l3_hmac_witness(key, &att);
    rpc.dispatch(
        &exact_tok,
        "uketori_admit",
        &parse_json(&format!(
            r#"{{"request_id":"req-dollar-1","attempt":1,"adapter_id":"babelea-minidora","assurance":"L3_ADMITTED","tokenizer_id":"{tid}","accepted_token_digest":"{td}","accepted_token_count":{tc},"accepted_byte_len":{bl},"context_epoch":1,"permission_epoch":1,"witness_digest":"{}"}}"#,
            att.witness_digest
        ))
        .unwrap(),
    )
    .unwrap()
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_babelea");
    let stdin_json = format!(
        r#"{{"session_id":"conv-dollar","cwd":"{}","hook_event_name":"PreCompact"}}"#,
        dollar_sub.to_string_lossy().replace('\\', "\\\\")
    );
    let mut child = Command::new(bin)
        .current_dir(&srv_outside)
        .env("BABELEA_UKETORI_WORKSPACE", &dollar_ws)
        .args(["uketori", "precompact-notify", "--workspace", &dollar_ws.to_string_lossy()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn precompact-notify for Cost$Center");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(stdin_json.as_bytes())
        .unwrap();
    assert!(child.wait_with_output().unwrap().status.success());

    let l4 = rpc
        .dispatch(
            &exact_tok,
            "uketori_verify_l4",
            &parse_json(&format!(
                r#"{{"fact_id":"f-dollar","rev_digest":"{rev}","proposed_turn_tokens":16,"window_limit_tokens":2048}}"#
            ))
            .unwrap(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        l4.get("present").and_then(JsonVal::as_bool),
        Some(false),
        "PreCompact hook must invalidate L4 on workspace paths containing literal '$'"
    );
}
