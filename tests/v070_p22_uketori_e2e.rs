//! Phase 22 (`#188 P22-W3b`) End-to-End Integration Tests for `RNA4219/uketori` integration.

use std::collections::HashSet;
use std::ffi::CString;

use babelea::ffi::{
    babelea_uketori_sign_l3_witness, BABELEA_ERR_BUFFER_TOO_SMALL, BABELEA_ERR_INVALID_LEN,
    BABELEA_ERR_NULL_PTR, BABELEA_OK,
};
use babelea::repack::kv_delta::{KvDeltaCandidate, KvDeltaConfig, KvMonotonicSessionLedger};
use babelea::repack::modal_packer::{compute_content_bloom40_mask, default_o200k_tokenizer};
use babelea::serve::uketori_rpc::{try_dispatch_uketori_tool, uketori_tool_schemas};
use babelea::serve::{parse_json, JsonVal};
use babelea::tokenizer::{NaiveTokenizer, Tokenizer};
use babelea::uketori::bench8::run_uketori_falsification_benchmarks;
use babelea::uketori::crypto_digest::{
    compute_canonical_fact_digest, compute_l3_hmac_witness, compute_raw_digest,
    compute_scoped_bundle_digest, compute_token_digest, format_bsrc_provenance_uri,
};
use babelea::uketori::types::{AssuranceLevel, ConsumerAttestation, FactEvent, OpKind, Polarity};

const GO_VEC_RAW: &str = "65111562355daabba34d3620f5a58a039b87ab1fe7cfc7221de3f43362e0fb9f";
const GO_VEC_FACT: &str = "55f704ffcb7376762c5f131582252244e132901ca7e77b1ced2296c1cdcb0058";
const GO_VEC_BUNDLE: &str = "e02e1bc8d33a13a7bc042193f611583f667bee6eff2079996235d4e00e089658";
const GO_VEC_TOKENS: &str = "b03b321a175d19e7613ef8e0496de139bcd16926e79caff5a59b2f581d92690f";
const GO_VEC_L3_WITNESS: &str = "2a36c4cc22a838a5e313db038b20a8acdce793570650e26529c4e1bcaeac6947";

const GO_VEC_HMAC_KEY: &[u8] = b"0123456789abcdef0123456789abcdef";
const GO_VEC_TOKENS_IDS: [u32; 4] = [101, 205, 308, 442];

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
fn babelea_kv_monotonic_ledger_l4_guard_preserves_prefix_and_resupplies_evicted() {
    let mut ledger = KvMonotonicSessionLedger::new();
    let tok = default_o200k_tokenizer();
    let cfg = KvDeltaConfig {
        turn1_prefix_budget: 140,
        delta_budget: 64,
        ..KvDeltaConfig::default()
    };

    let s1 = "Gateway listens on port 8080.";
    let s2 = "Gateway enforces mTLS 1.3.";
    let f1 = KvDeltaCandidate {
        fact_id: 12,
        version_serial: 1,
        relevance: 6.0,
        bloom40: compute_content_bloom40_mask(s1),
        verbatim_tokens: tok.encode_text(s1).len(),
        skeleton_tokens: None,
        tier: 3,
        source_id: 1,
        subject: String::from("Gateway"),
        attribute_key: String::from("port"),
        value: String::from("8080"),
        verbatim_span: String::from(s1),
        year_month: String::from("2026-12"),
        valid_from_year: Some(2026),
        valid_to_year: None,
        is_superseded: false,
        supersedes_fact_id: None,
    };
    let f2 = KvDeltaCandidate {
        fact_id: 15,
        version_serial: 1,
        relevance: 6.0,
        bloom40: compute_content_bloom40_mask(s2),
        verbatim_tokens: tok.encode_text(s2).len(),
        skeleton_tokens: None,
        tier: 3,
        source_id: 2,
        subject: String::from("Gateway"),
        attribute_key: String::from("tls"),
        value: String::from("mTLS 1.3"),
        verbatim_span: String::from(s2),
        year_month: String::from("2026-12"),
        valid_from_year: Some(2026),
        valid_to_year: None,
        is_superseded: false,
        supersedes_fact_id: None,
    };

    // Turn 1: establishes frozen prefix
    let t1 = ledger.advance_turn("What are Gateway port and tls?", &[f1.clone(), f2.clone()], &cfg);
    assert_eq!(t1.turn, 1);
    assert!(t1.prefix_byte_identical);
    let prefix_snapshot = ledger.pinned_prefix_bytes.clone();
    assert!(!prefix_snapshot.is_empty());

    // Turn 2: both facts verified L4_CONTEXT_PRESENT -> omitted (0-token delta), prefix intact
    let mut l4_all = HashSet::new();
    l4_all.insert(12);
    l4_all.insert(15);
    let t2 = ledger.advance_turn_with_l4_guard(
        "Confirm Gateway port and tls.",
        &[f1.clone(), f2.clone()],
        &cfg,
        tok,
        &l4_all,
    );
    assert_eq!(t2.turn, 2);
    assert!(t2.prefix_byte_identical);
    assert_eq!(ledger.pinned_prefix_bytes, prefix_snapshot);
    assert_eq!(t2.delta_tokens, 0);
    assert!(t2.tail_delta_payload.is_empty());

    // Turn 3: fact 12 evicted from active context -> L4 guard re-emits fact 12 in tail_delta_payload
    let mut l4_without_12 = HashSet::new();
    l4_without_12.insert(15);
    let t3 = ledger.advance_turn_with_l4_guard(
        "What is Gateway port?",
        &[f1, f2],
        &cfg,
        tok,
        &l4_without_12,
    );
    assert_eq!(t3.turn, 3);
    assert!(t3.prefix_byte_identical);
    assert_eq!(ledger.pinned_prefix_bytes, prefix_snapshot);
    assert!(t3.newly_emitted_fact_ids.contains(&12));
    assert!(t3.tail_delta_payload.contains(s1));
}

#[test]
fn c_abi_ffi_babelea_uketori_sign_l3_witness_matches_go_vector_and_fails_closed() {
    let adapter_id =
        CString::new("babelea-minidora-in-engine-v1").expect("cstring adapter_id");
    let request_id = CString::new("req-001").expect("cstring request_id");
    let tokenizer_id = CString::new("babelea-bvocab-o200k").expect("cstring tokenizer_id");
    let mut out = [0u8; 65];

    // Happy path: matches Go reference L3 HMAC witness vector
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
fn mcp_uketori_rpc_prepare_admit_verify_l4_and_bench_roundtrip() {
    assert_eq!(uketori_tool_schemas().len(), 4);
    let tok = NaiveTokenizer;

    let prep_args = parse_json(
        r#"{"request_id":"e2e-mcp-req-1","query":"What is refund window?","budget":128,"facts":[{"fact_id":"f-refund","entity":"policy","attribute":"refund_window","value":"30","unit":"days","exception":"excludes clearance"}]}"#,
    )
    .expect("parse prepare json");
    let prep = try_dispatch_uketori_tool(&tok, "uketori_prepare", &prep_args)
        .expect("matched uketori_prepare")
        .expect("prepare ok");
    assert_eq!(
        prep.get("assurance").and_then(JsonVal::as_str),
        Some("L1_TOKENIZED")
    );
    let rev_digest = prep
        .get("rev_digests")
        .and_then(JsonVal::as_arr)
        .and_then(|a| a.first())
        .and_then(JsonVal::as_str)
        .expect("rev_digest present")
        .to_string();

    let admit_args =
        parse_json(r#"{"request_id":"e2e-mcp-req-1","attempt":1,"assurance":"L3_ADMITTED"}"#)
            .expect("parse admit json");
    let admitted = try_dispatch_uketori_tool(&tok, "uketori_admit", &admit_args)
        .expect("matched uketori_admit")
        .expect("admit ok");
    assert_eq!(
        admitted.get("state").and_then(JsonVal::as_str),
        Some("ADMITTED")
    );
    assert_eq!(
        admitted.get("assurance").and_then(JsonVal::as_str),
        Some("L3_ADMITTED")
    );

    let l4_args = parse_json(&format!(
        r#"{{"fact_id":"f-refund","rev_digest":"{rev_digest}","proposed_turn_tokens":32,"window_limit_tokens":4096}}"#
    ))
    .expect("parse l4 json");
    let l4 = try_dispatch_uketori_tool(&tok, "uketori_verify_l4", &l4_args)
        .expect("matched uketori_verify_l4")
        .expect("verify_l4 ok");
    assert_eq!(l4.get("present").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(
        l4.get("assurance").and_then(JsonVal::as_str),
        Some("L4_CONTEXT_PRESENT")
    );

    let empty = parse_json("{}").expect("empty json");
    let bench = try_dispatch_uketori_tool(&tok, "uketori_bench", &empty)
        .expect("matched uketori_bench")
        .expect("bench ok");
    assert_eq!(
        bench.get("all_passed").and_then(JsonVal::as_bool),
        Some(true)
    );
    assert_eq!(bench.get("suite_count").and_then(JsonVal::as_u64), Some(8));
}
