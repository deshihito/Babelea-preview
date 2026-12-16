//! Integration test suite for Babelea v0.4.0 Phase 12 (Parent Epic #84).
//!
//! - Sub-Issue #85: Monotonic KV-Prefix Pinning & Tail Δ-Frame default integration
//!   in `babelea hook prefetch --session S` and MCP session query handling.

use std::path::PathBuf;
use std::process::Command;

use babelea::bpack::{compile_to_bytes, write_bpack, Bpack, BuildOptions};
use babelea::index::Index;
use babelea::ingest::{ingest_raw_facts, RawFact};
use babelea::overlay::OverlayEngine;
use babelea::repack::kv_delta::{KvDeltaCandidate, KvDeltaConfig, KvMonotonicSessionLedger};
use babelea::serve::{handle_rpc_line, parse_json, JsonVal};
use babelea::store::Store;
use babelea::tokenizer::{O200kTokenizer, Tokenizer};

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "babelea_v040_p12_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn phase12_corpus() -> Vec<&'static str> {
    vec![
        "Production PostgreSQL cluster runs in ap-northeast-3 Osaka on port 5432.",
        "Staging PostgreSQL replica runs in ap-northeast-1 Tokyo on port 5433.",
        "Redis session cache listens on port 6380 with 256MB maxmemory.",
        "Valkey rate-limiter shard listens on port 6381 in Osaka.",
        "Checkout microservice deploys via ArgoCD every Tuesday at 09:00 JST.",
        "Billing webhook signer uses Ed25519 key rotation every 90 days.",
        "Prometheus scrapes gateway metrics at /metrics on port 9090.",
        "Grafana alerting forwards P1 incidents to PagerDuty channel ops-core.",
        "OAuth2 token issuer enforces 15-minute access token TTL.",
        "CDN edge cache invalidation runs through CloudFront distribution E99ALPHA.",
        "Kafka order events topic uses 12 partitions with 7-day retention.",
        "Search indexer compacts bpack shards nightly at 03:00 UTC.",
    ]
}

fn build_phase12_store_and_index<T: Tokenizer>(tok: &T) -> (Store, Index) {
    let mut store = Store::new();
    let mut index = Index::new();
    let raws: Vec<RawFact> = phase12_corpus()
        .into_iter()
        .enumerate()
        .map(|(i, stmt)| RawFact {
            statement: stmt.to_string(),
            source_span: (0, stmt.len()),
            title: Some(format!("ops_{i}")),
            aliases: vec![],
        })
        .collect();
    ingest_raw_facts(&mut store, &mut index, tok, &raws, "ops", 20_400);
    (store, index)
}

#[test]
fn issue_85_kv_ledger_binary_roundtrip_and_checksum_guard() {
    let tok = O200kTokenizer::new();
    let mut ledger = KvMonotonicSessionLedger::new();
    let cfg = KvDeltaConfig {
        turn1_prefix_budget: 120,
        delta_budget: 48,
        ..KvDeltaConfig::default()
    };
    let c1 = KvDeltaCandidate {
        fact_id: 101,
        version_serial: 1,
        relevance: 9.0,
        bloom40: 0,
        verbatim_tokens: tok.encode_text("Production PostgreSQL runs in Osaka.").len(),
        skeleton_tokens: None,
        tier: 2,
        source_id: 1,
        subject: "postgresql".into(),
        attribute_key: "runs in".into(),
        value: "Osaka".into(),
        verbatim_span: "Production PostgreSQL runs in Osaka.".into(),
        year_month: "2026-12".into(),
        valid_from_year: Some(2026),
        valid_to_year: None,
        is_superseded: false,
        supersedes_fact_id: None,
    };

    let f1 = ledger.advance_turn_with_tokenizer("Where does PostgreSQL run?", std::slice::from_ref(&c1), &cfg, &tok);
    assert_eq!(f1.turn, 1);
    assert!(f1.prefix_byte_identical);
    assert_eq!(f1.prefix_retention_bps, 10_000);

    let f2 = ledger.advance_turn_with_tokenizer("Where does PostgreSQL run?", &[c1], &cfg, &tok);
    assert_eq!(f2.turn, 2);
    assert!(f2.prefix_byte_identical);
    assert!(f2.suppressed_duplicate_tokens > 0);
    assert_eq!(f2.suppressed_duplicate_facts, 1);

    let encoded = ledger.encode();
    let decoded = KvMonotonicSessionLedger::decode(&encoded).expect("decode valid ledger");
    assert_eq!(decoded.prefix_bytes(), ledger.prefix_bytes());
    assert_eq!(decoded.turn_count, 2);
    assert_eq!(
        decoded.total_suppressed_duplicate_tokens,
        ledger.total_suppressed_duplicate_tokens
    );
    assert!(decoded.verify_prefix_integrity());

    // Tampering any byte must fail FNV-1a checksum verification.
    let mut tampered = encoded;
    tampered[10] ^= 0xFF;
    assert!(KvMonotonicSessionLedger::decode(&tampered).is_err());
}

#[test]
fn issue_85_ten_turn_mcp_query_preserves_100pct_turn1_prefix_and_budget() {
    let tok = O200kTokenizer::new();
    let (store, index) = build_phase12_store_and_index(&tok);
    let bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let mut eng = OverlayEngine::from_bpack(Bpack::from_bytes(bytes).expect("open bpack"));

    let turn1_budget = 160usize;
    let delta_budget = 48usize;
    let queries = [
        "Where does Production PostgreSQL run?",
        "Where does Production PostgreSQL run?", // exact repeat -> duplicate suppression
        "What port does Redis session cache use?",
        "When does Checkout microservice deploy via ArgoCD?",
        "How often does Billing webhook signer rotate Ed25519 keys?",
        "Where does Prometheus scrape gateway metrics?",
        "Which channel does Grafana alerting forward P1 incidents to?",
        "What is the OAuth2 access token TTL?",
        "Which CloudFront distribution handles CDN edge cache invalidation?",
        "How many partitions does the Kafka order events topic use?",
    ];

    let mut turn1_prefix_bytes: Option<Vec<u8>> = None;
    let mut saw_suppressed_duplicates = false;
    let mut prev_total_suppressed = 0usize;

    for (idx, q) in queries.iter().enumerate() {
        let req = format!(
            r#"{{"jsonrpc":"2.0","id":{},"method":"tools/call","params":{{"name":"babelea_query","arguments":{{"query":"{}","session_id":"mcp-10turn","budget_tokens":{},"delta_budget_tokens":{}}}}}}}"#,
            idx + 1,
            q,
            turn1_budget,
            delta_budget
        );
        let raw_resp = handle_rpc_line(&mut eng, &tok, &req).expect("rpc response");
        let resp = parse_json(&raw_resp).expect("parse rpc json");
        let sc = resp
            .get("result")
            .and_then(|r| r.get("structuredContent"))
            .expect("structuredContent");

        assert_eq!(sc.get("kv_delta_mode").and_then(JsonVal::as_bool), Some(true));
        assert_eq!(
            sc.get("turn").and_then(JsonVal::as_u64),
            Some((idx + 1) as u64)
        );
        assert_eq!(
            sc.get("prefix_byte_identical").and_then(JsonVal::as_bool),
            Some(true),
            "Turn {} broke prefix byte-identity",
            idx + 1
        );
        assert_eq!(
            sc.get("prefix_retention_ratio").and_then(JsonVal::as_f64),
            Some(1.0)
        );

        let prefix_text = sc
            .get("prefix_text")
            .and_then(JsonVal::as_str)
            .expect("prefix_text");
        let prefix_tokens = sc
            .get("prefix_tokens")
            .and_then(JsonVal::as_usize)
            .expect("prefix_tokens");
        let delta_tokens = sc
            .get("delta_tokens")
            .and_then(JsonVal::as_usize)
            .expect("delta_tokens");
        let tail_delta = sc
            .get("tail_delta_text")
            .and_then(JsonVal::as_str)
            .expect("tail_delta_text");
        let suppressed_now = sc
            .get("suppressed_duplicate_tokens")
            .and_then(JsonVal::as_usize)
            .expect("suppressed_duplicate_tokens");
        let total_suppressed = sc
            .get("total_suppressed_duplicate_tokens")
            .and_then(JsonVal::as_usize)
            .expect("total_suppressed_duplicate_tokens");

        assert!(
            prefix_tokens <= turn1_budget,
            "Turn {} prefix_tokens {} exceeded budget {}",
            idx + 1,
            prefix_tokens,
            turn1_budget
        );
        assert!(
            delta_tokens <= delta_budget,
            "Turn {} delta_tokens {} exceeded delta_budget {}",
            idx + 1,
            delta_tokens,
            delta_budget
        );
        if !tail_delta.is_empty() {
            let real_delta_toks = tok.encode_text(tail_delta).len();
            assert!(
                real_delta_toks <= delta_budget,
                "Turn {} real delta tokens {} exceeded delta_budget {}",
                idx + 1,
                real_delta_toks,
                delta_budget
            );
        }

        if idx == 0 {
            assert!(!prefix_text.is_empty(), "Turn 1 must establish a non-empty prefix");
            assert_eq!(delta_tokens, 0, "Turn 1 must have 0 delta tokens");
            turn1_prefix_bytes = Some(prefix_text.as_bytes().to_vec());
        } else {
            assert_eq!(
                Some(prefix_text.as_bytes()),
                turn1_prefix_bytes.as_deref(),
                "Turn {} prefix bytes diverged from Turn 1",
                idx + 1
            );
        }

        if idx == 1 {
            assert!(
                suppressed_now > 0,
                "Repeated Turn-2 query must suppress duplicate tokens"
            );
            saw_suppressed_duplicates = true;
        }
        assert!(total_suppressed >= prev_total_suppressed);
        prev_total_suppressed = total_suppressed;
    }

    assert!(saw_suppressed_duplicates);
    assert!(prev_total_suppressed > 0);
}

#[test]
fn issue_85_ten_turn_hook_prefetch_cli_preserves_100pct_prefix_and_metrics() {
    let tok = O200kTokenizer::new();
    let tmp = TempDirGuard::new("hook_10turn");
    let bp = tmp.path.join("ops.bpack");
    let (store, index) = build_phase12_store_and_index(&tok);
    write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).expect("write bpack");

    let bin = env!("CARGO_BIN_EXE_babelea");
    let turn1_budget = 160usize;
    let delta_budget = 48usize;
    let queries = [
        "Where does Production PostgreSQL run?",
        "Where does Production PostgreSQL run?",
        "What port does Redis session cache use?",
        "When does Checkout microservice deploy via ArgoCD?",
        "How often does Billing webhook signer rotate Ed25519 keys?",
        "Where does Prometheus scrape gateway metrics?",
        "Which channel does Grafana alerting forward P1 incidents to?",
        "What is the OAuth2 access token TTL?",
        "Which CloudFront distribution handles CDN edge cache invalidation?",
        "How many partitions does the Kafka order events topic use?",
    ];

    let mut turn1_prefix_bytes: Option<Vec<u8>> = None;
    for (idx, q) in queries.iter().enumerate() {
        let out = Command::new(bin)
            .args([
                "hook",
                "prefetch",
                bp.to_str().unwrap(),
                q,
                "--session",
                "cli-10turn",
                "--budget",
                &turn1_budget.to_string(),
                "--delta-budget",
                &delta_budget.to_string(),
                "--json",
            ])
            .output()
            .expect("run babelea hook prefetch");
        assert!(
            out.status.success(),
            "hook prefetch failed on turn {}: {}",
            idx + 1,
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("[babelea-kv]") && stderr.contains("prefix_retention=100.0%"),
            "expected kv observability metrics on stderr, got: {stderr:?}"
        );

        let stdout = String::from_utf8_lossy(&out.stdout);
        let j = parse_json(stdout.trim()).expect("parse hook prefetch json");
        assert_eq!(j.get("kv_delta_mode").and_then(JsonVal::as_bool), Some(true));
        assert_eq!(
            j.get("turn").and_then(JsonVal::as_u64),
            Some((idx + 1) as u64)
        );
        assert_eq!(
            j.get("prefix_byte_identical").and_then(JsonVal::as_bool),
            Some(true)
        );
        assert_eq!(
            j.get("prefix_retention_ratio").and_then(JsonVal::as_f64),
            Some(1.0)
        );
        let prefix_text = j.get("prefix_text").and_then(JsonVal::as_str).unwrap();
        let prefix_tokens = j.get("prefix_tokens").and_then(JsonVal::as_usize).unwrap();
        let delta_tokens = j.get("delta_tokens").and_then(JsonVal::as_usize).unwrap();
        assert!(prefix_tokens <= turn1_budget);
        assert!(delta_tokens <= delta_budget);

        if idx == 0 {
            assert!(!prefix_text.is_empty());
            assert_eq!(delta_tokens, 0);
            turn1_prefix_bytes = Some(prefix_text.as_bytes().to_vec());
        } else {
            assert_eq!(
                Some(prefix_text.as_bytes()),
                turn1_prefix_bytes.as_deref(),
                "CLI Turn {} prefix bytes diverged from Turn 1",
                idx + 1
            );
        }
        if idx == 1 {
            let sup = j
                .get("suppressed_duplicate_tokens")
                .and_then(JsonVal::as_usize)
                .unwrap();
            assert!(sup > 0, "CLI Turn 2 must suppress duplicate tokens");
        }
    }
}

#[test]
fn issue_85_regression_mcp_content_does_not_resend_prefix_on_duplicate_turn() {
    let tok = O200kTokenizer::new();
    let (store, index) = build_phase12_store_and_index(&tok);
    let bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let mut eng = OverlayEngine::from_bpack(Bpack::from_bytes(bytes).expect("open bpack"));

    let req1 = r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"babelea_query","arguments":{"query":"Where does Production PostgreSQL run?","session_id":"no-resend","budget_tokens":160,"delta_budget_tokens":48}}}"#;
    let resp1 = parse_json(&handle_rpc_line(&mut eng, &tok, req1).unwrap()).unwrap();
    let content1 = resp1
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
        .and_then(|o| o.get("text"))
        .and_then(JsonVal::as_str)
        .unwrap();
    assert!(
        content1.contains("5432") || content1.contains("Osaka"),
        "Turn 1 model-facing content[0].text must include Turn-1 facts, got: {content1:?}"
    );

    let req2 = r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"babelea_query","arguments":{"query":"Where does Production PostgreSQL run?","session_id":"no-resend","budget_tokens":160,"delta_budget_tokens":48}}}"#;
    let resp2 = parse_json(&handle_rpc_line(&mut eng, &tok, req2).unwrap()).unwrap();
    let content2 = resp2
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
        .and_then(|o| o.get("text"))
        .and_then(JsonVal::as_str)
        .unwrap();
    assert!(
        !content2.contains("5432") && !content2.contains("Osaka"),
        "Turn 2 duplicate query must NOT resend Turn-1 facts in content[0].text, got: {content2:?}"
    );
}

#[test]
fn issue_85_regression_zero_budget_after_turn1_returns_empty_pack() {
    let tok = O200kTokenizer::new();
    let (store, index) = build_phase12_store_and_index(&tok);
    let bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let mut eng = OverlayEngine::from_bpack(Bpack::from_bytes(bytes).expect("open bpack"));

    let req1 = r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"babelea_query","arguments":{"query":"Where does Production PostgreSQL run?","session_id":"zero-budget","budget_tokens":160}}}"#;
    let resp1 = parse_json(&handle_rpc_line(&mut eng, &tok, req1).unwrap()).unwrap();
    let sc1 = resp1.get("result").and_then(|r| r.get("structuredContent")).unwrap();
    assert!(!sc1.get("pack_text").and_then(JsonVal::as_str).unwrap().is_empty());

    let req2 = r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"babelea_query","arguments":{"query":"Where does Production PostgreSQL run?","session_id":"zero-budget","budget_tokens":0}}}"#;
    let resp2 = parse_json(&handle_rpc_line(&mut eng, &tok, req2).unwrap()).unwrap();
    let sc2 = resp2.get("result").and_then(|r| r.get("structuredContent")).unwrap();
    assert_eq!(sc2.get("passthrough").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(sc2.get("pack_text").and_then(JsonVal::as_str), Some(""));
    assert_eq!(sc2.get("total_tokens").and_then(JsonVal::as_usize), Some(0));
}

#[test]
fn issue_85_regression_session_query_respects_gate_emit_slots_and_reason() {
    let tok = O200kTokenizer::new();
    let (store, index) = build_phase12_store_and_index(&tok);
    let bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let mut eng = OverlayEngine::from_bpack(Bpack::from_bytes(bytes).expect("open bpack"));

    // Unmatched query with gate: true must return [EVIDENCE: INSUFFICIENT] and gated: true.
    let req_miss = r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"babelea_query","arguments":{"query":"What is the lunar rover titanium bolt torque?","session_id":"gated-ops","gate":true,"emit_slots":true,"reason":true}}}"#;
    let resp_miss = parse_json(&handle_rpc_line(&mut eng, &tok, req_miss).unwrap()).unwrap();
    let sc_miss = resp_miss.get("result").and_then(|r| r.get("structuredContent")).unwrap();
    assert_eq!(sc_miss.get("gated").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(
        sc_miss.get("pack_text").and_then(JsonVal::as_str),
        Some("[EVIDENCE: INSUFFICIENT]")
    );
    assert!(sc_miss.get("slots").is_some(), "emit_slots must return slots field");
    assert_eq!(sc_miss.get("abstain").and_then(JsonVal::as_bool), Some(true));

    // Matched query with emit_slots + reason must populate slots and abstain=false.
    let req_hit = r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"babelea_query","arguments":{"query":"Where does Production PostgreSQL run?","session_id":"gated-ops","emit_slots":true,"reason":true,"budget_tokens":160}}}"#;
    let resp_hit = parse_json(&handle_rpc_line(&mut eng, &tok, req_hit).unwrap()).unwrap();
    let sc_hit = resp_hit.get("result").and_then(|r| r.get("structuredContent")).unwrap();
    let slots = sc_hit.get("slots").and_then(JsonVal::as_arr).expect("slots array");
    assert!(!slots.is_empty(), "matched query must populate slots");
    assert!(sc_hit.get("abstain").is_some(), "reason: true must populate abstain");
}

#[test]
fn issue_85_regression_supersede_fact_emits_kv_delta_patch() {
    let tok = O200kTokenizer::new();
    let (store, index) = build_phase12_store_and_index(&tok);
    let bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let mut eng = OverlayEngine::from_bpack(Bpack::from_bytes(bytes).expect("open bpack"));

    // Turn 1 pins the PostgreSQL 5432 fact.
    let req1 = r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"babelea_query","arguments":{"query":"Where does Production PostgreSQL run?","session_id":"patch-sess","budget_tokens":160,"delta_budget_tokens":80}}}"#;
    let resp1 = parse_json(&handle_rpc_line(&mut eng, &tok, req1).unwrap()).unwrap();
    let sc1 = resp1.get("result").and_then(|r| r.get("structuredContent")).unwrap();
    let hits1 = sc1.get("hits").and_then(JsonVal::as_arr).unwrap();
    let pg_hit = hits1
        .iter()
        .find(|h| h.get("text").and_then(JsonVal::as_str).unwrap_or("").contains("5432"))
        .expect("Turn 1 must pin PostgreSQL 5432");
    let old_id = pg_hit.get("fact_id").and_then(JsonVal::as_str).unwrap().to_string();

    // Supersede the pinned fact via babelea_upsert.
    let upsert = format!(
        r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"babelea_upsert","arguments":{{"text":"Production PostgreSQL cluster runs in ap-northeast-3 Osaka on port 6432.","supersede_fact_id":"{old_id}"}}}}}}"#
    );
    let u_resp = parse_json(&handle_rpc_line(&mut eng, &tok, &upsert).unwrap()).unwrap();
    assert_eq!(u_resp.get("result").and_then(|r| r.get("isError")).and_then(JsonVal::as_bool), Some(false));

    // Turn 2 must emit a KvDeltaPatch (patch_count >= 1) and include 6432 in tail_delta_text.
    let req2 = r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"babelea_query","arguments":{"query":"Where does Production PostgreSQL run?","session_id":"patch-sess","budget_tokens":160,"delta_budget_tokens":80}}}"#;
    let resp2 = parse_json(&handle_rpc_line(&mut eng, &tok, req2).unwrap()).unwrap();
    let sc2 = resp2.get("result").and_then(|r| r.get("structuredContent")).unwrap();
    assert!(
        sc2.get("patch_count").and_then(JsonVal::as_usize).unwrap_or(0) >= 1,
        "Expected patch_count >= 1 after superseding pinned fact, got: {:?}",
        sc2.get("patch_count")
    );
    let delta = sc2.get("tail_delta_text").and_then(JsonVal::as_str).unwrap_or("");
    assert!(
        delta.contains("6432"),
        "Expected updated port 6432 in tail_delta_text, got: {delta:?}"
    );
}

#[test]
fn issue_85_regression_unknown_attribute_notice_in_kv_mode() {
    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();
    let raws = vec![
        RawFact {
            statement: "決済APIの担当者は高橋である。".to_string(),
            source_span: (0, 39),
            title: Some("owner".to_string()),
            aliases: vec![],
        },
        RawFact {
            statement: "高橋の内線番号は4512番である。".to_string(),
            source_span: (0, 34),
            title: Some("ext".to_string()),
            aliases: vec![],
        },
    ];
    ingest_raw_facts(&mut store, &mut index, &tok, &raws, "ops", 20_400);
    let bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let mut eng = OverlayEngine::from_bpack(Bpack::from_bytes(bytes).expect("open bpack"));

    let res = eng.kv_delta_session_turn(
        &tok,
        "unknown-attr-sess",
        "決済APIの担当者の自宅住所はどこですか？",
        160,
        64,
        None,
        16,
    );
    assert!(
        res.unknown_boundary.is_some(),
        "Expected unknown_boundary for unrecorded home address attribute, delivered={:?}",
        res.delivered_text
    );
    assert!(
        res.delivered_text.contains(res.unknown_boundary.as_deref().unwrap()),
        "delivered_text must include the unknown_boundary notice"
    );
    // Ephemeral notice must not pollute the locked immutable prefix.
    assert!(
        !res.prefix_text.contains(res.unknown_boundary.as_deref().unwrap()),
        "unknown_boundary must remain ephemeral and not be pinned into prefix_text"
    );
    assert!(res.delivered_tokens <= 160);
}

#[cfg(unix)]
#[test]
fn issue_85_regression_ledger_file_has_owner_only_0600_permissions_and_recovers_from_corruption() {
    use std::os::unix::fs::PermissionsExt;

    let tok = O200kTokenizer::new();
    let tmp = TempDirGuard::new("ledger_perms");
    let bp = tmp.path.join("private.bpack");
    let (store, index) = build_phase12_store_and_index(&tok);
    write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).expect("write bpack");
    std::fs::set_permissions(&bp, std::fs::Permissions::from_mode(0o600)).unwrap();

    let bin = env!("CARGO_BIN_EXE_babelea");
    let out = Command::new(bin)
        .args([
            "hook",
            "prefetch",
            bp.to_str().unwrap(),
            "Where does Production PostgreSQL run?",
            "--session",
            "secret-sess",
            "--budget",
            "160",
            "--json",
        ])
        .output()
        .expect("run hook prefetch");
    assert!(out.status.success());

    let sess_dir = tmp.path.join(".babelea_kv_sessions");
    let dir_mode = std::fs::metadata(&sess_dir).unwrap().permissions().mode() & 0o777;
    assert_eq!(dir_mode, 0o700, "session dir must be 0700, got {:o}", dir_mode);

    let ledger_file = std::fs::read_dir(&sess_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("kvledger"))
        .expect("kvledger file created");
    let file_mode = std::fs::metadata(&ledger_file).unwrap().permissions().mode() & 0o777;
    assert_eq!(file_mode, 0o600, "kvledger file must be 0600, got {:o}", file_mode);

    // Corrupt the ledger file on disk and verify graceful recovery on next hook turn.
    std::fs::write(&ledger_file, b"CORRUPT_GARBAGE_BYTES").unwrap();
    let out2 = Command::new(bin)
        .args([
            "hook",
            "prefetch",
            bp.to_str().unwrap(),
            "Where does Production PostgreSQL run?",
            "--session",
            "secret-sess",
            "--budget",
            "160",
            "--json",
        ])
        .output()
        .expect("run hook prefetch after corruption");
    assert!(out2.status.success(), "hook prefetch must recover from corrupt ledger");
    let j2 = parse_json(String::from_utf8_lossy(&out2.stdout).trim()).unwrap();
    assert_eq!(j2.get("turn").and_then(JsonVal::as_u64), Some(1));
    assert_eq!(j2.get("prefix_byte_identical").and_then(JsonVal::as_bool), Some(true));
}
