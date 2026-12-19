//! Phase 22 (`#188 P22-W3a`): `babelea uketori` CLI subcommands.
//!
//! Subcommands:
//! - `babelea uketori bench [--json]`
//! - `babelea uketori verify-vectors`
//! - `babelea uketori precompact-notify [--session ID]`
//! - `babelea uketori demo [--budget N]`

use crate::serve::parse_json;
use crate::serve::uketori_rpc::{
    record_precompact_notification_in_workspace, record_workspace_global_precompact_notification,
    resolve_workspace_precompact_key_with_fallback,
};
use crate::uketori::bench8::run_uketori_falsification_benchmarks;
use crate::uketori::closure_render::{select_and_render_closed, BvocabExactTokenizer};
use crate::uketori::consumer_adapter::InEngineBabeleaConsumer;
use crate::uketori::context_l4::{verify_context_membership_for_turn, ConversationWindow};
use crate::uketori::crypto_digest::{
    compute_bsrc_merkle_root_4k, compute_canonical_fact_digest, compute_l3_hmac_witness,
    compute_raw_digest, compute_scoped_bundle_digest, compute_token_digest,
    format_bsrc_provenance_uri,
};
use crate::uketori::factlog::{group_from_revision, AuthoritativeFactLog};
use crate::uketori::receipt_store::ReceiptStore;
use crate::uketori::types::{
    AssuranceLevel, BudgetSpec, ConsumerAttestation, EvidenceCandidate, FactEvent, FormatKind,
    OpKind, Polarity, RenderRequest, RetainedTurn, SelectionPolicy,
};

const GO_VEC_RAW_EXPECTED: &str =
    "65111562355daabba34d3620f5a58a039b87ab1fe7cfc7221de3f43362e0fb9f";
const GO_VEC_FACT_EXPECTED: &str =
    "55f704ffcb7376762c5f131582252244e132901ca7e77b1ced2296c1cdcb0058";
const GO_VEC_BUNDLE_EXPECTED: &str =
    "e02e1bc8d33a13a7bc042193f611583f667bee6eff2079996235d4e00e089658";
const GO_VEC_TOKENS_EXPECTED: &str =
    "b03b321a175d19e7613ef8e0496de139bcd16926e79caff5a59b2f581d92690f";
const GO_VEC_L3_EXPECTED: &str =
    "2a36c4cc22a838a5e313db038b20a8acdce793570650e26529c4e1bcaeac6947";

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Entry point for `babelea uketori <subcommand> [args...]`.
pub fn run_uketori_cli(args: &[String]) -> i32 {
    if args.is_empty() {
        eprintln!("usage: babelea uketori <bench|verify-vectors|precompact-notify|demo> [options]");
        return 2;
    }

    match args[0].as_str() {
        "bench" => cmd_bench(&args[1..]),
        "verify-vectors" => cmd_verify_vectors(),
        "precompact-notify" => cmd_precompact_notify(&args[1..]),
        "demo" => cmd_demo(&args[1..]),
        other => {
            eprintln!("error: unknown uketori subcommand '{other}'");
            eprintln!(
                "usage: babelea uketori <bench|verify-vectors|precompact-notify|demo> [options]"
            );
            2
        }
    }
}

fn cmd_bench(args: &[String]) -> i32 {
    let as_json = args.iter().any(|a| a == "--json");
    let report = run_uketori_falsification_benchmarks();

    if as_json {
        let mut suites_json = String::new();
        for (i, s) in report.suites.iter().enumerate() {
            if i > 0 {
                suites_json.push(',');
            }
            suites_json.push_str(&format!(
                "{{\"suite_id\":{},\"name\":{},\"passed\":{},\"uketori_violations\":{},\"baseline_violations\":{},\"total_cases\":{}}}",
                s.suite_id,
                json_esc(s.name),
                s.passed,
                s.uketori_violations,
                s.baseline_violations,
                s.total_cases
            ));
        }
        println!(
            "{{\"all_passed\":{},\"suite_count\":{},\"suites\":[{}]}}",
            report.all_passed,
            report.suites.len(),
            suites_json
        );
    } else {
        println!(
            "uketori falsification benchmark: {} ({} suites)",
            if report.all_passed { "PASS" } else { "FAIL" },
            report.suites.len()
        );
        for s in &report.suites {
            println!(
                "  [{}] suite {}: {} (uketori_violations={}, baseline_violations={}, total_cases={})",
                if s.passed { "PASS" } else { "FAIL" },
                s.suite_id,
                s.name,
                s.uketori_violations,
                s.baseline_violations,
                s.total_cases
            );
        }
    }

    if report.all_passed {
        0
    } else {
        1
    }
}

fn cmd_verify_vectors() -> i32 {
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
        provenance_uri: uri.clone(),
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
        ..FactEvent::default()
    };

    let raw_d = compute_raw_digest(
        &ev.raw_source,
        &ev.provenance_uri,
        &ev.provenance_rev,
        ev.byte_span,
    );
    let fact_d = compute_canonical_fact_digest(&ev);
    let bundle_d = compute_scoped_bundle_digest(&ev, &raw_d, &fact_d);
    let sample_tokens = [101u32, 205, 308, 442];
    let td = compute_token_digest("babelea-bvocab-o200k", &sample_tokens);
    let key = b"0123456789abcdef0123456789abcdef";
    let att = ConsumerAttestation {
        adapter_id: String::from("babelea-minidora-in-engine-v1"),
        request_id: String::from("req-001"),
        attempt: 1,
        assurance: AssuranceLevel::L3Admitted,
        tokenizer_id: String::from("babelea-bvocab-o200k"),
        accepted_token_digest: td.clone(),
        accepted_token_count: sample_tokens.len(),
        accepted_byte_len: 24,
        server_truncated: false,
        permission_epoch: 1,
        context_epoch: 1,
        witness_digest: String::new(),
    };
    let w1 = compute_l3_hmac_witness(key, &att);
    let merkle_root = compute_bsrc_merkle_root_4k(raw_src.as_bytes());

    let ok = raw_d == GO_VEC_RAW_EXPECTED
        && fact_d == GO_VEC_FACT_EXPECTED
        && bundle_d == GO_VEC_BUNDLE_EXPECTED
        && td == GO_VEC_TOKENS_EXPECTED
        && w1 == GO_VEC_L3_EXPECTED
        && merkle_root.len() == 64;

    println!(
        "{{\"ok\":{},\"raw_digest\":{},\"fact_digest\":{},\"bundle_digest\":{},\"token_digest\":{},\"witness_hmac\":{},\"bsrc_merkle_root\":{},\"provenance_uri\":{}}}",
        ok,
        json_esc(&raw_d),
        json_esc(&fact_d),
        json_esc(&bundle_d),
        json_esc(&td),
        json_esc(&w1),
        json_esc(&merkle_root),
        json_esc(&uri)
    );
    if ok {
        0
    } else {
        1
    }
}

fn extract_hook_stdin_context(payload: &str) -> (Option<String>, Option<std::path::PathBuf>) {
    let trimmed = payload.trim();
    if trimmed.is_empty() {
        return (None, None);
    }
    let Some(parsed) = parse_json(trimmed).ok() else {
        return (None, None);
    };
    let mut session_id = None;
    for key in ["session_id", "sessionId", "conversation_id"] {
        if let Some(sid) = parsed
            .get(key)
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            session_id = Some(sid.to_string());
            break;
        }
    }
    let mut cwd = None;
    for key in ["cwd", "workspace_dir", "project_dir"] {
        if let Some(dir) = parsed
            .get(key)
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cwd = Some(std::path::PathBuf::from(dir));
            break;
        }
    }
    (session_id, cwd)
}

fn cmd_precompact_notify(args: &[String]) -> i32 {
    let mut cli_session: Option<String> = None;
    let mut cli_workspace: Option<std::path::PathBuf> = None;
    let mut idx = 0usize;
    while idx < args.len() {
        let step = if args[idx] == "--session" && idx + 1 < args.len() {
            let s = args[idx + 1].trim();
            if !s.is_empty() {
                cli_session = Some(s.to_string());
            }
            2usize
        } else if (args[idx] == "--workspace" || args[idx] == "--cwd") && idx + 1 < args.len() {
            let w = args[idx + 1].trim();
            if !w.is_empty() && !w.starts_with("${") && w != "$CLAUDE_PROJECT_DIR" {
                cli_workspace = Some(std::path::PathBuf::from(w));
            }
            2usize
        } else {
            1usize
        };
        idx = idx.saturating_add(step);
    }

    let mut stdin_session: Option<String> = None;
    let mut stdin_cwd: Option<std::path::PathBuf> = None;
    if cli_session.is_none() {
        #[cfg(not(target_arch = "wasm32"))]
        {
            use std::io::{IsTerminal, Read};
            if !std::io::stdin().is_terminal() {
                let mut buf = String::new();
                let _ = std::io::stdin().take(65_536).read_to_string(&mut buf);
                let (sid, cwd) = extract_hook_stdin_context(&buf);
                stdin_session = sid;
                stdin_cwd = cwd;
            }
        }
    }

    let ws_key = resolve_workspace_precompact_key_with_fallback(
        cli_workspace.as_deref(),
        stdin_cwd.as_deref(),
    );

    let (reported_session, epoch_res) = if let Some(sid) = cli_session {
        // Explicit `--session <id>` stays strictly isolated to `<id>` (within `ws_key` if `"default"`).
        let res = record_precompact_notification_in_workspace(&ws_key, &sid);
        (sid, res)
    } else if let Some(sid) = stdin_session {
        // Claude Code PreCompact stdin hook: invalidate `<sid>` AND unbound `"default"` MCP calls
        // inside THIS workspace (`ws_key`), without touching any other workspace sharing `~/.babelea`.
        let res = record_precompact_notification_in_workspace(&ws_key, &sid).and_then(|ep| {
            if sid != "default" {
                let _ = record_precompact_notification_in_workspace(&ws_key, "default")?;
            }
            Ok(ep)
        });
        (sid, res)
    } else {
        (
            String::from("*"),
            record_workspace_global_precompact_notification(&ws_key),
        )
    };

    let epoch = match epoch_res {
        Ok(ep) => ep,
        Err(e) => {
            eprintln!("error: failed to persist precompact notification: {e}");
            return 1;
        }
    };

    println!(
        "{{\"event\":\"precompact_notify\",\"session_id\":{},\"precompact_epoch\":{},\"l4_omission_invalidated\":true,\"action\":\"must_resupply_full_after_compaction\"}}",
        json_esc(&reported_session),
        epoch
    );
    0
}

fn cmd_demo(args: &[String]) -> i32 {
    let mut budget = 256usize;
    let mut idx = 0usize;
    while idx < args.len() {
        let step = if args[idx] == "--budget" && idx + 1 < args.len() {
            match args[idx + 1].parse::<usize>() {
                Ok(n) if n > 0 => budget = n,
                _ => {
                    eprintln!("error: invalid --budget value '{}'", args[idx + 1]);
                    return 2;
                }
            }
            2usize
        } else {
            1usize
        };
        idx = idx.saturating_add(step);
    }

    let raw_source = b"policy: refund_window=30d exception=non_refundable_clearance";
    let merkle_root = compute_bsrc_merkle_root_4k(raw_source);
    let prov_uri = format_bsrc_provenance_uri(1, &merkle_root);

    let mut fact_log = AuthoritativeFactLog::new();
    let event = FactEvent {
        fact_id: String::from("demo-refund-window"),
        op: OpKind::Assert,
        entity: String::from("policy"),
        attribute: String::from("refund_window"),
        value: String::from("30"),
        canonical_decimal: String::from("30"),
        unit: String::from("days"),
        polarity: Polarity::Affirmative,
        exception: String::from("excludes clearance items"),
        provenance_uri: prov_uri.clone(),
        provenance_rev: merkle_root.clone(),
        byte_span: [0, raw_source.len() as i64],
        raw_source: String::from_utf8_lossy(raw_source).into_owned(),
        source: String::from("demo.bsrc"),
        scope: String::from("default"),
        permission_epoch: 1,
        valid_from: 0,
        valid_to: 100,
        ..FactEvent::default()
    };
    let rev = match fact_log.append("demo-evt-1", event) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: fact_log.append failed: {e}");
            return 1;
        }
    };

    let candidate = EvidenceCandidate {
        group: group_from_revision(&rev, false),
        utility: 1.0,
        valid_from: 0,
        critical_edge_anchor: false,
    };
    let exact_bvocab = BvocabExactTokenizer::from_subwords(
        "bvocab:babelea-demo-v1",
        &[
            b"Answer ",
            b"strictly ",
            b"evidence",
            b"policy",
            b"refund_window",
            b"days",
            b"excludes ",
            b"clearance ",
            b"items",
        ],
    );
    let req = RenderRequest {
        system_prompt: String::from("Answer strictly from evidence."),
        user_query: String::from("What is the refund window?"),
        format: FormatKind::Adaptive,
        budget: BudgetSpec::tokens(budget),
        notice: String::new(),
        always_include_notice: false,
    };
    let rendered = match select_and_render_closed(
        &exact_bvocab,
        &req,
        &[candidate],
        &SelectionPolicy::default(),
    ) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: select_and_render_closed failed: {e}");
            return 1;
        }
    };

    let hmac_key = b"babelea-uketori-demo-hmac-key-01";
    let mut store = match ReceiptStore::new(hmac_key.to_vec()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: ReceiptStore::new failed: {e}");
            return 1;
        }
    };
    let ctx_epoch = store.context_epoch();
    let prepared = match store.prepare(
        &fact_log,
        "demo-req-1",
        1,
        fact_log.head_seq(),
        0,
        "default",
        ctx_epoch,
        "babelea-demo-model",
        "p22-w3a",
        &rendered,
    ) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: receipt_store.prepare failed: {e}");
            return 1;
        }
    };

    let consumer = InEngineBabeleaConsumer::new(
        "in-engine-demo",
        hmac_key.to_vec(),
        exact_bvocab,
        0,
    );
    let attestation = match consumer.accept_and_attest(&prepared.manifest, &rendered.final_prompt) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: consumer.accept_and_attest failed: {e}");
            return 1;
        }
    };
    let admitted = match store.admit_with_attestation(&fact_log, &attestation, true) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: receipt_store.admit_with_attestation failed: {e}");
            return 1;
        }
    };

    let tpl_digest = "tpl-demo-v1";
    let mut window = ConversationWindow::new(
        "default",
        "babelea-demo-model",
        "p22-w3a",
        tpl_digest,
        1,
        4096,
    );
    window.context_epoch = store.context_epoch();
    window.append_admitted_turn(RetainedTurn {
        turn_number: 1,
        request_id: String::from("demo-req-1"),
        attempt: 1,
        payload: rendered.final_prompt.clone(),
        token_ids: rendered.tokenization.ids.clone(),
        template_digest: String::from(tpl_digest),
        summarized: false,
    });
    let l4_proof = verify_context_membership_for_turn(
        &store,
        &fact_log,
        0,
        &window,
        &rev.event.fact_id,
        rev.rev_digest(),
        64,
    );

    println!(
        "{{\"budget\":{},\"provenance_uri\":{},\"manifest_digest\":{},\"l3_state\":{},\"l3_assurance\":{},\"l4_present\":{},\"l4_assurance\":{},\"l4_reason\":{},\"total_tokens\":{}}}",
        budget,
        json_esc(&prov_uri),
        json_esc(&prepared.manifest.manifest_digest),
        json_esc(admitted.state.as_str()),
        json_esc(admitted.assurance.as_str()),
        l4_proof.present,
        json_esc(l4_proof.assurance.as_str()),
        json_esc(l4_proof.reason.as_str()),
        rendered.total_tokens
    );
    0
}
