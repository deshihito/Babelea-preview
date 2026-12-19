//! Phase 22 (`#188 P22-W3a`): Zero-dependency MCP / JSON-RPC 2.0 Uketori RPC tools.
//!
//! Exposes four JSON-RPC 2.0 / MCP handlers:
//! - `uketori_prepare` / `babelea/uketori_prepare`
//! - `uketori_admit` / `babelea/uketori_admit`
//! - `uketori_verify_l4` / `babelea/uketori_verify_l4`
//! - `uketori_bench` / `babelea/uketori_bench`

use super::{obj, tool_schema, JsonVal};
use crate::tokenizer::Tokenizer;
use crate::uketori::bench8::run_uketori_falsification_benchmarks;
use crate::uketori::closure_render::{select_and_render_closed, BabeleaTokenizerExactAdapter};
use crate::uketori::context_l4::{verify_context_membership_for_turn, ConversationWindow};
use crate::uketori::crypto_digest::{
    compute_l2_timings_witness, compute_l3_hmac_witness, compute_token_digest,
};
use crate::uketori::factlog::{group_from_revision, AuthoritativeFactLog};
use crate::uketori::receipt_store::ReceiptStore;
use crate::uketori::types::{
    AssuranceLevel, BudgetSpec, ConsumerAttestation, EvidenceCandidate, FactEvent, FormatKind,
    OpKind, Polarity, ReceiptState, RenderRequest, RetainedTurn, SelectionPolicy,
};
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

const DEFAULT_UKETORI_BUDGET: usize = 256;
const DEFAULT_UKETORI_SCOPE: &str = "default";
const DEFAULT_UKETORI_MODEL_ID: &str = "babelea-local";
const DEFAULT_UKETORI_BACKEND_REV: &str = "p22-w3a";
const DEFAULT_UKETORI_TEMPLATE_DIGEST: &str = "tpl-babelea-uketori-v1";
const DEFAULT_UKETORI_HMAC_KEY: &[u8] = b"babelea-uketori-dev-session-key!";

struct PreparedRenderEntry {
    final_prompt: String,
    token_ids: Vec<u32>,
}

struct SessionUketoriState {
    fact_log: AuthoritativeFactLog,
    receipt_store: ReceiptStore,
    prepared_renders: BTreeMap<(String, u64), PreparedRenderEntry>,
    retained_turns: Vec<RetainedTurn>,
}

impl SessionUketoriState {
    fn new() -> Self {
        Self {
            fact_log: AuthoritativeFactLog::new(),
            receipt_store: ReceiptStore::new(DEFAULT_UKETORI_HMAC_KEY.to_vec())
                .expect("32-byte session HMAC key satisfies MIN_ATTESTATION_KEY_BYTES"),
            prepared_renders: BTreeMap::new(),
            retained_turns: Vec::new(),
        }
    }
}

fn session_state() -> &'static Mutex<SessionUketoriState> {
    static STATE: OnceLock<Mutex<SessionUketoriState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(SessionUketoriState::new()))
}

/// Return JSON-RPC / MCP tool schemas for the 4 Phase 22 Uketori delivery-assurance tools.
pub fn uketori_tool_schemas() -> Vec<JsonVal> {
    vec![
        tool_schema(
            "uketori_prepare",
            "Append authoritative facts, render a closure-preserving exact-tokenized prompt, and prepare an immutable L1_TOKENIZED Uketori delivery receipt.",
            vec![
                ("request_id", "string", "Unique delivery request identifier."),
                ("query", "string", "User query string."),
                (
                    "facts",
                    "array",
                    "Array of fact objects: {fact_id, entity, attribute, value, unit, exception, scope}.",
                ),
                (
                    "budget",
                    "integer",
                    "Optional added evidence token budget (default 256).",
                ),
            ],
            &["request_id", "query", "facts"],
        ),
        tool_schema(
            "uketori_admit",
            "Verify an L3 HMAC-SHA256 consumer delivery witness (or observe L2 timings) against a previously prepared Uketori receipt.",
            vec![
                ("request_id", "string", "Prepared request identifier."),
                ("attempt", "integer", "Attempt number (default 1)."),
                ("adapter_id", "string", "Consumer adapter identifier."),
                (
                    "assurance",
                    "string",
                    "Claimed assurance tier: L3_ADMITTED (default) or L2_TIMINGS_OBSERVED.",
                ),
                ("tokenizer_id", "string", "Consumer tokenizer identifier."),
                (
                    "accepted_token_digest",
                    "string",
                    "64-char hex digest of accepted post-template tokens.",
                ),
                (
                    "accepted_token_count",
                    "integer",
                    "Number of accepted tokens.",
                ),
                (
                    "accepted_byte_len",
                    "integer",
                    "Accepted UTF-8 payload byte length.",
                ),
                (
                    "server_truncated",
                    "boolean",
                    "Whether the consumer truncated the prompt.",
                ),
                (
                    "permission_epoch",
                    "integer",
                    "Active permission epoch (default 1).",
                ),
                (
                    "context_epoch",
                    "integer",
                    "Active context epoch (default 1).",
                ),
                (
                    "witness_digest",
                    "string",
                    "64-char hex HMAC-SHA256 L3 witness digest (required for L3_ADMITTED).",
                ),
            ],
            &["request_id"],
        ),
        tool_schema(
            "uketori_verify_l4",
            "Verify L4_CONTEXT_PRESENT survival membership for a previously admitted fact revision inside the active conversation window.",
            vec![
                ("fact_id", "string", "Fact identifier to verify."),
                ("rev_digest", "string", "Expected committed fact revision digest."),
                (
                    "proposed_turn_tokens",
                    "integer",
                    "Token count of the proposed upcoming turn.",
                ),
                (
                    "window_limit_tokens",
                    "integer",
                    "Context window hard token limit.",
                ),
            ],
            &["fact_id", "rev_digest", "proposed_turn_tokens", "window_limit_tokens"],
        ),
        tool_schema(
            "uketori_bench",
            "Run the 8-suite Phase 22 Uketori falsification benchmark suite and return structured pass/violation metrics.",
            vec![],
            &[],
        ),
    ]
}

/// Whether `method` names one of the Phase 22 Uketori JSON-RPC / MCP methods.
pub fn is_uketori_rpc_method(method: &str) -> bool {
    matches!(
        method,
        "uketori_prepare"
            | "babelea/uketori_prepare"
            | "uketori_admit"
            | "babelea/uketori_admit"
            | "uketori_verify_l4"
            | "babelea/uketori_verify_l4"
            | "uketori_bench"
            | "babelea/uketori_bench"
    )
}

/// Dispatch helper returning `None` when `name` is not a Phase 22 Uketori tool.
pub fn try_dispatch_uketori_tool<T: Tokenizer>(
    tokenizer: &T,
    name: &str,
    args: &JsonVal,
) -> Option<Result<JsonVal, String>> {
    match name {
        "uketori_prepare" | "babelea/uketori_prepare" => {
            Some(handle_uketori_prepare(tokenizer, args))
        }
        "uketori_admit" | "babelea/uketori_admit" => Some(handle_uketori_admit(args)),
        "uketori_verify_l4" | "babelea/uketori_verify_l4" => Some(handle_uketori_verify_l4(args)),
        "uketori_bench" | "babelea/uketori_bench" => Some(handle_uketori_bench()),
        _ => None,
    }
}

fn handle_uketori_prepare<T: Tokenizer>(
    tokenizer: &T,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    let request_id = args
        .get("request_id")
        .and_then(JsonVal::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "missing non-empty string field 'request_id'".to_string())?;
    let query = args
        .get("query")
        .and_then(JsonVal::as_str)
        .ok_or_else(|| "missing string field 'query'".to_string())?;
    let facts_arr = args
        .get("facts")
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| "missing array field 'facts'".to_string())?;
    let budget_tokens = args
        .get("budget")
        .and_then(JsonVal::as_usize)
        .unwrap_or(DEFAULT_UKETORI_BUDGET);
    let attempt = args.get("attempt").and_then(JsonVal::as_u64).unwrap_or(1);

    let mut guard = session_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let mut candidates = Vec::with_capacity(facts_arr.len());
    let mut prepared_scope = String::from(DEFAULT_UKETORI_SCOPE);
    for (idx, item) in facts_arr.iter().enumerate() {
        let fact_id = item
            .get("fact_id")
            .and_then(JsonVal::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("facts[{idx}] missing non-empty 'fact_id'"))?;
        let entity = item
            .get("entity")
            .and_then(JsonVal::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("entity")
            .to_string();
        let attribute = item
            .get("attribute")
            .and_then(JsonVal::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("value")
            .to_string();
        let value = item
            .get("value")
            .and_then(JsonVal::as_str)
            .unwrap_or("")
            .to_string();
        let unit = item
            .get("unit")
            .and_then(JsonVal::as_str)
            .unwrap_or("")
            .to_string();
        let exception = item
            .get("exception")
            .and_then(JsonVal::as_str)
            .unwrap_or("")
            .to_string();
        let scope = item
            .get("scope")
            .and_then(JsonVal::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_UKETORI_SCOPE)
            .to_string();
        if idx == 0 {
            prepared_scope = scope.clone();
        }

        let raw_source = format!("{entity} {attribute} = {value} {unit}");
        let byte_len = raw_source.len() as i64;
        let event = FactEvent {
            fact_id: fact_id.to_string(),
            op: OpKind::Assert,
            entity,
            attribute,
            value: value.clone(),
            canonical_decimal: value,
            unit,
            polarity: Polarity::Affirmative,
            exception,
            byte_span: [0, byte_len],
            raw_source,
            scope: scope.clone(),
            permission_epoch: guard.fact_log.scope_epoch(&scope),
            valid_from: 0,
            valid_to: 100,
            ..FactEvent::default()
        };
        let client_ev_id = format!("{request_id}:{attempt}:{idx}");
        let rev = guard
            .fact_log
            .append(&client_ev_id, event)
            .map_err(|e| format!("fact_log append failed for facts[{idx}]: {e}"))?;
        let group = group_from_revision(&rev, false);
        candidates.push(EvidenceCandidate {
            group,
            utility: 1.0,
            valid_from: 0,
            critical_edge_anchor: false,
        });
    }

    let adapter = BabeleaTokenizerExactAdapter::new(tokenizer);
    let render_req = RenderRequest {
        system_prompt: String::from("You are a grounded assistant."),
        user_query: query.to_string(),
        format: FormatKind::Adaptive,
        budget: BudgetSpec::tokens(budget_tokens),
        notice: String::new(),
        always_include_notice: false,
    };
    let rendered = select_and_render_closed(
        &adapter,
        &render_req,
        &candidates,
        &SelectionPolicy::default(),
    )
    .map_err(|e| format!("select_and_render_closed failed: {e}"))?;

    let snapshot_seq = guard.fact_log.head_seq();
    let ctx_epoch = guard.receipt_store.context_epoch();
    let SessionUketoriState {
        ref fact_log,
        ref mut receipt_store,
        ref mut prepared_renders,
        ..
    } = *guard;
    let receipt = receipt_store
        .prepare(
            fact_log,
            request_id,
            attempt,
            snapshot_seq,
            0,
            &prepared_scope,
            ctx_epoch,
            DEFAULT_UKETORI_MODEL_ID,
            DEFAULT_UKETORI_BACKEND_REV,
            &rendered,
        )
        .map_err(|e| format!("receipt_store.prepare failed: {e}"))?;

    prepared_renders.insert(
        (request_id.to_string(), attempt),
        PreparedRenderEntry {
            final_prompt: rendered.final_prompt.clone(),
            token_ids: rendered.tokenization.ids.clone(),
        },
    );

    let admitted_ids: Vec<JsonVal> = rendered
        .admitted_groups
        .iter()
        .map(|g| JsonVal::Str(g.fact_id.clone()))
        .collect();
    let rev_digests: Vec<JsonVal> = rendered
        .admitted_groups
        .iter()
        .map(|g| JsonVal::Str(g.rev_digest.clone()))
        .collect();

    Ok(obj(vec![
        ("request_id", JsonVal::Str(request_id.to_string())),
        ("attempt", JsonVal::UInt(attempt)),
        (
            "manifest_digest",
            JsonVal::Str(receipt.manifest.manifest_digest.clone()),
        ),
        (
            "token_digest",
            JsonVal::Str(rendered.tokenization.complete_token_digest.clone()),
        ),
        ("total_tokens", JsonVal::UInt(rendered.total_tokens as u64)),
        (
            "payload_byte_len",
            JsonVal::UInt(receipt.manifest.payload_byte_len as u64),
        ),
        (
            "tokenizer_id",
            JsonVal::Str(receipt.manifest.tokenizer_id.clone()),
        ),
        (
            "assurance",
            JsonVal::Str(AssuranceLevel::L1Tokenized.as_str().to_string()),
        ),
        ("final_prompt", JsonVal::Str(rendered.final_prompt)),
        ("admitted_fact_ids", JsonVal::Arr(admitted_ids)),
        ("rev_digests", JsonVal::Arr(rev_digests)),
    ]))
}

fn handle_uketori_admit(args: &JsonVal) -> Result<JsonVal, String> {
    let request_id = args
        .get("request_id")
        .and_then(JsonVal::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "missing non-empty string field 'request_id'".to_string())?;
    let attempt = args.get("attempt").and_then(JsonVal::as_u64).unwrap_or(1);
    let adapter_id = args
        .get("adapter_id")
        .and_then(JsonVal::as_str)
        .unwrap_or("mcp-consumer");
    let assurance_str = args
        .get("assurance")
        .and_then(JsonVal::as_str)
        .unwrap_or("L3_ADMITTED");
    let assurance = match assurance_str {
        "L2_TIMINGS_OBSERVED" | "L2" => AssuranceLevel::L2TimingsObserved,
        "L3_ADMITTED" | "L3" => AssuranceLevel::L3Admitted,
        other => {
            return Err(format!(
                "unsupported assurance '{other}': expected L3_ADMITTED or L2_TIMINGS_OBSERVED"
            ));
        }
    };

    let mut guard = session_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let existing_manifest = guard
        .receipt_store
        .get(request_id, attempt)
        .map(|r| r.manifest.clone());

    let tokenizer_id = args
        .get("tokenizer_id")
        .and_then(JsonVal::as_str)
        .map(String::from)
        .or_else(|| existing_manifest.as_ref().map(|m| m.tokenizer_id.clone()))
        .unwrap_or_else(|| String::from("babelea-exact"));
    let accepted_token_digest = match args.get("accepted_token_digest").and_then(JsonVal::as_str) {
        Some(s) if !s.is_empty() => s.to_string(),
        _ => existing_manifest
            .as_ref()
            .map(|m| m.complete_token_digest.clone())
            .unwrap_or_else(|| compute_token_digest(&tokenizer_id, &[])),
    };
    let accepted_token_count = args
        .get("accepted_token_count")
        .and_then(JsonVal::as_usize)
        .or_else(|| existing_manifest.as_ref().map(|m| m.total_tokens))
        .unwrap_or(0);
    let accepted_byte_len = args
        .get("accepted_byte_len")
        .and_then(JsonVal::as_usize)
        .or_else(|| existing_manifest.as_ref().map(|m| m.payload_byte_len))
        .unwrap_or(0);
    let server_truncated = args
        .get("server_truncated")
        .and_then(JsonVal::as_bool)
        .unwrap_or(false);
    let permission_epoch = args
        .get("permission_epoch")
        .and_then(JsonVal::as_u64)
        .or_else(|| existing_manifest.as_ref().map(|m| m.permission_epoch))
        .unwrap_or(1);
    let context_epoch = args
        .get("context_epoch")
        .and_then(JsonVal::as_u64)
        .or_else(|| existing_manifest.as_ref().map(|m| m.context_epoch))
        .unwrap_or(1);
    let explicit_witness = args.get("witness_digest").and_then(JsonVal::as_str);

    let mut attestation = ConsumerAttestation {
        adapter_id: adapter_id.to_string(),
        request_id: request_id.to_string(),
        attempt,
        assurance,
        tokenizer_id,
        accepted_token_digest,
        accepted_token_count,
        accepted_byte_len,
        server_truncated,
        permission_epoch,
        context_epoch,
        witness_digest: explicit_witness.unwrap_or("").to_string(),
    };

    if explicit_witness.is_none() {
        attestation.witness_digest = match assurance {
            AssuranceLevel::L3Admitted => {
                compute_l3_hmac_witness(DEFAULT_UKETORI_HMAC_KEY, &attestation)
            }
            AssuranceLevel::L2TimingsObserved => compute_l2_timings_witness(&attestation),
            _ => String::new(),
        };
    }

    let SessionUketoriState {
        ref fact_log,
        ref mut receipt_store,
        ref prepared_renders,
        ref mut retained_turns,
    } = *guard;
    let require_l3 = assurance == AssuranceLevel::L3Admitted;
    let receipt = receipt_store
        .admit_with_attestation(fact_log, &attestation, require_l3)
        .map_err(|e| format!("receipt_store.admit_with_attestation failed: {e}"))?;

    if receipt.state == ReceiptState::Admitted {
        let already_retained = retained_turns
            .iter()
            .any(|rt| rt.request_id == request_id && rt.attempt == attempt);
        if !already_retained {
            if let Some(entry) = prepared_renders.get(&(request_id.to_string(), attempt)) {
                let next_turn = retained_turns.len() + 1;
                retained_turns.push(RetainedTurn {
                    turn_number: next_turn,
                    request_id: request_id.to_string(),
                    attempt,
                    payload: entry.final_prompt.clone(),
                    token_ids: entry.token_ids.clone(),
                    template_digest: String::from(DEFAULT_UKETORI_TEMPLATE_DIGEST),
                    summarized: false,
                });
            }
        }
    }

    Ok(obj(vec![
        ("request_id", JsonVal::Str(receipt.manifest.request_id)),
        ("attempt", JsonVal::UInt(receipt.manifest.attempt)),
        ("state", JsonVal::Str(receipt.state.as_str().to_string())),
        (
            "assurance",
            JsonVal::Str(receipt.assurance.as_str().to_string()),
        ),
        (
            "admitted_count",
            JsonVal::UInt(receipt.admitted_facts.len() as u64),
        ),
        (
            "invalidation_reason",
            JsonVal::Str(receipt.invalidation_reason),
        ),
    ]))
}

fn handle_uketori_verify_l4(args: &JsonVal) -> Result<JsonVal, String> {
    let fact_id = args
        .get("fact_id")
        .and_then(JsonVal::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "missing non-empty string field 'fact_id'".to_string())?;
    let rev_digest = args
        .get("rev_digest")
        .and_then(JsonVal::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "missing non-empty string field 'rev_digest'".to_string())?;
    let proposed_turn_tokens = args
        .get("proposed_turn_tokens")
        .and_then(JsonVal::as_usize)
        .ok_or_else(|| "missing integer field 'proposed_turn_tokens'".to_string())?;
    let window_limit_tokens = args
        .get("window_limit_tokens")
        .and_then(JsonVal::as_usize)
        .ok_or_else(|| "missing integer field 'window_limit_tokens'".to_string())?;
    let scope = args
        .get("scope")
        .and_then(JsonVal::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_UKETORI_SCOPE);

    let guard = session_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let perm_epoch = guard.fact_log.scope_epoch(scope);
    let mut window = ConversationWindow::new(
        scope,
        DEFAULT_UKETORI_MODEL_ID,
        DEFAULT_UKETORI_BACKEND_REV,
        DEFAULT_UKETORI_TEMPLATE_DIGEST,
        perm_epoch,
        window_limit_tokens,
    );
    window.context_epoch = guard.receipt_store.context_epoch();
    for rt in &guard.retained_turns {
        window.append_admitted_turn(rt.clone());
    }

    let proof = verify_context_membership_for_turn(
        &guard.receipt_store,
        &guard.fact_log,
        0,
        &window,
        fact_id,
        rev_digest,
        proposed_turn_tokens,
    );

    Ok(obj(vec![
        ("fact_id", JsonVal::Str(proof.fact_id)),
        ("rev_digest", JsonVal::Str(proof.rev_digest)),
        ("present", JsonVal::Bool(proof.present)),
        (
            "assurance",
            JsonVal::Str(proof.assurance.as_str().to_string()),
        ),
        (
            "reason",
            JsonVal::Str(proof.reason.as_str().to_string()),
        ),
        (
            "source_request_id",
            JsonVal::Str(proof.source_request_id),
        ),
        ("must_resupply_full", JsonVal::Bool(proof.must_resupply_full)),
    ]))
}

fn handle_uketori_bench() -> Result<JsonVal, String> {
    let report = run_uketori_falsification_benchmarks();
    let suites: Vec<JsonVal> = report
        .suites
        .into_iter()
        .map(|s| {
            obj(vec![
                ("suite_id", JsonVal::UInt(s.suite_id as u64)),
                ("name", JsonVal::Str(s.name.to_string())),
                ("passed", JsonVal::Bool(s.passed)),
                (
                    "uketori_violations",
                    JsonVal::UInt(s.uketori_violations as u64),
                ),
                (
                    "baseline_violations",
                    JsonVal::UInt(s.baseline_violations as u64),
                ),
                ("total_cases", JsonVal::UInt(s.total_cases as u64)),
            ])
        })
        .collect();

    Ok(obj(vec![
        ("all_passed", JsonVal::Bool(report.all_passed)),
        ("suite_count", JsonVal::UInt(suites.len() as u64)),
        ("suites", JsonVal::Arr(suites)),
    ]))
}
