//! Phase 22 (`#187 P22-W2`): Multi-Turn `L4_CONTEXT_PRESENT` Verification & Babelea KV-Delta Guard.
//!
//! Verifies that a previously admitted atomic fact span (`L3_ADMITTED`) still survives
//! verbatim inside the active `ConversationWindow` on Turn `t` under:
//! - current `context_epoch` and `permission_epoch`,
//! - active (unretracted, unpurged) bi-temporal revision at `AsOf(valid_at, None, scope)`,
//! - matching `model_id`, `backend_revision`, and `template_digest`,
//! - non-summarized retained turn (`!rt.summarized`),
//! - tamper-resistant payload SHA-256 and exact token-ID digest verification,
//! - valid byte span covering the active revision's `entity` and `value`,
//! - post-addition sliding-window retention (`abs_fact_token_start >= prefix_token_overflow`).
//!
//! Compatible with `#![forbid(unsafe_code)]` and `wasm32-unknown-unknown`.

use std::collections::HashSet;

use super::crypto_digest::{compute_token_digest, sha256_hex};
use super::factlog::AuthoritativeFactLog;
use super::receipt_store::ReceiptStore;
use super::types::*;

/// Tracked multi-turn conversation window for `L4_CONTEXT_PRESENT` survival proofs.
#[derive(Clone, Debug)]
pub struct ConversationWindow {
    pub scope: String,
    pub model_id: String,
    pub backend_revision: String,
    pub template_digest: String,
    pub permission_epoch: u64,
    pub context_epoch: u64,
    pub context_window_limit_tokens: usize,
    pub turns: Vec<RetainedTurn>,
    pub last_transition_reason: ContextInvalidationReason,
}

impl ConversationWindow {
    pub fn new(
        scope: impl Into<String>,
        model_id: impl Into<String>,
        backend_revision: impl Into<String>,
        template_digest: impl Into<String>,
        permission_epoch: u64,
        context_window_limit_tokens: usize,
    ) -> Self {
        Self {
            scope: scope.into(),
            model_id: model_id.into(),
            backend_revision: backend_revision.into(),
            template_digest: template_digest.into(),
            permission_epoch,
            context_epoch: 0,
            context_window_limit_tokens,
            turns: Vec::new(),
            last_transition_reason: ContextInvalidationReason::None,
        }
    }

    /// Returns the total number of token IDs currently retained across all turns.
    pub fn total_retained_tokens(&self) -> usize {
        self.turns
            .iter()
            .fold(0usize, |acc, rt| acc.saturating_add(rt.token_ids.len()))
    }

    /// Appends a retained turn to the conversation window.
    pub fn append_admitted_turn(&mut self, turn: RetainedTurn) {
        self.turns.push(turn);
    }

    /// Marks every turn with `turn_number <= up_to_turn` as summarized (`PreCompact`)
    /// and records `ContextInvalidationReason::HistorySummarization`.
    pub fn summarize_history(&mut self, up_to_turn: usize) {
        for turn in &mut self.turns {
            if turn.turn_number <= up_to_turn {
                turn.summarized = true;
            }
        }
        self.last_transition_reason = ContextInvalidationReason::HistorySummarization;
    }

    /// Advances `context_epoch`, records `reason`, and optionally updates model, template,
    /// or permission epoch metadata.
    pub fn trigger_context_transition(
        &mut self,
        reason: ContextInvalidationReason,
        new_model_id: Option<&str>,
        new_template_digest: Option<&str>,
        new_permission_epoch: Option<u64>,
    ) {
        self.context_epoch = self.context_epoch.saturating_add(1);
        self.last_transition_reason = reason;
        if let Some(m) = new_model_id {
            self.model_id = m.to_string();
        }
        if let Some(t) = new_template_digest {
            self.template_digest = t.to_string();
        }
        if let Some(ep) = new_permission_epoch {
            self.permission_epoch = ep;
        }
    }
}

fn missing_proof(
    fact_id: &str,
    rev_digest: &str,
    assurance: AssuranceLevel,
    reason: ContextInvalidationReason,
    source_request_id: String,
) -> ContextMembershipProof {
    ContextMembershipProof {
        fact_id: fact_id.to_string(),
        rev_digest: rev_digest.to_string(),
        present: false,
        assurance,
        reason,
        source_request_id,
        must_resupply_full: true,
    }
}

/// Verifies whether `(fact_id, current_rev_digest)` is provably `L4_CONTEXT_PRESENT`
/// in `win` for an upcoming turn that will append `proposed_turn_tokens`.
pub fn verify_context_membership_for_turn(
    store: &ReceiptStore,
    log: &AuthoritativeFactLog,
    valid_at: i64,
    win: &ConversationWindow,
    fact_id: &str,
    current_rev_digest: &str,
    proposed_turn_tokens: usize,
) -> ContextMembershipProof {
    // 1. Live context & permission epoch checks.
    if win.context_epoch < store.context_epoch() {
        let reason = if win.last_transition_reason != ContextInvalidationReason::None {
            win.last_transition_reason
        } else {
            ContextInvalidationReason::ContextShift
        };
        return missing_proof(
            fact_id,
            current_rev_digest,
            AssuranceLevel::L0Estimated,
            reason,
            String::new(),
        );
    }

    if win.permission_epoch != store.scope_permission_epoch(&win.scope)
        || win.permission_epoch != log.scope_epoch(&win.scope)
    {
        return missing_proof(
            fact_id,
            current_rev_digest,
            AssuranceLevel::L0Estimated,
            ContextInvalidationReason::PermissionChange,
            String::new(),
        );
    }

    // 2. Purge check.
    if log.is_fact_purged(&win.scope, fact_id) {
        return missing_proof(
            fact_id,
            current_rev_digest,
            AssuranceLevel::L0Estimated,
            ContextInvalidationReason::FactRevisionOrRetraction,
            String::new(),
        );
    }

    // 3. Active revision check at AsOf(valid_at, None, &win.scope).
    let mut active_rev: Option<FactRevision> = None;
    for slot in log.resolve_slots_as_of(valid_at, None, &win.scope).unwrap_or_default() {
        if slot.status != SlotStatus::Active {
            continue;
        }
        for winner in slot.winners {
            if winner.event.fact_id == fact_id && winner.rev_digest() == current_rev_digest {
                active_rev = Some(winner);
                break;
            }
        }
        if active_rev.is_some() {
            break;
        }
    }
    let Some(active_rev) = active_rev else {
        return missing_proof(
            fact_id,
            current_rev_digest,
            AssuranceLevel::L0Estimated,
            ContextInvalidationReason::FactRevisionOrRetraction,
            String::new(),
        );
    };

    // 4. Compute tamper-resistant per-turn starting offsets & post-addition window overflow.
    let mut turn_starts = Vec::with_capacity(win.turns.len());
    let mut prior_total = 0usize;
    for rt in &win.turns {
        turn_starts.push(prior_total);
        let effective_len = match store.get(&rt.request_id, rt.attempt) {
            Some(rec) => rt.token_ids.len().max(rec.manifest.total_tokens),
            None => rt.token_ids.len(),
        };
        prior_total = prior_total.saturating_add(effective_len);
    }

    let post_add = prior_total.saturating_add(proposed_turn_tokens);
    let prefix_token_overflow = if win.context_window_limit_tokens > 0 {
        post_add.saturating_sub(win.context_window_limit_tokens)
    } else {
        0
    };

    // 5. Inspect retained turns from newest to oldest so a re-supplied turn supersedes
    //    an earlier evicted or summarized copy.
    let mut best_failure: Option<(AssuranceLevel, ContextInvalidationReason, String)> = None;
    let mut record_failure = |assurance: AssuranceLevel,
                              reason: ContextInvalidationReason,
                              req_id: &str| {
        if best_failure.is_none() {
            best_failure = Some((assurance, reason, req_id.to_string()));
        }
    };

    for (idx, rt) in win.turns.iter().enumerate().rev() {
        let Some(rec) = store.get(&rt.request_id, rt.attempt) else {
            continue;
        };

        // Locate matching fact_id in receipt's admitted_facts or manifest's group_spans.
        let matching_admitted = rec
            .admitted_facts
            .iter()
            .find(|af| af.fact_id == fact_id);

        let Some(af) = matching_admitted else {
            // If the receipt never reached L3Admitted (e.g. L2 cap), check manifest group_spans
            // so we surface InsufficientAssurance instead of NotPreviouslyAdmitted.
            if rec
                .manifest
                .group_spans
                .iter()
                .any(|gs| gs.fact_id == fact_id)
            {
                record_failure(
                    rec.assurance,
                    ContextInvalidationReason::InsufficientAssurance,
                    &rt.request_id,
                );
            }
            continue;
        };

        if af.rev_digest != current_rev_digest {
            record_failure(
                rec.assurance,
                ContextInvalidationReason::FactRevisionOrRetraction,
                &rt.request_id,
            );
            continue;
        }

        if rec.state != ReceiptState::Admitted
            || rec.assurance < AssuranceLevel::L3Admitted
            || !rec.manifest.tokenizer_exact
        {
            record_failure(
                rec.assurance,
                ContextInvalidationReason::InsufficientAssurance,
                &rt.request_id,
            );
            continue;
        }

        if rec.manifest.scope != win.scope || rec.manifest.permission_epoch != win.permission_epoch
        {
            record_failure(
                rec.assurance,
                ContextInvalidationReason::PermissionChange,
                &rt.request_id,
            );
            continue;
        }

        if rec.manifest.context_epoch != win.context_epoch {
            let reason = if win.last_transition_reason != ContextInvalidationReason::None {
                win.last_transition_reason
            } else {
                ContextInvalidationReason::ContextShift
            };
            record_failure(rec.assurance, reason, &rt.request_id);
            continue;
        }

        if rec.manifest.model_id != win.model_id
            || rec.manifest.backend_revision != win.backend_revision
        {
            record_failure(
                rec.assurance,
                ContextInvalidationReason::ModelChange,
                &rt.request_id,
            );
            continue;
        }

        if rt.template_digest != win.template_digest {
            record_failure(
                rec.assurance,
                ContextInvalidationReason::TemplateChange,
                &rt.request_id,
            );
            continue;
        }

        if rt.summarized {
            record_failure(
                rec.assurance,
                ContextInvalidationReason::HistorySummarization,
                &rt.request_id,
            );
            continue;
        }

        let payload_digest = sha256_hex(rt.payload.as_bytes());
        if payload_digest != rec.manifest.payload_sha256 {
            record_failure(
                rec.assurance,
                ContextInvalidationReason::ContextShift,
                &rt.request_id,
            );
            continue;
        }

        let tok_digest = compute_token_digest(&rec.manifest.tokenizer_id, &rt.token_ids);
        if tok_digest != rec.manifest.complete_token_digest {
            record_failure(
                rec.assurance,
                ContextInvalidationReason::ContextShift,
                &rt.request_id,
            );
            continue;
        }

        let Some(span_text) = rt.payload.get(af.byte_start..af.byte_end) else {
            record_failure(
                rec.assurance,
                ContextInvalidationReason::ContextShift,
                &rt.request_id,
            );
            continue;
        };

        if !span_text.contains(&active_rev.event.entity)
            || !span_text.contains(&active_rev.event.value)
        {
            record_failure(
                rec.assurance,
                ContextInvalidationReason::ContextShift,
                &rt.request_id,
            );
            continue;
        }

        let abs_fact_token_start = turn_starts[idx].saturating_add(af.token_start);
        if abs_fact_token_start < prefix_token_overflow {
            record_failure(
                rec.assurance,
                ContextInvalidationReason::SlidingWindowEviction,
                &rt.request_id,
            );
            continue;
        }

        return ContextMembershipProof {
            fact_id: fact_id.to_string(),
            rev_digest: current_rev_digest.to_string(),
            present: true,
            assurance: AssuranceLevel::L4ContextPresent,
            reason: ContextInvalidationReason::None,
            source_request_id: rt.request_id.clone(),
            must_resupply_full: false,
        };
    }

    if let Some((assurance, reason, source_request_id)) = best_failure {
        missing_proof(
            fact_id,
            current_rev_digest,
            assurance,
            reason,
            source_request_id,
        )
    } else {
        missing_proof(
            fact_id,
            current_rev_digest,
            AssuranceLevel::L0Estimated,
            ContextInvalidationReason::NotPreviouslyAdmitted,
            String::new(),
        )
    }
}

/// Partitions `candidates` into safely omitted `L4_CONTEXT_PRESENT` facts, mandatory
/// full re-supply groups (for previously pinned facts whose `L4` proof failed), and
/// genuinely fresh delta groups.
pub fn plan_babelea_turn_delta(
    store: &ReceiptStore,
    log: &AuthoritativeFactLog,
    valid_at: i64,
    win: &ConversationWindow,
    pinned_turn1_facts: &[(String, String)],
    candidates: &[AtomicFactGroup],
    proposed_turn_tokens: usize,
) -> BabeleaKvDeltaPlan {
    let pinned_ids: HashSet<&str> = pinned_turn1_facts
        .iter()
        .map(|(fid, _)| fid.as_str())
        .collect();

    let mut safely_omitted_l4_facts = Vec::new();
    let mut mandatory_resupply_groups = Vec::new();
    let mut fresh_delta_groups = Vec::new();

    for cand in candidates {
        let proof = verify_context_membership_for_turn(
            store,
            log,
            valid_at,
            win,
            &cand.fact_id,
            &cand.rev_digest,
            proposed_turn_tokens,
        );
        if proof.present && proof.assurance == AssuranceLevel::L4ContextPresent {
            safely_omitted_l4_facts.push((cand.fact_id.clone(), cand.rev_digest.clone()));
        } else if pinned_ids.contains(cand.fact_id.as_str()) {
            let mut forced = cand.clone();
            forced.mandatory = true;
            mandatory_resupply_groups.push((forced, proof.reason));
        } else {
            fresh_delta_groups.push(cand.clone());
        }
    }

    BabeleaKvDeltaPlan {
        safely_omitted_l4_facts,
        mandatory_resupply_groups,
        fresh_delta_groups,
    }
}
