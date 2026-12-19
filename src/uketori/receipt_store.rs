//! Two-Phase Delivery `ReceiptStore` enforcing the 6 formal receipt properties
//! and CRC32-framed journal recovery (`#186 P22-SW6a`).
//!
//! Compatible with `#![forbid(unsafe_code)]`, `wasm32-unknown-unknown`, and `0` external crates.

use std::collections::{BTreeMap, BTreeSet};

use super::crypto_digest::{
    compute_l2_timings_witness, compute_l3_hmac_witness, compute_manifest_digest, ct_eq_bytes,
    sha256_hex,
};
use super::factlog::AuthoritativeFactLog;
use super::types::{
    AdmittedFact, AssuranceLevel, ConsumerAttestation, DeliveryReceipt, FinalManifest, GroupSpan,
    ReceiptState, RenderResult,
};

/// Minimum HMAC key length in bytes required for `L3_ADMITTED` verification.
pub const MIN_ATTESTATION_KEY_BYTES: usize = 16;

const ERR_READ_ONLY: &str = "ErrReadOnlyStore: store opened in read-only mode";

/// Two-Phase Delivery receipt store keyed by `(request_id, attempt)`.
#[derive(Clone, Debug)]
pub struct ReceiptStore {
    hmac_key: Vec<u8>,
    read_only: bool,
    context_epoch: u64,
    scope_epochs: BTreeMap<String, u64>,
    purged_facts: BTreeSet<(String, String)>,
    receipts: BTreeMap<(String, u64), DeliveryReceipt>,
    accepted_attestations: BTreeMap<(String, u64), ConsumerAttestation>,
    latest_attempt: BTreeMap<String, u64>,
}

impl ReceiptStore {
    /// Creates a new keyed `ReceiptStore` capable of `L3_ADMITTED` verification.
    pub fn new(hmac_key: Vec<u8>) -> Result<Self, &'static str> {
        if hmac_key.len() < MIN_ATTESTATION_KEY_BYTES {
            return Err("ErrWeakHmacKey: attestation HMAC key must be at least 16 bytes");
        }
        Ok(Self {
            hmac_key,
            read_only: false,
            context_epoch: 1,
            scope_epochs: BTreeMap::new(),
            purged_facts: BTreeSet::new(),
            receipts: BTreeMap::new(),
            accepted_attestations: BTreeMap::new(),
            latest_attempt: BTreeMap::new(),
        })
    }

    /// Creates an unkeyed `ReceiptStore` allowing `prepare` and `L2` timings receipts only.
    pub fn new_unkeyed_l2() -> Self {
        Self {
            hmac_key: Vec::new(),
            read_only: false,
            context_epoch: 1,
            scope_epochs: BTreeMap::new(),
            purged_facts: BTreeSet::new(),
            receipts: BTreeMap::new(),
            accepted_attestations: BTreeMap::new(),
            latest_attempt: BTreeMap::new(),
        }
    }

    /// Opens or closes read-only mode on the store.
    pub fn set_read_only(&mut self, read_only: bool) {
        self.read_only = read_only;
    }

    /// Returns whether the store is currently in read-only mode.
    #[inline]
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    /// Current monotonic context epoch (starts at `1`).
    #[inline]
    pub fn context_epoch(&self) -> u64 {
        self.context_epoch
    }

    /// Advances the context epoch by 1 and returns the new epoch.
    pub fn advance_context_epoch(&mut self) -> u64 {
        if self.read_only {
            return self.context_epoch;
        }
        self.context_epoch = self.context_epoch.saturating_add(1);
        self.context_epoch
    }

    /// Current known permission epoch for `scope` (minimum `1`).
    pub fn scope_permission_epoch(&self, scope: &str) -> u64 {
        self.scope_epochs.get(scope).copied().unwrap_or(1).max(1)
    }

    /// Retrieves a receipt by `(request_id, attempt)`.
    pub fn get(&self, request_id: &str, attempt: u64) -> Option<&DeliveryReceipt> {
        self.receipts.get(&(request_id.to_string(), attempt))
    }

    /// Returns all receipts in deterministic `(request_id, attempt)` order.
    pub fn all_receipts(&self) -> Vec<&DeliveryReceipt> {
        self.receipts.values().collect()
    }

    /// Phase 1: Prepares an immutable `FinalManifest` and creates a `PREPARED` receipt (`0` admitted facts).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        log: &AuthoritativeFactLog,
        request_id: &str,
        attempt: u64,
        snapshot_seq: u64,
        valid_at: i64,
        scope: &str,
        context_epoch: u64,
        model_id: &str,
        backend_revision: &str,
        rendered: &RenderResult,
    ) -> Result<DeliveryReceipt, &'static str> {
        if self.read_only {
            return Err(ERR_READ_ONLY);
        }
        if request_id.is_empty() {
            return Err("ErrInvalidRequest: request_id must be non-empty");
        }
        if attempt == 0 {
            return Err("ErrInvalidAttempt: attempt must be >= 1");
        }
        if scope.is_empty() {
            return Err("ErrInvalidScope: scope must be non-empty");
        }
        if context_epoch != self.context_epoch {
            return Err("ErrContextEpochMismatch: context_epoch does not match store context_epoch");
        }

        // Sync live permission epoch for this scope from the authoritative factlog.
        let live_scope_epoch = log.scope_epoch(scope).max(1);
        let stored_epoch = self.scope_epochs.get(scope).copied().unwrap_or(1).max(1);
        let effective_epoch = live_scope_epoch.max(stored_epoch);
        self.scope_epochs.insert(scope.to_string(), effective_epoch);

        // Enforce live purge check on every span included in the prepared prompt.
        for span in &rendered.group_spans {
            if log.is_fact_purged(scope, &span.fact_id)
                || self
                    .purged_facts
                    .contains(&(scope.to_string(), span.fact_id.clone()))
            {
                return Err("ErrPurgedFact: cannot prepare receipt containing purged fact");
            }
        }

        let mut manifest = FinalManifest {
            request_id: request_id.to_string(),
            attempt,
            snapshot_seq,
            valid_at,
            scope: scope.to_string(),
            permission_epoch: effective_epoch,
            context_epoch,
            model_id: model_id.to_string(),
            backend_revision: backend_revision.to_string(),
            tokenizer_id: rendered.tokenization.tokenizer_id.clone(),
            tokenizer_exact: rendered.tokenization.exact_model_tokens,
            payload_sha256: sha256_hex(rendered.final_prompt.as_bytes()),
            payload_byte_len: rendered.final_prompt.len(),
            total_tokens: rendered.total_tokens,
            complete_token_digest: rendered.tokenization.complete_token_digest.clone(),
            group_spans: rendered.group_spans.clone(),
            manifest_digest: String::new(),
        };
        manifest.manifest_digest = compute_manifest_digest(&manifest);

        let key = (request_id.to_string(), attempt);
        if let Some(existing) = self.receipts.get(&key) {
            if ct_eq_bytes(
                existing.manifest.manifest_digest.as_bytes(),
                manifest.manifest_digest.as_bytes(),
            ) {
                return Ok(existing.clone());
            }
            return Err("ErrConflictingPrepare: attempt already prepared with different manifest");
        }

        if let Some(&last) = self.latest_attempt.get(request_id) {
            if attempt <= last {
                return Err("ErrAttemptNotMonotonic: attempt must strictly increase");
            }
        }

        let assurance = if rendered.tokenization.exact_model_tokens {
            AssuranceLevel::L1Tokenized
        } else {
            AssuranceLevel::L0Estimated
        };

        let receipt = DeliveryReceipt {
            manifest,
            state: ReceiptState::Prepared,
            assurance,
            adapter_id: String::new(),
            admitted_facts: Vec::new(),
            duplicate_ack_count: 0,
            invalidation_reason: String::new(),
        };

        self.latest_attempt.insert(request_id.to_string(), attempt);
        self.receipts.insert(key, receipt.clone());
        Ok(receipt)
    }

    /// Phase 2: Verifies a consumer attestation (`L2` or HMAC-signed `L3`) and transitions receipt state.
    pub fn admit_with_attestation(
        &mut self,
        log: &AuthoritativeFactLog,
        att: &ConsumerAttestation,
        require_l3: bool,
    ) -> Result<DeliveryReceipt, &'static str> {
        if self.read_only {
            return Err(ERR_READ_ONLY);
        }

        let key = (att.request_id.clone(), att.attempt);
        let (scope, manifest_perm_epoch, manifest_ctx_epoch, current_state, span_ids) = {
            let Some(r) = self.receipts.get(&key) else {
                return Err("ErrUnknownReceipt: no prepared receipt for (request_id, attempt)");
            };
            (
                r.manifest.scope.clone(),
                r.manifest.permission_epoch,
                r.manifest.context_epoch,
                r.state,
                r.manifest
                    .group_spans
                    .iter()
                    .map(|s| s.fact_id.clone())
                    .collect::<Vec<_>>(),
            )
        };

        // Live pre-admit re-check against factlog epochs, store context epoch, and purged facts.
        let live_scope_epoch = log.scope_epoch(&scope).max(1);
        let local_scope_epoch = self.scope_epochs.get(&scope).copied().unwrap_or(1).max(1);
        let effective_epoch = live_scope_epoch.max(local_scope_epoch);
        self.scope_epochs.insert(scope.clone(), effective_epoch);

        if effective_epoch > manifest_perm_epoch {
            if let Some(r) = self.receipts.get_mut(&key) {
                invalidate_receipt(r, "permission_epoch_revoked");
            }
            return Err("ErrEpochRevoked: scope permission epoch advanced before admission");
        }
        if self.context_epoch != manifest_ctx_epoch {
            if let Some(r) = self.receipts.get_mut(&key) {
                invalidate_receipt(r, "context_epoch_shifted");
            }
            return Err("ErrContextEpochShifted: store context epoch changed before admission");
        }
        for fact_id in &span_ids {
            if log.is_fact_purged(&scope, fact_id)
                || self.purged_facts.contains(&(scope.clone(), fact_id.clone()))
            {
                self.purged_facts.insert((scope.clone(), fact_id.clone()));
                if let Some(r) = self.receipts.get_mut(&key) {
                    invalidate_receipt(r, "fact_purged");
                }
                return Err("ErrPurgedFact: referenced fact purged before admission");
            }
        }

        // Reject already invalidated receipts.
        if current_state == ReceiptState::Invalidated {
            return Err("ErrReceiptInvalidated: cannot admit an invalidated receipt");
        }

        // Allow an HMAC-authenticated L3 attestation to upgrade an L2 `UnverifiedSent` receipt,
        // while handling idempotent duplicate ACKs vs conflicting duplicate ACKs.
        let upgrading_l2_to_l3 =
            current_state == ReceiptState::UnverifiedSent && att.assurance == AssuranceLevel::L3Admitted;
        if (current_state == ReceiptState::Admitted || current_state == ReceiptState::UnverifiedSent)
            && !upgrading_l2_to_l3
        {
            let prev_att_opt = self.accepted_attestations.get(&key).cloned();
            let receipt = self.receipts.get_mut(&key).unwrap();
            let same_meta = if let Some(prev_att) = prev_att_opt {
                att.assurance == prev_att.assurance
                    && att.adapter_id == prev_att.adapter_id
                    && att.tokenizer_id == prev_att.tokenizer_id
                    && att.accepted_token_count == prev_att.accepted_token_count
                    && att.accepted_byte_len == prev_att.accepted_byte_len
                    && att.permission_epoch == prev_att.permission_epoch
                    && att.context_epoch == prev_att.context_epoch
                    && att.server_truncated == prev_att.server_truncated
                    && ct_eq_bytes(
                        att.accepted_token_digest.as_bytes(),
                        prev_att.accepted_token_digest.as_bytes(),
                    )
                    && ct_eq_bytes(
                        att.witness_digest.as_bytes(),
                        prev_att.witness_digest.as_bytes(),
                    )
            } else {
                att.assurance == receipt.assurance
                    && att.adapter_id == receipt.adapter_id
                    && att.tokenizer_id == receipt.manifest.tokenizer_id
                    && att.accepted_token_count == receipt.manifest.total_tokens
                    && (att.assurance == AssuranceLevel::L2TimingsObserved
                        || (att.accepted_byte_len == receipt.manifest.payload_byte_len
                            && ct_eq_bytes(
                                att.accepted_token_digest.as_bytes(),
                                receipt.manifest.complete_token_digest.as_bytes(),
                            )))
                    && att.permission_epoch == receipt.manifest.permission_epoch
                    && att.context_epoch == receipt.manifest.context_epoch
                    && !att.server_truncated
            };

            let witness_ok = match att.assurance {
                AssuranceLevel::L3Admitted => {
                    self.hmac_key.len() >= MIN_ATTESTATION_KEY_BYTES
                        && ct_eq_bytes(
                            compute_l3_hmac_witness(&self.hmac_key, att).as_bytes(),
                            att.witness_digest.as_bytes(),
                        )
                }
                AssuranceLevel::L2TimingsObserved => ct_eq_bytes(
                    compute_l2_timings_witness(att).as_bytes(),
                    att.witness_digest.as_bytes(),
                ),
                _ => false,
            };

            if same_meta && witness_ok {
                receipt.duplicate_ack_count = receipt.duplicate_ack_count.saturating_add(1);
                if require_l3 && receipt.assurance != AssuranceLevel::L3Admitted {
                    return Err(
                        "ErrInsufficientAssurance: L2 timings receipt cannot satisfy require_l3",
                    );
                }
                return Ok(receipt.clone());
            }
            return Err("ErrConflictingDuplicateAck: duplicate attestation conflicts with receipt");
        }

        // Epoch consistency check against the attestation itself.
        if att.permission_epoch != manifest_perm_epoch {
            return Err("ErrEpochMismatch: attestation permission_epoch mismatch");
        }
        if att.context_epoch != manifest_ctx_epoch {
            return Err("ErrContextEpochMismatch: attestation context_epoch mismatch");
        }

        let receipt = self.receipts.get_mut(&key).unwrap();

        match att.assurance {
            AssuranceLevel::L3Admitted => {
                if !receipt.manifest.tokenizer_exact {
                    return Err(
                        "ErrL0CannotPromoteToL3: non-exact L0 tokenization cannot promote to L3",
                    );
                }
                if self.hmac_key.len() < MIN_ATTESTATION_KEY_BYTES {
                    return Err(
                        "ErrMissingHmacKey: L3 admission requires HMAC key of at least 16 bytes",
                    );
                }
                let expected_witness = compute_l3_hmac_witness(&self.hmac_key, att);
                if !ct_eq_bytes(expected_witness.as_bytes(), att.witness_digest.as_bytes()) {
                    return Err("ErrInvalidWitness: L3 HMAC witness verification failed");
                }
                if att.server_truncated {
                    invalidate_receipt(receipt, "server_truncated");
                    return Err("ErrServerTruncated: consumer reported server truncation");
                }
                if att.tokenizer_id != receipt.manifest.tokenizer_id {
                    return Err("ErrTokenizerMismatch: attestation tokenizer_id mismatch");
                }
                if att.accepted_byte_len != receipt.manifest.payload_byte_len {
                    return Err("ErrByteLenMismatch: attestation accepted_byte_len mismatch");
                }
                if att.accepted_token_count != receipt.manifest.total_tokens {
                    return Err(
                        "ErrTokenCountMismatch: attestation accepted_token_count mismatch",
                    );
                }
                if !ct_eq_bytes(
                    att.accepted_token_digest.as_bytes(),
                    receipt.manifest.complete_token_digest.as_bytes(),
                ) {
                    return Err(
                        "ErrTokenDigestMismatch: accepted_token_digest mismatch (possible token mutation)",
                    );
                }

                let mut admitted_facts = Vec::new();
                for span in &receipt.manifest.group_spans {
                    if span.complete_atomic_group {
                        admitted_facts.push(AdmittedFact {
                            fact_id: span.fact_id.clone(),
                            rev_digest: span.rev_digest.clone(),
                            byte_start: span.byte_start,
                            byte_end: span.byte_end,
                            token_start: span.token_start,
                            token_end: span.token_end,
                        });
                    }
                }

                receipt.state = ReceiptState::Admitted;
                receipt.assurance = AssuranceLevel::L3Admitted;
                receipt.adapter_id = att.adapter_id.clone();
                receipt.admitted_facts = admitted_facts;
                receipt.invalidation_reason.clear();
                let cloned = receipt.clone();
                self.accepted_attestations.insert(key, att.clone());
                Ok(cloned)
            }
            AssuranceLevel::L2TimingsObserved => {
                let expected_witness = compute_l2_timings_witness(att);
                if !ct_eq_bytes(expected_witness.as_bytes(), att.witness_digest.as_bytes()) {
                    return Err("ErrInvalidWitness: L2 timings witness verification failed");
                }
                if require_l3 {
                    return Err(
                        "ErrInsufficientAssurance: L2 timings receipt cannot satisfy require_l3",
                    );
                }
                if att.server_truncated || att.accepted_token_count != receipt.manifest.total_tokens
                {
                    // On an L3-keyed store, an unauthenticated L2 mismatch must NEVER permanently
                    // invalidate a `Prepared` receipt (preventing spoofed L2 DoS against L3 admission).
                    if self.hmac_key.is_empty() {
                        let reason = if att.server_truncated {
                            "server_truncated"
                        } else {
                            "token_count_mismatch"
                        };
                        invalidate_receipt(receipt, reason);
                    }
                    return Err(
                        "ErrTruncatedOrCountMismatch: L2 timings indicate truncation or count mismatch",
                    );
                }

                receipt.state = ReceiptState::UnverifiedSent;
                receipt.assurance = AssuranceLevel::L2TimingsObserved;
                receipt.adapter_id = att.adapter_id.clone();
                receipt.admitted_facts.clear();
                receipt.invalidation_reason.clear();
                let cloned = receipt.clone();
                self.accepted_attestations.insert(key, att.clone());
                Ok(cloned)
            }
            AssuranceLevel::L0Estimated
            | AssuranceLevel::L1Tokenized
            | AssuranceLevel::L4ContextPresent => {
                Err("ErrInvalidAttestationLevel: consumer attestation must be L2 or L3")
            }
        }
    }

    /// Synchronizes permission epochs and purged facts from `log` and invalidates stale/purged receipts.
    pub fn reconcile_with_factlog(
        &mut self,
        log: &AuthoritativeFactLog,
    ) -> Result<usize, &'static str> {
        if self.read_only {
            return Err(ERR_READ_ONLY);
        }

        for (scope, &epoch) in log.scope_epochs() {
            let entry = self.scope_epochs.entry(scope.clone()).or_insert(1);
            if epoch > *entry {
                *entry = epoch;
            }
        }
        for pair in log.purged_facts() {
            self.purged_facts.insert(pair.clone());
        }

        let mut invalidated = 0usize;
        for receipt in self.receipts.values_mut() {
            if receipt.state == ReceiptState::Invalidated {
                continue;
            }
            let scope_epoch = self
                .scope_epochs
                .get(&receipt.manifest.scope)
                .copied()
                .unwrap_or(1)
                .max(1);
            if scope_epoch > receipt.manifest.permission_epoch {
                invalidate_receipt(receipt, "permission_epoch_revoked");
                invalidated += 1;
                continue;
            }
            if receipt.manifest.context_epoch != self.context_epoch {
                invalidate_receipt(receipt, "context_epoch_shifted");
                invalidated += 1;
                continue;
            }
            let has_purged = receipt.manifest.group_spans.iter().any(|span| {
                self.purged_facts
                    .contains(&(receipt.manifest.scope.clone(), span.fact_id.clone()))
            });
            if has_purged {
                invalidate_receipt(receipt, "fact_purged");
                invalidated += 1;
            }
        }
        Ok(invalidated)
    }

    /// Exports the entire store state as a CRC32-framed line journal.
    pub fn export_journal_bytes(&self) -> Vec<u8> {
        let mut out = String::new();
        push_framed_line(&mut out, &format!("META|{}", self.context_epoch));
        for (scope, epoch) in &self.scope_epochs {
            push_framed_line(&mut out, &format!("EPOCH|{}|{}", escape_field(scope), epoch));
        }
        for (scope, fact_id) in &self.purged_facts {
            push_framed_line(
                &mut out,
                &format!("PURGE|{}|{}", escape_field(scope), escape_field(fact_id)),
            );
        }
        for receipt in self.receipts.values() {
            let m = &receipt.manifest;
            let payload = format!(
                "RCPT|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
                escape_field(&m.request_id),
                m.attempt,
                m.snapshot_seq,
                m.valid_at,
                escape_field(&m.scope),
                m.permission_epoch,
                m.context_epoch,
                escape_field(&m.model_id),
                escape_field(&m.backend_revision),
                escape_field(&m.tokenizer_id),
                if m.tokenizer_exact { 1 } else { 0 },
                escape_field(&m.payload_sha256),
                m.payload_byte_len,
                m.total_tokens,
                escape_field(&m.complete_token_digest),
                escape_field(&m.manifest_digest),
                receipt.state.as_str(),
                receipt.assurance.as_u64(),
                escape_field(&receipt.adapter_id),
                receipt.duplicate_ack_count,
                escape_field(&receipt.invalidation_reason),
                m.group_spans.len(),
                receipt.admitted_facts.len(),
            );
            push_framed_line(&mut out, &payload);
            for span in &m.group_spans {
                let sp = format!(
                    "SPAN|{}|{}|{}|{}|{}|{}|{}|{}|{}",
                    escape_field(&m.request_id),
                    m.attempt,
                    escape_field(&span.fact_id),
                    escape_field(&span.rev_digest),
                    span.byte_start,
                    span.byte_end,
                    span.token_start,
                    span.token_end,
                    if span.complete_atomic_group { 1 } else { 0 },
                );
                push_framed_line(&mut out, &sp);
            }
            for af in &receipt.admitted_facts {
                let ap = format!(
                    "ADM|{}|{}|{}|{}|{}|{}|{}|{}",
                    escape_field(&m.request_id),
                    m.attempt,
                    escape_field(&af.fact_id),
                    escape_field(&af.rev_digest),
                    af.byte_start,
                    af.byte_end,
                    af.token_start,
                    af.token_end,
                );
                push_framed_line(&mut out, &ap);
            }
            if let Some(att) = self
                .accepted_attestations
                .get(&(m.request_id.clone(), m.attempt))
            {
                let atp = format!(
                    "ATT|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
                    escape_field(&att.request_id),
                    att.attempt,
                    escape_field(&att.adapter_id),
                    att.assurance.as_u64(),
                    escape_field(&att.tokenizer_id),
                    escape_field(&att.accepted_token_digest),
                    att.accepted_token_count,
                    att.accepted_byte_len,
                    if att.server_truncated { 1 } else { 0 },
                    att.permission_epoch,
                    att.context_epoch,
                    escape_field(&att.witness_digest),
                );
                push_framed_line(&mut out, &atp);
            }
        }
        out.into_bytes()
    }

    /// Rebuilds a `ReceiptStore` from a CRC32-framed journal.
    ///
    /// Truncates an incomplete trailing line when `allow_torn_tail` is `true`,
    /// and always fails closed on mid-journal CRC32 corruption or malformed records.
    pub fn import_journal_bytes(
        hmac_key: Vec<u8>,
        bytes: &[u8],
        allow_torn_tail: bool,
    ) -> Result<Self, &'static str> {
        let mut store = if hmac_key.is_empty() {
            Self::new_unkeyed_l2()
        } else {
            Self::new(hmac_key)?
        };

        if bytes.is_empty() {
            return Ok(store);
        }

        let has_trailing_newline = bytes.ends_with(b"\n");
        let raw_lines: Vec<&[u8]> = bytes.split(|&b| b == b'\n').collect();
        let complete_count = if has_trailing_newline {
            raw_lines.len().saturating_sub(1)
        } else {
            if !allow_torn_tail {
                return Err("ErrTornJournalTail: incomplete trailing journal line");
            }
            raw_lines.len().saturating_sub(1)
        };

        for (idx, &raw_line) in raw_lines.iter().take(complete_count).enumerate() {
            let is_last_complete = idx + 1 == complete_count;
            let parsed = match parse_framed_line(raw_line) {
                Ok(p) => p,
                Err(e) => {
                    if is_last_complete && allow_torn_tail && !has_trailing_newline {
                        break;
                    }
                    return Err(e);
                }
            };
            store.apply_journal_record(&parsed)?;
        }

        Ok(store)
    }

    fn apply_journal_record(&mut self, payload: &str) -> Result<(), &'static str> {
        let parts: Vec<&str> = payload.split('|').collect();
        let tag = parts.first().copied().unwrap_or("");
        match tag {
            "META" => {
                if parts.len() != 2 {
                    return Err("ErrJournalMalformed: META record arity mismatch");
                }
                let epoch = parts[1]
                    .parse::<u64>()
                    .map_err(|_| "ErrJournalMalformed: invalid META context_epoch")?;
                if epoch == 0 {
                    return Err("ErrJournalMalformed: context_epoch must be >= 1");
                }
                self.context_epoch = epoch;
                Ok(())
            }
            "EPOCH" => {
                if parts.len() != 3 {
                    return Err("ErrJournalMalformed: EPOCH record arity mismatch");
                }
                let scope = unescape_field(parts[1])?;
                let epoch = parts[2]
                    .parse::<u64>()
                    .map_err(|_| "ErrJournalMalformed: invalid EPOCH value")?;
                self.scope_epochs.insert(scope, epoch.max(1));
                Ok(())
            }
            "PURGE" => {
                if parts.len() != 3 {
                    return Err("ErrJournalMalformed: PURGE record arity mismatch");
                }
                let scope = unescape_field(parts[1])?;
                let fact_id = unescape_field(parts[2])?;
                self.purged_facts.insert((scope, fact_id));
                Ok(())
            }
            "RCPT" => {
                if parts.len() != 24 {
                    return Err("ErrJournalMalformed: RCPT record arity mismatch");
                }
                let request_id = unescape_field(parts[1])?;
                let attempt = parse_u64(parts[2])?;
                let snapshot_seq = parse_u64(parts[3])?;
                let valid_at = parts[4]
                    .parse::<i64>()
                    .map_err(|_| "ErrJournalMalformed: invalid valid_at")?;
                let scope = unescape_field(parts[5])?;
                let permission_epoch = parse_u64(parts[6])?;
                let context_epoch = parse_u64(parts[7])?;
                let model_id = unescape_field(parts[8])?;
                let backend_revision = unescape_field(parts[9])?;
                let tokenizer_id = unescape_field(parts[10])?;
                let tokenizer_exact = parse_bool01(parts[11])?;
                let payload_sha256 = unescape_field(parts[12])?;
                let payload_byte_len = parse_usize(parts[13])?;
                let total_tokens = parse_usize(parts[14])?;
                let complete_token_digest = unescape_field(parts[15])?;
                let manifest_digest = unescape_field(parts[16])?;
                let state = parse_receipt_state(parts[17])?;
                let assurance = AssuranceLevel::from_u64(parse_u64(parts[18])?)
                    .ok_or("ErrJournalMalformed: invalid assurance level")?;
                let adapter_id = unescape_field(parts[19])?;
                let duplicate_ack_count = parse_usize(parts[20])?;
                let invalidation_reason = unescape_field(parts[21])?;

                let manifest = FinalManifest {
                    request_id: request_id.clone(),
                    attempt,
                    snapshot_seq,
                    valid_at,
                    scope,
                    permission_epoch,
                    context_epoch,
                    model_id,
                    backend_revision,
                    tokenizer_id,
                    tokenizer_exact,
                    payload_sha256,
                    payload_byte_len,
                    total_tokens,
                    complete_token_digest,
                    group_spans: Vec::new(),
                    manifest_digest,
                };
                let receipt = DeliveryReceipt {
                    manifest,
                    state,
                    assurance,
                    adapter_id,
                    admitted_facts: Vec::new(),
                    duplicate_ack_count,
                    invalidation_reason,
                };
                let entry = self.latest_attempt.entry(request_id.clone()).or_insert(0);
                if attempt > *entry {
                    *entry = attempt;
                }
                self.receipts.insert((request_id, attempt), receipt);
                Ok(())
            }
            "SPAN" => {
                if parts.len() != 10 {
                    return Err("ErrJournalMalformed: SPAN record arity mismatch");
                }
                let request_id = unescape_field(parts[1])?;
                let attempt = parse_u64(parts[2])?;
                let span = GroupSpan {
                    fact_id: unescape_field(parts[3])?,
                    rev_digest: unescape_field(parts[4])?,
                    byte_start: parse_usize(parts[5])?,
                    byte_end: parse_usize(parts[6])?,
                    token_start: parse_usize(parts[7])?,
                    token_end: parse_usize(parts[8])?,
                    complete_atomic_group: parse_bool01(parts[9])?,
                };
                let receipt = self
                    .receipts
                    .get_mut(&(request_id, attempt))
                    .ok_or("ErrJournalMalformed: SPAN references unknown receipt")?;
                receipt.manifest.group_spans.push(span);
                Ok(())
            }
            "ADM" => {
                if parts.len() != 9 {
                    return Err("ErrJournalMalformed: ADM record arity mismatch");
                }
                let request_id = unescape_field(parts[1])?;
                let attempt = parse_u64(parts[2])?;
                let af = AdmittedFact {
                    fact_id: unescape_field(parts[3])?,
                    rev_digest: unescape_field(parts[4])?,
                    byte_start: parse_usize(parts[5])?,
                    byte_end: parse_usize(parts[6])?,
                    token_start: parse_usize(parts[7])?,
                    token_end: parse_usize(parts[8])?,
                };
                let receipt = self
                    .receipts
                    .get_mut(&(request_id, attempt))
                    .ok_or("ErrJournalMalformed: ADM references unknown receipt")?;
                receipt.admitted_facts.push(af);
                Ok(())
            }
            "ATT" => {
                if parts.len() != 13 {
                    return Err("ErrJournalMalformed: ATT record arity mismatch");
                }
                let request_id = unescape_field(parts[1])?;
                let attempt = parse_u64(parts[2])?;
                if !self.receipts.contains_key(&(request_id.clone(), attempt)) {
                    return Err("ErrJournalMalformed: ATT references unknown receipt");
                }
                let assurance = AssuranceLevel::from_u64(parse_u64(parts[4])?)
                    .ok_or("ErrJournalMalformed: invalid ATT assurance")?;
                let att = ConsumerAttestation {
                    adapter_id: unescape_field(parts[3])?,
                    request_id: request_id.clone(),
                    attempt,
                    assurance,
                    tokenizer_id: unescape_field(parts[5])?,
                    accepted_token_digest: unescape_field(parts[6])?,
                    accepted_token_count: parse_usize(parts[7])?,
                    accepted_byte_len: parse_usize(parts[8])?,
                    server_truncated: parse_bool01(parts[9])?,
                    permission_epoch: parse_u64(parts[10])?,
                    context_epoch: parse_u64(parts[11])?,
                    witness_digest: unescape_field(parts[12])?,
                };
                self.accepted_attestations.insert((request_id, attempt), att);
                Ok(())
            }
            _ => Err("ErrJournalMalformed: unknown journal record tag"),
        }
    }
}

fn invalidate_receipt(receipt: &mut DeliveryReceipt, reason: &str) {
    receipt.state = ReceiptState::Invalidated;
    receipt.admitted_facts.clear();
    receipt.invalidation_reason = reason.to_string();
}

fn push_framed_line(out: &mut String, payload: &str) {
    let crc = crc32_ieee(payload.as_bytes());
    out.push_str(&format!("{crc:08x} {payload}\n"));
}

fn parse_framed_line(raw: &[u8]) -> Result<String, &'static str> {
    if raw.len() < 10 || raw[8] != b' ' {
        return Err("ErrJournalCorrupt: missing CRC32 frame header");
    }
    let crc_str = core::str::from_utf8(&raw[..8])
        .map_err(|_| "ErrJournalCorrupt: non-UTF8 CRC32 header")?;
    let expected_crc =
        u32::from_str_radix(crc_str, 16).map_err(|_| "ErrJournalCorrupt: invalid CRC32 hex")?;
    let payload_bytes = &raw[9..];
    let actual_crc = crc32_ieee(payload_bytes);
    if actual_crc != expected_crc {
        return Err("ErrJournalCorrupt: CRC32 mismatch");
    }
    core::str::from_utf8(payload_bytes)
        .map(|s| s.to_string())
        .map_err(|_| "ErrJournalCorrupt: non-UTF8 payload")
}

/// Pure-Rust IEEE 802.3 CRC32.
fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn escape_field(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '|' => out.push_str("\\p"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out
}

fn unescape_field(s: &str) -> Result<String, &'static str> {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('\\') => out.push('\\'),
                Some('p') => out.push('|'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                _ => return Err("ErrJournalMalformed: invalid escape sequence"),
            }
        } else {
            out.push(ch);
        }
    }
    Ok(out)
}

fn parse_u64(s: &str) -> Result<u64, &'static str> {
    s.parse::<u64>()
        .map_err(|_| "ErrJournalMalformed: invalid u64")
}

fn parse_usize(s: &str) -> Result<usize, &'static str> {
    s.parse::<usize>()
        .map_err(|_| "ErrJournalMalformed: invalid usize")
}

fn parse_bool01(s: &str) -> Result<bool, &'static str> {
    match s {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err("ErrJournalMalformed: invalid boolean flag"),
    }
}

fn parse_receipt_state(s: &str) -> Result<ReceiptState, &'static str> {
    match s {
        "PREPARED" => Ok(ReceiptState::Prepared),
        "UNVERIFIED_SENT" => Ok(ReceiptState::UnverifiedSent),
        "ADMITTED" => Ok(ReceiptState::Admitted),
        "INVALIDATED" => Ok(ReceiptState::Invalidated),
        _ => Err("ErrJournalMalformed: invalid receipt state"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uketori::crypto_digest::{
        compute_l2_timings_witness, compute_l3_hmac_witness, sha256_hex,
    };
    use crate::uketori::types::{FormatKind, Tokenization};

    fn test_key() -> Vec<u8> {
        b"super-secret-uketori-key-32bytes".to_vec()
    }

    fn make_render(exact: bool, prompt: &str, token_digest: &str, total_tokens: usize) -> RenderResult {
        RenderResult {
            chosen_format: FormatKind::FactDsl,
            final_prompt: prompt.to_string(),
            base_prompt_tokens: 2,
            total_tokens,
            added_evidence_tokens: total_tokens.saturating_sub(2),
            notice_included: true,
            tokenization: Tokenization {
                tokenizer_id: "tok-v1".to_string(),
                exact_model_tokens: exact,
                strict_upper_bound: !exact,
                ids: (0..total_tokens as u32).collect(),
                byte_spans: Vec::new(),
                complete_token_digest: token_digest.to_string(),
            },
            admitted_groups: Vec::new(),
            dropped_groups: Vec::new(),
            group_spans: vec![
                GroupSpan {
                    fact_id: "f1".to_string(),
                    rev_digest: "rev1".to_string(),
                    byte_start: 0,
                    byte_end: prompt.len(),
                    token_start: 0,
                    token_end: total_tokens,
                    complete_atomic_group: true,
                },
                GroupSpan {
                    fact_id: "f2-partial".to_string(),
                    rev_digest: "rev2".to_string(),
                    byte_start: 0,
                    byte_end: 2,
                    token_start: 0,
                    token_end: 1,
                    complete_atomic_group: false,
                },
            ],
        }
    }

    fn make_l3_att(key: &[u8], req: &str, attempt: u64, tok_digest: &str, count: usize, byte_len: usize) -> ConsumerAttestation {
        let mut att = ConsumerAttestation {
            adapter_id: "adapter-a".to_string(),
            request_id: req.to_string(),
            attempt,
            assurance: AssuranceLevel::L3Admitted,
            tokenizer_id: "tok-v1".to_string(),
            accepted_token_digest: tok_digest.to_string(),
            accepted_token_count: count,
            accepted_byte_len: byte_len,
            server_truncated: false,
            permission_epoch: 1,
            context_epoch: 1,
            witness_digest: String::new(),
        };
        att.witness_digest = compute_l3_hmac_witness(key, &att);
        att
    }

    fn make_l2_att(req: &str, attempt: u64, tok_digest: &str, count: usize, byte_len: usize) -> ConsumerAttestation {
        let mut att = ConsumerAttestation {
            adapter_id: "adapter-http".to_string(),
            request_id: req.to_string(),
            attempt,
            assurance: AssuranceLevel::L2TimingsObserved,
            tokenizer_id: "tok-v1".to_string(),
            accepted_token_digest: tok_digest.to_string(),
            accepted_token_count: count,
            accepted_byte_len: byte_len,
            server_truncated: false,
            permission_epoch: 1,
            context_epoch: 1,
            witness_digest: String::new(),
        };
        att.witness_digest = compute_l2_timings_witness(&att);
        att
    }

    #[test]
    fn key_length_and_read_only_mode() {
        assert!(ReceiptStore::new(vec![1u8; 15]).is_err());
        let mut store = ReceiptStore::new(test_key()).unwrap();
        let log = AuthoritativeFactLog::new();
        let r = make_render(true, "hello world", "td-abc", 4);

        assert!(!store.is_read_only());
        store.set_read_only(true);
        assert!(store.is_read_only());
        assert_eq!(
            store.prepare(&log, "req-1", 1, 1, 10, "s1", 1, "m", "b", &r),
            Err("ErrReadOnlyStore: store opened in read-only mode")
        );
        assert_eq!(
            store.reconcile_with_factlog(&log),
            Err("ErrReadOnlyStore: store opened in read-only mode")
        );
        let att = make_l3_att(&test_key(), "req-1", 1, "td-abc", 4, "hello world".len());
        assert_eq!(
            store.admit_with_attestation(&log, &att, true),
            Err("ErrReadOnlyStore: store opened in read-only mode")
        );
    }

    #[test]
    fn property1_prepare_is_unadmitted_and_monotonic_idempotent() {
        let mut store = ReceiptStore::new(test_key()).unwrap();
        let log = AuthoritativeFactLog::new();
        let r = make_render(true, "fact body", "td-1", 5);

        let p1 = store
            .prepare(&log, "req-1", 2, 10, 50, "default", 1, "m1", "r1", &r)
            .unwrap();
        assert_eq!(p1.state, ReceiptState::Prepared);
        assert_eq!(p1.assurance, AssuranceLevel::L1Tokenized);
        assert!(p1.admitted_facts.is_empty());

        // Idempotent duplicate prepare succeeds
        let p1_dup = store
            .prepare(&log, "req-1", 2, 10, 50, "default", 1, "m1", "r1", &r)
            .unwrap();
        assert_eq!(p1_dup.manifest.manifest_digest, p1.manifest.manifest_digest);

        // Conflicting duplicate prepare fails
        let r_diff = make_render(true, "fact body changed", "td-2", 5);
        assert!(store
            .prepare(&log, "req-1", 2, 10, 50, "default", 1, "m1", "r1", &r_diff)
            .is_err());

        // Non-monotonic lower attempt fails
        assert!(store
            .prepare(&log, "req-1", 1, 10, 50, "default", 1, "m1", "r1", &r)
            .is_err());

        // L0 prepare stays L0Estimated
        let r_l0 = make_render(false, "est body", "td-l0", 3);
        let p_l0 = store
            .prepare(&log, "req-l0", 1, 10, 50, "default", 1, "m1", "r1", &r_l0)
            .unwrap();
        assert_eq!(p_l0.assurance, AssuranceLevel::L0Estimated);
    }

    #[test]
    fn property2_l0_never_promotes_and_l2_caps_at_unverified_sent() {
        let key = test_key();
        let mut store = ReceiptStore::new(key.clone()).unwrap();
        let log = AuthoritativeFactLog::new();

        // L0 prepared receipt cannot promote to L3
        let r_l0 = make_render(false, "approx text", "td-approx", 4);
        store
            .prepare(&log, "req-l0", 1, 1, 1, "s", 1, "m", "b", &r_l0)
            .unwrap();
        let l3_for_l0 = make_l3_att(&key, "req-l0", 1, "td-approx", 4, "approx text".len());
        assert!(store.admit_with_attestation(&log, &l3_for_l0, false).is_err());

        // Unkeyed store allows L2 timings receipts, caps at UnverifiedSent with 0 admitted_facts
        let mut l2_store = ReceiptStore::new_unkeyed_l2();
        let r_l1 = make_render(true, "exact text", "td-exact", 6);
        l2_store
            .prepare(&log, "req-l2", 1, 1, 1, "s", 1, "m", "b", &r_l1)
            .unwrap();
        let l2_att = make_l2_att("req-l2", 1, "td-exact", 6, "exact text".len());
        let admitted_l2 = l2_store.admit_with_attestation(&log, &l2_att, false).unwrap();
        assert_eq!(admitted_l2.state, ReceiptState::UnverifiedSent);
        assert_eq!(admitted_l2.assurance, AssuranceLevel::L2TimingsObserved);
        assert!(admitted_l2.admitted_facts.is_empty());

        // require_l3 = true rejects L2
        assert!(l2_store.admit_with_attestation(&log, &l2_att, true).is_err());

        // Unkeyed store rejects L3 admission
        let l3_att = make_l3_att(&key, "req-l2", 1, "td-exact", 6, "exact text".len());
        assert!(l2_store.admit_with_attestation(&log, &l3_att, true).is_err());
    }

    #[test]
    fn property3_and_4_l3_admission_rejects_equal_length_token_mutation_and_handles_dup_ack() {
        let key = test_key();
        let mut store = ReceiptStore::new(key.clone()).unwrap();
        let log = AuthoritativeFactLog::new();
        let prompt = "exact prompt payload";
        let r = make_render(true, prompt, "td-orig-0001", 7);

        store
            .prepare(&log, "req-l3", 1, 1, 100, "scope-a", 1, "m", "b", &r)
            .unwrap();

        // Equal-length token mutation (same count=7, same byte_len, different digest)
        let bad_att = make_l3_att(&key, "req-l3", 1, "td-mutated-9", 7, prompt.len());
        assert!(store.admit_with_attestation(&log, &bad_att, true).is_err());

        // Bad HMAC witness rejected
        let mut forged = make_l3_att(&key, "req-l3", 1, "td-orig-0001", 7, prompt.len());
        forged.witness_digest = sha256_hex(b"forged");
        assert!(store.admit_with_attestation(&log, &forged, true).is_err());

        // Valid L3 admits only complete_atomic_group spans
        let good_att = make_l3_att(&key, "req-l3", 1, "td-orig-0001", 7, prompt.len());
        let ok = store.admit_with_attestation(&log, &good_att, true).unwrap();
        assert_eq!(ok.state, ReceiptState::Admitted);
        assert_eq!(ok.assurance, AssuranceLevel::L3Admitted);
        assert_eq!(ok.admitted_facts.len(), 1);
        assert_eq!(ok.admitted_facts[0].fact_id, "f1");
        assert_eq!(ok.duplicate_ack_count, 0);

        // Idempotent duplicate ACK increments duplicate_ack_count
        let dup = store.admit_with_attestation(&log, &good_att, true).unwrap();
        assert_eq!(dup.duplicate_ack_count, 1);

        // Conflicting duplicate ACK rejected
        let conflict = make_l3_att(&key, "req-l3", 1, "td-other-002", 7, prompt.len());
        assert!(store.admit_with_attestation(&log, &conflict, true).is_err());
    }

    #[test]
    fn property5_truncation_invalidates_receipt() {
        let key = test_key();
        let mut store = ReceiptStore::new(key.clone()).unwrap();
        let log = AuthoritativeFactLog::new();
        let prompt = "trunc test";
        let r = make_render(true, prompt, "td-trunc", 5);

        store
            .prepare(&log, "req-t", 1, 1, 1, "s", 1, "m", "b", &r)
            .unwrap();
        let mut trunc_att = make_l3_att(&key, "req-t", 1, "td-trunc", 5, prompt.len());
        trunc_att.server_truncated = true;
        trunc_att.witness_digest = compute_l3_hmac_witness(&key, &trunc_att);
        assert!(store.admit_with_attestation(&log, &trunc_att, true).is_err());

        let rec = store.get("req-t", 1).unwrap();
        assert_eq!(rec.state, ReceiptState::Invalidated);
        assert!(rec.admitted_facts.is_empty());
    }

    #[test]
    fn property6_live_recheck_and_reconcile_invalidate_revoked_and_purged() {
        let key = test_key();
        let mut store = ReceiptStore::new(key.clone()).unwrap();
        let mut log = AuthoritativeFactLog::new();
        let prompt = "scope governed";
        let r = make_render(true, prompt, "td-gov", 4);

        store
            .prepare(&log, "req-g1", 1, 1, 1, "hr", 1, "m", "b", &r)
            .unwrap();
        let att1 = make_l3_att(&key, "req-g1", 1, "td-gov", 4, prompt.len());
        assert!(store.admit_with_attestation(&log, &att1, true).is_ok());

        // Bump scope epoch in factlog -> reconcile invalidates req-g1
        log.set_scope_epoch("hr", 2);
        let invalidated = store.reconcile_with_factlog(&log).unwrap();
        assert_eq!(invalidated, 1);
        assert_eq!(store.get("req-g1", 1).unwrap().state, ReceiptState::Invalidated);
        assert!(store.get("req-g1", 1).unwrap().admitted_facts.is_empty());

        // Purge check before admission
        store
            .prepare(&log, "req-g2", 1, 2, 2, "legal", 1, "m", "b", &r)
            .unwrap();
        log.purge_fact("legal", "f1");
        let att2 = make_l3_att(&key, "req-g2", 1, "td-gov", 4, prompt.len());
        assert!(store.admit_with_attestation(&log, &att2, true).is_err());
        assert_eq!(store.get("req-g2", 1).unwrap().state, ReceiptState::Invalidated);
    }

    #[test]
    fn crc32_journal_roundtrip_torn_tail_and_mid_log_corruption() {
        let key = test_key();
        let mut store = ReceiptStore::new(key.clone()).unwrap();
        let log = AuthoritativeFactLog::new();
        let prompt = "journal|payload\nwith escapes";
        let r = make_render(true, prompt, "td-jrn", 4);

        store
            .prepare(&log, "req-j", 1, 9, 42, "s-j", 1, "m-j", "b-j", &r)
            .unwrap();
        let att = make_l3_att(&key, "req-j", 1, "td-jrn", 4, prompt.len());
        store.admit_with_attestation(&log, &att, true).unwrap();

        let bytes = store.export_journal_bytes();
        let restored = ReceiptStore::import_journal_bytes(key.clone(), &bytes, false).unwrap();
        let rec = restored.get("req-j", 1).unwrap();
        assert_eq!(rec.state, ReceiptState::Admitted);
        assert_eq!(rec.admitted_facts.len(), 1);
        assert_eq!(rec.manifest.group_spans.len(), 2);

        // Torn tail: allowed when allow_torn_tail=true, rejected when false
        let mut torn = bytes.clone();
        torn.extend_from_slice(b"deadbeef META|99");
        assert!(ReceiptStore::import_journal_bytes(key.clone(), &torn, false).is_err());
        let recovered = ReceiptStore::import_journal_bytes(key.clone(), &torn, true).unwrap();
        assert_eq!(recovered.context_epoch(), 1);
        assert_eq!(recovered.get("req-j", 1).unwrap().state, ReceiptState::Admitted);

        // Mid-journal CRC32 corruption: always fails closed even with allow_torn_tail=true
        let mut corrupt = bytes.clone();
        let pos = corrupt.iter().position(|&b| b == b'M').unwrap();
        corrupt[pos] = b'X';
        assert!(ReceiptStore::import_journal_bytes(key, &corrupt, true).is_err());
    }
}
