//! Bi-temporal `AuthoritativeFactLog`, CRC32-framed WAL, CAS, idempotency, and `PurgeFact` (`#182 P22-SW2`).
//!
//! Compatible with `#![forbid(unsafe_code)]`, zero external crates, and `wasm32-unknown-unknown`.

use std::collections::{BTreeMap, BTreeSet};

use super::crypto_digest::{
    commit_fact_revision, compute_head_anchor_digest, compute_ingest_payload_digest, sha256_hex,
};
use super::types::*;

const WAL_MAGIC: &[u8; 8] = b"UKTWAL01";
const WAL_MAGIC_V2: &[u8; 8] = b"UKTWAL02";
const TAG_BEGIN: u8 = 0x01;
const TAG_RECORD: u8 = 0x02;
const TAG_END: u8 = 0x03;
const TAG_SET_EPOCH: u8 = 0x04;
const TAG_PURGE_FACT: u8 = 0x05;

const ERR_CORRUPT_WAL: &str = "ErrCorruptWAL: mid-log checksum or hash-chain violation";

/// Converts a committed [`FactRevision`] into an indivisible [`AtomicFactGroup`].
pub fn group_from_revision(rev: &FactRevision, mandatory: bool) -> AtomicFactGroup {
    AtomicFactGroup {
        fact_id: rev.event.fact_id.clone(),
        rev_digest: rev.rev_digest().to_string(),
        entity: rev.event.entity.clone(),
        attribute: rev.event.attribute.clone(),
        value: rev.event.value.clone(),
        unit: rev.event.unit.clone(),
        polarity: rev.event.polarity,
        exception: rev.event.exception.clone(),
        provenance_uri: rev.event.provenance_uri.clone(),
        provenance_rev: rev.event.provenance_rev.clone(),
        byte_span: rev.event.byte_span,
        depends_on_revs: rev.event.depends_on_revs.clone(),
        mandatory_exception_of_fact: rev.event.mandatory_exception_of_fact.clone(),
        mandatory,
    }
}

/// Computes the standard IEEE 802.3 CRC-32 checksum.
pub fn crc32_ieee_uketori(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[derive(Clone, Debug)]
struct WalTransaction {
    seq: u64,
    client_event_id: String,
    payload_digest: String,
    prev_tx_hash: String,
    tx_hash: String,
    records_digest: String,
    revisions: Vec<FactRevision>,
}

/// Append-only bi-temporal authoritative fact log with hash-chained CRC32 WAL.
#[derive(Clone, Debug)]
pub struct AuthoritativeFactLog {
    transactions: Vec<WalTransaction>,
    idempotency: BTreeMap<String, (String, Vec<FactRevision>)>,
    slot_heads: BTreeMap<(String, String, String), String>,
    scope_epochs: BTreeMap<String, u64>,
    purged_facts: BTreeSet<(String, String)>,
    head_seq: u64,
    head_tx_hash: String,
}

impl Default for AuthoritativeFactLog {
    fn default() -> Self {
        Self::new()
    }
}

impl AuthoritativeFactLog {
    pub fn new() -> Self {
        Self {
            transactions: Vec::new(),
            idempotency: BTreeMap::new(),
            slot_heads: BTreeMap::new(),
            scope_epochs: BTreeMap::new(),
            purged_facts: BTreeSet::new(),
            head_seq: 0,
            head_tx_hash: "0".repeat(64),
        }
    }

    pub fn head_seq(&self) -> u64 {
        self.head_seq
    }

    pub fn head_tx_hash(&self) -> &str {
        &self.head_tx_hash
    }

    pub fn head_anchor_digest(&self) -> String {
        compute_head_anchor_digest(self.head_seq(), self.head_tx_hash())
    }

    pub fn scope_epoch(&self, scope: &str) -> u64 {
        self.scope_epochs.get(scope).copied().unwrap_or(1).max(1)
    }

    pub fn scope_epochs(&self) -> &BTreeMap<String, u64> {
        &self.scope_epochs
    }

    pub fn rotate_scope_epoch(&mut self, scope: &str) -> u64 {
        let next = self.scope_epoch(scope).saturating_add(1);
        self.scope_epochs.insert(scope.to_string(), next);
        next
    }

    pub fn set_scope_epoch(&mut self, scope: &str, epoch: u64) -> u64 {
        let next = self.scope_epoch(scope).max(epoch).max(1);
        self.scope_epochs.insert(scope.to_string(), next);
        next
    }

    pub fn purge_fact(&mut self, scope: &str, fact_id: &str) {
        self.purged_facts
            .insert((scope.to_string(), fact_id.to_string()));
    }

    pub fn is_fact_purged(&self, scope: &str, fact_id: &str) -> bool {
        self.purged_facts
            .contains(&(scope.to_string(), fact_id.to_string()))
    }

    pub fn purged_facts(&self) -> &BTreeSet<(String, String)> {
        &self.purged_facts
    }

    pub fn append(
        &mut self,
        client_event_id: &str,
        event: FactEvent,
    ) -> Result<FactRevision, &'static str> {
        let mut revs = self.append_batch(client_event_id, vec![event])?;
        revs.pop().ok_or("append_batch returned no revision")
    }

    pub fn append_batch(
        &mut self,
        client_event_id: &str,
        events: Vec<FactEvent>,
    ) -> Result<Vec<FactRevision>, &'static str> {
        if client_event_id.is_empty() {
            return Err("client_event_id must be non-empty");
        }
        if events.is_empty() {
            return Err("append_batch requires at least one event");
        }

        for ev in &events {
            if ev.fact_id.is_empty() {
                return Err("event fact_id must be non-empty");
            }
            if ev.scope.is_empty() {
                return Err("event scope must be non-empty");
            }
            if ev.entity.is_empty() || ev.attribute.is_empty() {
                return Err("event entity and attribute must be non-empty");
            }
            if ev.valid_to <= ev.valid_from {
                return Err("event valid_to must be greater than valid_from");
            }
        }

        let payload_digest = compute_ingest_payload_digest(&events);

        // Idempotency check takes precedence over subsequent CAS or purge changes.
        if let Some((existing_digest, existing_revs)) = self.idempotency.get(client_event_id) {
            if existing_digest == &payload_digest {
                return Ok(existing_revs.clone());
            }
            return Err("conflicting payload for existing client_event_id");
        }

        // Reject purged (scope, fact_id) while allowing distinct fact_ids on the same slot.
        for ev in &events {
            if self.is_fact_purged(&ev.scope, &ev.fact_id) {
                return Err("fact is purged in scope");
            }
        }

        let seq = self.head_seq.checked_add(1).ok_or("sequence overflow")?;
        let mut pending_slot_heads: BTreeMap<(String, String, String), String> = BTreeMap::new();
        let mut revisions = Vec::with_capacity(events.len());

        for (idx, ev) in events.into_iter().enumerate() {
            let slot_key = (ev.scope.clone(), ev.entity.clone(), ev.attribute.clone());
            let current_head = pending_slot_heads
                .get(&slot_key)
                .or_else(|| self.slot_heads.get(&slot_key))
                .map(String::as_str);

            if let Some(ref expected) = ev.expected_previous_rev {
                if current_head != Some(expected.as_str()) {
                    return Err("CAS mismatch: expected_previous_rev does not match slot head");
                }
            }

            let rev = commit_fact_revision(seq, idx, ev);
            pending_slot_heads.insert(slot_key, rev.rev_digest().to_string());
            revisions.push(rev);
        }

        let records_digest = compute_records_digest(seq, &revisions);
        let prev_tx_hash = self.head_tx_hash.clone();
        let tx_hash = compute_tx_hash(
            seq,
            &prev_tx_hash,
            client_event_id,
            &payload_digest,
            &records_digest,
        );

        let tx = WalTransaction {
            seq,
            client_event_id: client_event_id.to_string(),
            payload_digest: payload_digest.clone(),
            prev_tx_hash,
            tx_hash: tx_hash.clone(),
            records_digest,
            revisions: revisions.clone(),
        };

        self.transactions.push(tx);
        self.idempotency
            .insert(client_event_id.to_string(), (payload_digest, revisions.clone()));
        for (slot_key, rev_digest) in pending_slot_heads {
            self.slot_heads.insert(slot_key, rev_digest);
        }
        self.head_seq = seq;
        self.head_tx_hash = tx_hash;

        Ok(revisions)
    }

    pub fn all_revisions(&self) -> Vec<FactRevision> {
        let mut out = Vec::new();
        for tx in &self.transactions {
            out.extend(tx.revisions.iter().cloned());
        }
        out
    }

    pub fn resolve_slots_as_of(
        &self,
        valid_at: i64,
        known_seq: Option<u64>,
        scope: &str,
    ) -> Result<Vec<ResolvedSlot>, &'static str> {
        if scope.is_empty() {
            return Err("scope must be non-empty");
        }

        let max_seq = known_seq.unwrap_or(self.head_seq);
        let live_epoch = self.scope_epoch(scope);

        // slot (entity, attribute) -> fact_id -> latest covering revision up to max_seq
        let mut slot_facts: BTreeMap<(String, String), BTreeMap<String, &FactRevision>> =
            BTreeMap::new();

        for tx in &self.transactions {
            if tx.seq > max_seq {
                break;
            }
            for rev in &tx.revisions {
                if rev.event.scope != scope {
                    continue;
                }
                if rev.event.valid_from <= valid_at && valid_at < rev.event.valid_to {
                    let slot_key = (rev.event.entity.clone(), rev.event.attribute.clone());
                    let facts = slot_facts.entry(slot_key).or_default();
                    let replace = match facts.get(&rev.event.fact_id) {
                        None => true,
                        Some(existing) => (rev.seq, rev.record_index) >= (existing.seq, existing.record_index),
                    };
                    if replace {
                        facts.insert(rev.event.fact_id.clone(), rev);
                    }
                }
            }
        }

        let mut resolved = Vec::with_capacity(slot_facts.len());

        for ((entity, attribute), facts) in slot_facts {
            let mut active_claims: Vec<&FactRevision> = Vec::new();
            let mut saw_retracted = false;
            let mut saw_redacted = false;

            for (fact_id, rev) in facts {
                if self.is_fact_purged(scope, &fact_id) {
                    saw_redacted = true;
                    continue;
                }
                if rev.event.permission_epoch < live_epoch {
                    continue;
                }
                match rev.event.op {
                    OpKind::Retract => {
                        saw_retracted = true;
                    }
                    OpKind::Assert => {
                        active_claims.push(rev);
                    }
                }
            }

            if !active_claims.is_empty() {
                let max_prio = active_claims
                    .iter()
                    .map(|r| r.event.authority_priority)
                    .max()
                    .unwrap_or(0);

                let mut top_claims: Vec<&FactRevision> = active_claims
                    .into_iter()
                    .filter(|r| r.event.authority_priority == max_prio)
                    .collect();

                top_claims.sort_by(|a, b| {
                    a.event
                        .fact_id
                        .cmp(&b.event.fact_id)
                        .then_with(|| a.seq.cmp(&b.seq))
                        .then_with(|| a.record_index.cmp(&b.record_index))
                });

                let mut distinct_digests = BTreeSet::new();
                let mut distinct_fact_ids = BTreeSet::new();
                for r in &top_claims {
                    distinct_digests.insert(r.canonical_fact_digest.as_str());
                    distinct_fact_ids.insert(r.event.fact_id.as_str());
                }

                if distinct_digests.len() > 1 && distinct_fact_ids.len() > 1 {
                    resolved.push(ResolvedSlot {
                        scope: scope.to_string(),
                        entity,
                        attribute,
                        status: SlotStatus::Conflict,
                        winners: top_claims.into_iter().cloned().collect(),
                    });
                } else {
                    let winner = top_claims
                        .into_iter()
                        .max_by_key(|r| (r.seq, r.record_index))
                        .expect("top_claims is non-empty");
                    resolved.push(ResolvedSlot {
                        scope: scope.to_string(),
                        entity,
                        attribute,
                        status: SlotStatus::Active,
                        winners: vec![winner.clone()],
                    });
                }
            } else if saw_redacted {
                resolved.push(ResolvedSlot {
                    scope: scope.to_string(),
                    entity,
                    attribute,
                    status: SlotStatus::Redacted,
                    winners: Vec::new(),
                });
            } else if saw_retracted {
                resolved.push(ResolvedSlot {
                    scope: scope.to_string(),
                    entity,
                    attribute,
                    status: SlotStatus::Retracted,
                    winners: Vec::new(),
                });
            }
        }

        Ok(resolved)
    }

    pub fn as_of(
        &self,
        valid_at: i64,
        known_seq: Option<u64>,
        scope: &str,
    ) -> Result<Vec<FactRevision>, &'static str> {
        let slots = self.resolve_slots_as_of(valid_at, known_seq, scope)?;
        let mut out = Vec::new();
        for slot in slots {
            if matches!(slot.status, SlotStatus::Active | SlotStatus::Conflict) {
                out.extend(slot.winners);
            }
        }
        Ok(out)
    }

    /// Encodes the authoritative log into a binary CRC32-framed WAL byte vector.
    ///
    /// Frame layout:
    /// `WAL_MAGIC (8B)` followed by frames: `[tag: u8][body_len: u32 LE][body][crc32: u32 LE]`
    /// where `crc32 = crc32_ieee_uketori(&[tag, ..body])`.
    pub fn encode_wal_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(WAL_MAGIC_V2);

        for tx in &self.transactions {
            // BEGIN frame
            let mut begin = Vec::new();
            put_u64(&mut begin, tx.seq);
            put_str(&mut begin, &tx.client_event_id);
            put_str(&mut begin, &tx.payload_digest);
            put_str(&mut begin, &tx.prev_tx_hash);
            put_str(&mut begin, &tx.tx_hash);
            put_u32(&mut begin, tx.revisions.len() as u32);
            write_frame(&mut out, TAG_BEGIN, &begin);

            // RECORD frames
            for rev in &tx.revisions {
                let mut rec = Vec::new();
                put_u64(&mut rec, rev.seq);
                put_u32(&mut rec, rev.record_index as u32);
                encode_fact_event(&mut rec, &rev.event);
                put_str(&mut rec, &rev.raw_digest);
                put_str(&mut rec, &rev.canonical_fact_digest);
                put_str(&mut rec, &rev.scoped_bundle_digest);
                write_frame(&mut out, TAG_RECORD, &rec);
            }

            // END frame
            let mut end = Vec::new();
            put_u64(&mut end, tx.seq);
            put_str(&mut end, &tx.records_digest);
            write_frame(&mut out, TAG_END, &end);
        }

        // Persist scope epochs and purged facts as CRC32-protected metadata frames.
        for (scope, &epoch) in &self.scope_epochs {
            let mut body = Vec::new();
            put_str(&mut body, scope);
            put_u64(&mut body, epoch);
            write_frame(&mut out, TAG_SET_EPOCH, &body);
        }

        for (scope, fact_id) in &self.purged_facts {
            let mut body = Vec::new();
            put_str(&mut body, scope);
            put_str(&mut body, fact_id);
            write_frame(&mut out, TAG_PURGE_FACT, &body);
        }

        out
    }

    /// Decodes a CRC32-framed WAL byte slice.
    ///
    /// - When `allow_torn_tail == true`, truncates an incomplete trailing transaction after the
    ///   last valid `END` frame.
    /// - Any mid-log checksum failure, hash-chain violation, or digest mismatch fails closed with
    ///   `Err("ErrCorruptWAL: mid-log checksum or hash-chain violation")`.
    pub fn decode_wal_bytes(bytes: &[u8], allow_torn_tail: bool) -> Result<Self, &'static str> {
        if bytes.len() < WAL_MAGIC.len() {
            return Err(ERR_CORRUPT_WAL);
        }
        let is_legacy_v1 = match &bytes[..WAL_MAGIC.len()] {
            m if m == WAL_MAGIC_V2 => false,
            m if m == WAL_MAGIC => true,
            _ => return Err(ERR_CORRUPT_WAL),
        };

        let mut log = Self::new();
        let mut cursor = WAL_MAGIC.len();
        type PendingWalTx = (u64, String, String, String, String, usize, Vec<FactRevision>);
        let mut pending_tx: Option<PendingWalTx> = None;

        while cursor < bytes.len() {
            let frame_start = cursor;
            let (tag, body, next_cursor) = match read_frame(bytes, cursor) {
                FrameRead::Ok(t, b, n) => (t, b, n),
                FrameRead::Truncated => {
                    if allow_torn_tail {
                        break;
                    }
                    return Err(ERR_CORRUPT_WAL);
                }
                FrameRead::Corrupt => {
                    return Err(ERR_CORRUPT_WAL);
                }
            };
            let _ = frame_start;
            cursor = next_cursor;

            match tag {
                TAG_BEGIN => {
                    if pending_tx.is_some() {
                        return Err(ERR_CORRUPT_WAL);
                    }
                    let mut r = Reader::new(body);
                    let seq = r.get_u64().ok_or(ERR_CORRUPT_WAL)?;
                    let client_event_id = r.get_str().ok_or(ERR_CORRUPT_WAL)?;
                    let payload_digest = r.get_str().ok_or(ERR_CORRUPT_WAL)?;
                    let prev_tx_hash = r.get_str().ok_or(ERR_CORRUPT_WAL)?;
                    let tx_hash = r.get_str().ok_or(ERR_CORRUPT_WAL)?;
                    let record_count = r.get_u32().ok_or(ERR_CORRUPT_WAL)? as usize;
                    if !r.is_eof() {
                        return Err(ERR_CORRUPT_WAL);
                    }

                    if seq != log.head_seq.saturating_add(1) {
                        return Err(ERR_CORRUPT_WAL);
                    }
                    if prev_tx_hash != log.head_tx_hash {
                        return Err(ERR_CORRUPT_WAL);
                    }
                    if client_event_id.is_empty() || record_count == 0 {
                        return Err(ERR_CORRUPT_WAL);
                    }

                    pending_tx = Some((
                        seq,
                        client_event_id,
                        payload_digest,
                        prev_tx_hash,
                        tx_hash,
                        record_count,
                        Vec::with_capacity(record_count.min(64)),
                    ));
                }
                TAG_RECORD => {
                    let Some((seq, _, _, _, _, expected_count, ref mut recs)) = pending_tx else {
                        return Err(ERR_CORRUPT_WAL);
                    };
                    if recs.len() >= expected_count {
                        return Err(ERR_CORRUPT_WAL);
                    }
                    let mut r = Reader::new(body);
                    let rec_seq = r.get_u64().ok_or(ERR_CORRUPT_WAL)?;
                    let rec_idx = r.get_u32().ok_or(ERR_CORRUPT_WAL)? as usize;
                    let event = decode_fact_event(&mut r).ok_or(ERR_CORRUPT_WAL)?;
                    let raw_digest = r.get_str().ok_or(ERR_CORRUPT_WAL)?;
                    let canonical_fact_digest = r.get_str().ok_or(ERR_CORRUPT_WAL)?;
                    let scoped_bundle_digest = r.get_str().ok_or(ERR_CORRUPT_WAL)?;
                    if !r.is_eof() {
                        return Err(ERR_CORRUPT_WAL);
                    }

                    if rec_seq != seq || rec_idx != recs.len() {
                        return Err(ERR_CORRUPT_WAL);
                    }

                    let expected = commit_fact_revision(rec_seq, rec_idx, event.clone());
                    if expected.raw_digest != raw_digest
                        || expected.canonical_fact_digest != canonical_fact_digest
                        || expected.scoped_bundle_digest != scoped_bundle_digest
                    {
                        return Err(ERR_CORRUPT_WAL);
                    }

                    recs.push(expected);
                }
                TAG_END => {
                    let Some((
                        seq,
                        client_event_id,
                        payload_digest,
                        prev_tx_hash,
                        tx_hash,
                        expected_count,
                        recs,
                    )) = pending_tx.take()
                    else {
                        return Err(ERR_CORRUPT_WAL);
                    };
                    if recs.len() != expected_count {
                        return Err(ERR_CORRUPT_WAL);
                    }
                    let mut r = Reader::new(body);
                    let end_seq = r.get_u64().ok_or(ERR_CORRUPT_WAL)?;
                    let records_digest = r.get_str().ok_or(ERR_CORRUPT_WAL)?;
                    if !r.is_eof() {
                        return Err(ERR_CORRUPT_WAL);
                    }
                    if end_seq != seq {
                        return Err(ERR_CORRUPT_WAL);
                    }

                    let events_ref: Vec<FactEvent> = recs.iter().map(|rv| rv.event.clone()).collect();
                    let expected_payload_digest = compute_ingest_payload_digest(&events_ref);
                    if expected_payload_digest != payload_digest {
                        return Err(ERR_CORRUPT_WAL);
                    }

                    let expected_records_digest = compute_records_digest(seq, &recs);
                    if expected_records_digest != records_digest {
                        return Err(ERR_CORRUPT_WAL);
                    }

                    let expected_tx_hash = if is_legacy_v1 {
                        compute_tx_hash_legacy_v1(
                            seq,
                            &prev_tx_hash,
                            &client_event_id,
                            &payload_digest,
                            &records_digest,
                        )
                    } else {
                        compute_tx_hash(
                            seq,
                            &prev_tx_hash,
                            &client_event_id,
                            &payload_digest,
                            &records_digest,
                        )
                    };
                    if expected_tx_hash != tx_hash {
                        return Err(ERR_CORRUPT_WAL);
                    }

                    for rev in &recs {
                        let slot_key = (
                            rev.event.scope.clone(),
                            rev.event.entity.clone(),
                            rev.event.attribute.clone(),
                        );
                        log.slot_heads.insert(slot_key, rev.rev_digest().to_string());
                    }
                    log.idempotency
                        .insert(client_event_id.clone(), (payload_digest.clone(), recs.clone()));
                    log.head_seq = seq;
                    log.head_tx_hash = tx_hash.clone();
                    log.transactions.push(WalTransaction {
                        seq,
                        client_event_id,
                        payload_digest,
                        prev_tx_hash,
                        tx_hash,
                        records_digest,
                        revisions: recs,
                    });
                }
                TAG_SET_EPOCH => {
                    if pending_tx.is_some() {
                        return Err(ERR_CORRUPT_WAL);
                    }
                    let mut r = Reader::new(body);
                    let scope = r.get_str().ok_or(ERR_CORRUPT_WAL)?;
                    let epoch = r.get_u64().ok_or(ERR_CORRUPT_WAL)?;
                    if !r.is_eof() || scope.is_empty() || epoch < 1 {
                        return Err(ERR_CORRUPT_WAL);
                    }
                    log.scope_epochs.insert(scope, epoch);
                }
                TAG_PURGE_FACT => {
                    if pending_tx.is_some() {
                        return Err(ERR_CORRUPT_WAL);
                    }
                    let mut r = Reader::new(body);
                    let scope = r.get_str().ok_or(ERR_CORRUPT_WAL)?;
                    let fact_id = r.get_str().ok_or(ERR_CORRUPT_WAL)?;
                    if !r.is_eof() || scope.is_empty() || fact_id.is_empty() {
                        return Err(ERR_CORRUPT_WAL);
                    }
                    log.purged_facts.insert((scope, fact_id));
                }
                _ => {
                    return Err(ERR_CORRUPT_WAL);
                }
            }
        }

        if pending_tx.is_some() && !allow_torn_tail {
            return Err(ERR_CORRUPT_WAL);
        }

        Ok(log)
    }
}

fn compute_records_digest(seq: u64, revisions: &[FactRevision]) -> String {
    let mut buf = String::new();
    buf.push_str("records|seq=");
    buf.push_str(&seq.to_string());
    buf.push_str("|n=");
    buf.push_str(&revisions.len().to_string());
    for rev in revisions {
        buf.push('|');
        buf.push_str(&rev.record_index.to_string());
        buf.push(':');
        buf.push_str(&rev.scoped_bundle_digest);
    }
    sha256_hex(buf.as_bytes())
}

fn compute_tx_hash_legacy_v1(
    seq: u64,
    prev_tx_hash: &str,
    client_event_id: &str,
    payload_digest: &str,
    records_digest: &str,
) -> String {
    let s = format!(
        "tx|seq={seq}|prev={prev_tx_hash}|client={client_event_id}|payload={payload_digest}|records={records_digest}"
    );
    sha256_hex(s.as_bytes())
}

fn compute_tx_hash(
    seq: u64,
    prev_tx_hash: &str,
    client_event_id: &str,
    payload_digest: &str,
    records_digest: &str,
) -> String {
    let s = format!(
        "tx|seq={seq}|prev={}:{prev_tx_hash}|client={}:{client_event_id}|payload={}:{payload_digest}|records={}:{records_digest}",
        prev_tx_hash.len(),
        client_event_id.len(),
        payload_digest.len(),
        records_digest.len(),
    );
    sha256_hex(s.as_bytes())
}

enum FrameRead<'a> {
    Ok(u8, &'a [u8], usize),
    Truncated,
    Corrupt,
}

fn write_frame(out: &mut Vec<u8>, tag: u8, body: &[u8]) {
    let crc = {
        let mut crc_input = Vec::with_capacity(1 + body.len());
        crc_input.push(tag);
        crc_input.extend_from_slice(body);
        crc32_ieee_uketori(&crc_input)
    };
    out.push(tag);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    out.extend_from_slice(&crc.to_le_bytes());
}

fn read_frame<'a>(bytes: &'a [u8], offset: usize) -> FrameRead<'a> {
    if offset + 5 > bytes.len() {
        return FrameRead::Truncated;
    }
    let tag = bytes[offset];
    let body_len = u32::from_le_bytes([
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
    ]) as usize;
    let body_start = offset + 5;
    let Some(body_end) = body_start.checked_add(body_len) else {
        return FrameRead::Corrupt;
    };
    let Some(frame_end) = body_end.checked_add(4) else {
        return FrameRead::Corrupt;
    };
    if frame_end > bytes.len() {
        return FrameRead::Truncated;
    }
    let body = &bytes[body_start..body_end];
    let stored_crc = u32::from_le_bytes([
        bytes[body_end],
        bytes[body_end + 1],
        bytes[body_end + 2],
        bytes[body_end + 3],
    ]);
    let mut crc_input = Vec::with_capacity(1 + body.len());
    crc_input.push(tag);
    crc_input.extend_from_slice(body);
    let computed_crc = crc32_ieee_uketori(&crc_input);
    if computed_crc != stored_crc {
        return FrameRead::Corrupt;
    }
    FrameRead::Ok(tag, body, frame_end)
}

fn put_u8(out: &mut Vec<u8>, v: u8) {
    out.push(v);
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_i64(out: &mut Vec<u8>, v: i64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    put_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn put_opt_str(out: &mut Vec<u8>, s: &Option<String>) {
    match s {
        None => put_u8(out, 0),
        Some(val) => {
            put_u8(out, 1);
            put_str(out, val);
        }
    }
}

fn encode_fact_event(out: &mut Vec<u8>, ev: &FactEvent) {
    put_str(out, &ev.fact_id);
    put_u8(out, match ev.op { OpKind::Assert => 0, OpKind::Retract => 1 });
    put_str(out, &ev.entity);
    put_str(out, &ev.attribute);
    put_str(out, &ev.value);
    put_str(out, &ev.canonical_decimal);
    put_str(out, &ev.unit);
    put_u8(
        out,
        match ev.polarity {
            Polarity::Affirmative => 0,
            Polarity::Negative => 1,
            Polarity::Uncertain => 2,
        },
    );
    put_str(out, &ev.exception);
    put_str(out, &ev.provenance_uri);
    put_str(out, &ev.provenance_rev);
    put_i64(out, ev.byte_span[0]);
    put_i64(out, ev.byte_span[1]);
    put_str(out, &ev.raw_source);
    put_str(out, &ev.source);
    put_i32(out, ev.authority_priority);
    put_str(out, &ev.scope);
    put_u64(out, ev.permission_epoch);
    put_u32(out, ev.depends_on_revs.len() as u32);
    for dep in &ev.depends_on_revs {
        put_str(out, dep);
    }
    put_str(out, &ev.mandatory_exception_of_fact);
    put_u8(out, u8::from(ev.scoped_summary_approved));
    put_i64(out, ev.valid_from);
    put_i64(out, ev.valid_to);
    put_i64(out, ev.observed_at);
    put_i64(out, ev.published_at);
    put_opt_str(out, &ev.expected_previous_rev);
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn is_eof(&self) -> bool {
        self.pos == self.bytes.len()
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        if end > self.bytes.len() {
            return None;
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Some(slice)
    }

    fn get_u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    fn get_u32(&mut self) -> Option<u32> {
        let b = self.take(4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn get_u64(&mut self) -> Option<u64> {
        let b = self.take(8)?;
        Some(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn get_i32(&mut self) -> Option<i32> {
        let b = self.take(4)?;
        Some(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn get_i64(&mut self) -> Option<i64> {
        let b = self.take(8)?;
        Some(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn get_str(&mut self) -> Option<String> {
        let len = self.get_u32()? as usize;
        let b = self.take(len)?;
        std::str::from_utf8(b).ok().map(str::to_string)
    }

    fn get_opt_str(&mut self) -> Option<Option<String>> {
        match self.get_u8()? {
            0 => Some(None),
            1 => Some(Some(self.get_str()?)),
            _ => None,
        }
    }
}

fn decode_fact_event(r: &mut Reader<'_>) -> Option<FactEvent> {
    let fact_id = r.get_str()?;
    let op = match r.get_u8()? {
        0 => OpKind::Assert,
        1 => OpKind::Retract,
        _ => return None,
    };
    let entity = r.get_str()?;
    let attribute = r.get_str()?;
    let value = r.get_str()?;
    let canonical_decimal = r.get_str()?;
    let unit = r.get_str()?;
    let polarity = match r.get_u8()? {
        0 => Polarity::Affirmative,
        1 => Polarity::Negative,
        2 => Polarity::Uncertain,
        _ => return None,
    };
    let exception = r.get_str()?;
    let provenance_uri = r.get_str()?;
    let provenance_rev = r.get_str()?;
    let byte_start = r.get_i64()?;
    let byte_end = r.get_i64()?;
    let raw_source = r.get_str()?;
    let source = r.get_str()?;
    let authority_priority = r.get_i32()?;
    let scope = r.get_str()?;
    let permission_epoch = r.get_u64()?;
    let dep_count = r.get_u32()? as usize;
    if dep_count > r.bytes.len().saturating_sub(r.pos) / 4 {
        return None;
    }
    let mut depends_on_revs = Vec::with_capacity(dep_count);
    for _ in 0..dep_count {
        depends_on_revs.push(r.get_str()?);
    }
    let mandatory_exception_of_fact = r.get_str()?;
    let scoped_summary_approved = match r.get_u8()? {
        0 => false,
        1 => true,
        _ => return None,
    };
    let valid_from = r.get_i64()?;
    let valid_to = r.get_i64()?;
    let observed_at = r.get_i64()?;
    let published_at = r.get_i64()?;
    let expected_previous_rev = r.get_opt_str()?;

    Some(FactEvent {
        fact_id,
        op,
        entity,
        attribute,
        value,
        canonical_decimal,
        unit,
        polarity,
        exception,
        provenance_uri,
        provenance_rev,
        byte_span: [byte_start, byte_end],
        raw_source,
        source,
        authority_priority,
        scope,
        permission_epoch,
        depends_on_revs,
        mandatory_exception_of_fact,
        scoped_summary_approved,
        valid_from,
        valid_to,
        observed_at,
        published_at,
        expected_previous_rev,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_event(fact_id: &str, entity: &str, attr: &str, value: &str) -> FactEvent {
        FactEvent {
            fact_id: fact_id.to_string(),
            op: OpKind::Assert,
            entity: entity.to_string(),
            attribute: attr.to_string(),
            value: value.to_string(),
            scope: "proj-a".to_string(),
            permission_epoch: 1,
            valid_from: 0,
            valid_to: 100,
            authority_priority: 10,
            ..FactEvent::default()
        }
    }

    #[test]
    fn test_crc32_ieee_known_vector() {
        assert_eq!(crc32_ieee_uketori(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_ieee_uketori(b""), 0x0000_0000);
    }

    #[test]
    fn test_bitemporal_backdated_correction_and_retraction() {
        let mut log = AuthoritativeFactLog::new();

        // seq 1: f1 asserted [0, 100) = "100"
        let r1 = log
            .append("evt-1", mk_event("f1", "corp", "revenue", "100"))
            .unwrap();
        assert_eq!(r1.seq, 1);

        // seq 2: backdated correction on [20, 50) = "120"
        let mut corr = mk_event("f1", "corp", "revenue", "120");
        corr.valid_from = 20;
        corr.valid_to = 50;
        let r2 = log.append("evt-2", corr).unwrap();
        assert_eq!(r2.seq, 2);

        // seq 3: retract [30, 40)
        let mut ret = mk_event("f1", "corp", "revenue", "");
        ret.op = OpKind::Retract;
        ret.valid_from = 30;
        ret.valid_to = 40;
        log.append("evt-3", ret).unwrap();

        // Time-travel at known_seq = 1
        let s1 = log.as_of(35, Some(1), "proj-a").unwrap();
        assert_eq!(s1.len(), 1);
        assert_eq!(s1[0].event.value, "100");

        // Latest seq = 3 across intervals
        assert_eq!(log.as_of(10, None, "proj-a").unwrap()[0].event.value, "100");
        assert_eq!(log.as_of(25, None, "proj-a").unwrap()[0].event.value, "120");
        let slots_35 = log.resolve_slots_as_of(35, None, "proj-a").unwrap();
        assert_eq!(slots_35.len(), 1);
        assert_eq!(slots_35[0].status, SlotStatus::Retracted);
        assert!(log.as_of(35, None, "proj-a").unwrap().is_empty());
        assert_eq!(log.as_of(60, None, "proj-a").unwrap()[0].event.value, "100");
    }

    #[test]
    fn test_multi_authority_conflict_and_resolution() {
        let mut log = AuthoritativeFactLog::new();

        let mut a = mk_event("fa", "item", "price", "50");
        a.authority_priority = 10;
        let mut b = mk_event("fb", "item", "price", "60");
        b.authority_priority = 10;

        log.append("c1", a).unwrap();
        log.append("c2", b).unwrap();

        let slots = log.resolve_slots_as_of(10, None, "proj-a").unwrap();
        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0].status, SlotStatus::Conflict);
        assert_eq!(slots[0].winners.len(), 2);

        // Higher authority breaks the tie
        let mut c = mk_event("fc", "item", "price", "55");
        c.authority_priority = 20;
        log.append("c3", c).unwrap();

        let slots2 = log.resolve_slots_as_of(10, None, "proj-a").unwrap();
        assert_eq!(slots2[0].status, SlotStatus::Active);
        assert_eq!(slots2[0].winners.len(), 1);
        assert_eq!(slots2[0].winners[0].event.fact_id, "fc");
    }

    #[test]
    fn test_purge_fact_does_not_poison_distinct_fact_id() {
        let mut log = AuthoritativeFactLog::new();

        log.append("p1", mk_event("f_bad", "acct", "balance", "999"))
            .unwrap();
        log.purge_fact("proj-a", "f_bad");
        assert!(log.is_fact_purged("proj-a", "f_bad"));

        // Re-writing purged fact_id is rejected
        let err = log
            .append("p2", mk_event("f_bad", "acct", "balance", "1000"))
            .unwrap_err();
        assert!(err.contains("purged"));

        // Slot resolves as Redacted when only purged fact exists
        let redacted = log.resolve_slots_as_of(10, None, "proj-a").unwrap();
        assert_eq!(redacted[0].status, SlotStatus::Redacted);

        // Distinct fact_id on same (entity, attribute) slot succeeds and becomes Active
        log.append("p3", mk_event("f_good", "acct", "balance", "100"))
            .unwrap();
        let active = log.resolve_slots_as_of(10, None, "proj-a").unwrap();
        assert_eq!(active[0].status, SlotStatus::Active);
        assert_eq!(active[0].winners[0].event.fact_id, "f_good");
    }

    #[test]
    fn test_idempotency_and_cas() {
        let mut log = AuthoritativeFactLog::new();
        let ev = mk_event("f1", "e", "a", "v1");

        let r1 = log.append("idem-1", ev.clone()).unwrap();
        let r2 = log.append("idem-1", ev).unwrap();
        assert_eq!(r1, r2);
        assert_eq!(log.head_seq(), 1);

        // Conflicting payload with same client_event_id fails
        let conflict = log.append("idem-1", mk_event("f1", "e", "a", "v2"));
        assert_eq!(
            conflict.unwrap_err(),
            "conflicting payload for existing client_event_id"
        );

        // CAS mismatch fails
        let mut bad_cas = mk_event("f2", "e", "a", "v2");
        bad_cas.expected_previous_rev = Some("deadbeef".to_string());
        assert!(log.append("cas-bad", bad_cas).is_err());

        // Matching CAS succeeds
        let mut good_cas = mk_event("f2", "e", "a", "v2");
        good_cas.expected_previous_rev = Some(r1.rev_digest().to_string());
        let r3 = log.append("cas-ok", good_cas).unwrap();
        assert_eq!(r3.seq, 2);
        assert_eq!(log.head_seq(), 2);
    }

    #[test]
    fn test_scope_epoch_rotation_filters_old_revisions() {
        let mut log = AuthoritativeFactLog::new();
        assert_eq!(log.scope_epoch("proj-a"), 1);
        log.append("e1", mk_event("f1", "k", "v", "old")).unwrap();

        let epoch = log.rotate_scope_epoch("proj-a");
        assert_eq!(epoch, 2);
        assert!(log.as_of(10, None, "proj-a").unwrap().is_empty());

        let mut fresh = mk_event("f2", "k", "v", "new");
        fresh.permission_epoch = 2;
        log.append("e2", fresh).unwrap();
        let res = log.as_of(10, None, "proj-a").unwrap();
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].event.value, "new");
    }

    #[test]
    fn test_wal_roundtrip_torn_tail_and_mid_log_corruption() {
        let mut log = AuthoritativeFactLog::new();
        log.append("w1", mk_event("f1", "e", "a", "1")).unwrap();
        log.append("w2", mk_event("f2", "e", "b", "2")).unwrap();
        log.rotate_scope_epoch("proj-a");
        log.purge_fact("proj-a", "f1");

        let bytes = log.encode_wal_bytes();
        let decoded = AuthoritativeFactLog::decode_wal_bytes(&bytes, false).unwrap();
        assert_eq!(decoded.head_seq(), log.head_seq());
        assert_eq!(decoded.head_tx_hash(), log.head_tx_hash());
        assert_eq!(decoded.head_anchor_digest(), log.head_anchor_digest());
        assert_eq!(decoded.scope_epoch("proj-a"), 2);
        assert!(decoded.is_fact_purged("proj-a", "f1"));

        // Torn tail: append partial trailing bytes simulating crash mid-write
        let mut torn = bytes.clone();
        torn.push(TAG_BEGIN);
        torn.extend_from_slice(&42u32.to_le_bytes());
        torn.extend_from_slice(b"partial-tx");

        let recovered = AuthoritativeFactLog::decode_wal_bytes(&torn, true).unwrap();
        assert_eq!(recovered.head_seq(), 2);
        assert_eq!(recovered.head_tx_hash(), log.head_tx_hash());
        assert_eq!(
            AuthoritativeFactLog::decode_wal_bytes(&torn, false).unwrap_err(),
            ERR_CORRUPT_WAL
        );

        // Mid-log byte flip MUST fail closed even when allow_torn_tail == true
        let mut corrupt = bytes;
        let mid = corrupt.len() / 3;
        corrupt[mid] ^= 0xFF;
        assert_eq!(
            AuthoritativeFactLog::decode_wal_bytes(&corrupt, true).unwrap_err(),
            ERR_CORRUPT_WAL
        );
        assert_eq!(
            AuthoritativeFactLog::decode_wal_bytes(&corrupt, false).unwrap_err(),
            ERR_CORRUPT_WAL
        );
    }

    #[test]
    fn test_group_from_revision() {
        let mut log = AuthoritativeFactLog::new();
        let mut ev = mk_event("fg", "ent", "attr", "val");
        ev.unit = "USD".to_string();
        ev.polarity = Polarity::Negative;
        ev.exception = "except weekends".to_string();
        let rev = log.append("g1", ev).unwrap();
        let grp = group_from_revision(&rev, true);
        assert!(grp.validate().is_ok());
        assert!(grp.mandatory);
        assert_eq!(grp.rev_digest, rev.rev_digest());
        assert_eq!(grp.unit, "USD");
        assert_eq!(grp.polarity, Polarity::Negative);
    }
}
