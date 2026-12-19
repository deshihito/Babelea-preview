//! Pure-Rust FIPS 180-4 SHA-256, RFC 2104 HMAC-SHA256, Go `RNA4219/uketori`
//! canonical binary-framed digests, and `.bsrc` 4 KiB Page Merkle bridge.
//!
//! Zero external dependencies; compatible with `#![forbid(unsafe_code)]` and
//! `wasm32-unknown-unknown`.

use super::types::*;
use core::hint::black_box;

const BSRC_MERKLE_PAGE_SIZE: usize = 4096;

const SHA256_H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[inline]
fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        let j = i * 4;
        w[i] = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Computes the FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut state = SHA256_H0;
    let bit_len = (data.len() as u64).wrapping_mul(8);

    let mut chunks = data.chunks_exact(64);
    for chunk in &mut chunks {
        let mut block = [0u8; 64];
        block.copy_from_slice(chunk);
        sha256_compress(&mut state, &block);
    }

    let rem = chunks.remainder();
    let mut block = [0u8; 64];
    block[..rem.len()].copy_from_slice(rem);
    block[rem.len()] = 0x80;

    if rem.len() >= 56 {
        sha256_compress(&mut state, &block);
        block = [0u8; 64];
    }

    block[56..64].copy_from_slice(&bit_len.to_be_bytes());
    sha256_compress(&mut state, &block);

    let mut out = [0u8; 32];
    for i in 0..8 {
        out[i * 4..i * 4 + 4].copy_from_slice(&state[i].to_be_bytes());
    }
    out
}

#[inline]
fn bytes_to_lower_hex(bytes: &[u8]) -> String {
    const UKETORI_HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(UKETORI_HEX_LOWER[(b >> 4) as usize] as char);
        s.push(UKETORI_HEX_LOWER[(b & 0x0f) as usize] as char);
    }
    s
}

/// Computes the lowercase hexadecimal FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    bytes_to_lower_hex(&sha256_bytes(data))
}

/// Computes the RFC 2104 HMAC-SHA256 digest of `data` under `key`.
pub fn hmac_sha256_bytes(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut k_pad = [0u8; 64];
    if key.len() > 64 {
        let kh = sha256_bytes(key);
        k_pad[..32].copy_from_slice(&kh);
    } else {
        k_pad[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0u8; 64];
    let mut opad = [0u8; 64];
    for i in 0..64 {
        ipad[i] = k_pad[i] ^ 0x36;
        opad[i] = k_pad[i] ^ 0x5c;
    }

    let mut inner_buf = Vec::with_capacity(64 + data.len());
    inner_buf.extend_from_slice(&ipad);
    inner_buf.extend_from_slice(data);
    let inner_hash = sha256_bytes(&inner_buf);

    let mut outer_buf = [0u8; 96];
    outer_buf[..64].copy_from_slice(&opad);
    outer_buf[64..96].copy_from_slice(&inner_hash);
    sha256_bytes(&outer_buf)
}

/// Computes the lowercase hexadecimal RFC 2104 HMAC-SHA256 digest of `data` under `key`.
pub fn hmac_sha256_hex(key: &[u8], data: &[u8]) -> String {
    bytes_to_lower_hex(&hmac_sha256_bytes(key, data))
}

/// Constant-time byte-slice equality check using `core::hint::black_box`.
pub fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    let max_len = a.len().max(b.len());
    let mut diff = (a.len() ^ b.len()) as u8;
    for i in 0..max_len {
        let x = if i < a.len() { a[i] } else { 0u8 };
        let y = if i < b.len() { b[i] } else { 0u8 };
        diff |= black_box(x ^ y);
    }
    black_box(diff) == 0
}

// ---------------------------------------------------------------------------
// Go `RNA4219/uketori/factlog` canonical binary framing helpers
// ---------------------------------------------------------------------------

#[inline]
fn write_domain(buf: &mut Vec<u8>, tag: &str) {
    buf.extend_from_slice(tag.as_bytes());
    buf.push(0x00);
    buf.extend_from_slice(&1u32.to_le_bytes());
}

#[inline]
fn write_string(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(bytes);
}

#[inline]
fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_i64(buf: &mut Vec<u8>, v: i64) {
    buf.extend_from_slice(&(v as u64).to_le_bytes());
}

#[inline]
fn write_u8(buf: &mut Vec<u8>, v: u8) {
    buf.push(v);
}

fn write_sorted_strings(buf: &mut Vec<u8>, items: &[String]) {
    let mut sorted: Vec<&str> = items.iter().map(|s| s.as_str()).collect();
    sorted.sort_unstable();
    write_u32(buf, sorted.len() as u32);
    for s in sorted {
        write_string(buf, s);
    }
}

/// Computes `uketori:raw:v1` digest binding raw source text to provenance URI, rev, and byte span.
pub fn compute_raw_digest(
    raw_source: &str,
    provenance_uri: &str,
    provenance_rev: &str,
    byte_span: [i64; 2],
) -> String {
    let mut buf = Vec::with_capacity(
        32 + raw_source.len() + provenance_uri.len() + provenance_rev.len() + 32,
    );
    write_domain(&mut buf, "uketori:raw:v1");
    write_string(&mut buf, raw_source);
    write_string(&mut buf, provenance_uri);
    write_string(&mut buf, provenance_rev);
    write_i64(&mut buf, byte_span[0]);
    write_i64(&mut buf, byte_span[1]);
    sha256_hex(&buf)
}

/// Computes `uketori:fact:v1` canonical semantic digest of a `FactEvent`.
pub fn compute_canonical_fact_digest(ev: &FactEvent) -> String {
    let mut buf = Vec::with_capacity(256);
    write_domain(&mut buf, "uketori:fact:v1");
    write_string(&mut buf, ev.op.as_str());
    write_string(&mut buf, &ev.fact_id);
    write_string(&mut buf, &ev.entity);
    write_string(&mut buf, &ev.attribute);
    write_string(&mut buf, &ev.value);
    write_string(&mut buf, &ev.canonical_decimal);
    write_string(&mut buf, &ev.unit);
    write_string(&mut buf, ev.polarity.as_str());
    write_string(&mut buf, &ev.exception);
    write_sorted_strings(&mut buf, &ev.depends_on_revs);
    write_string(&mut buf, &ev.mandatory_exception_of_fact);
    sha256_hex(&buf)
}

/// Computes `uketori:bundle:v1` scoped revision digest (`rev_digest`).
pub fn compute_scoped_bundle_digest(
    ev: &FactEvent,
    raw_digest: &str,
    canonical_fact_digest: &str,
) -> String {
    let mut buf = Vec::with_capacity(384);
    write_domain(&mut buf, "uketori:bundle:v1");
    write_string(&mut buf, canonical_fact_digest);
    write_string(&mut buf, raw_digest);
    write_string(&mut buf, &ev.scope);
    write_u64(&mut buf, ev.permission_epoch);
    write_string(&mut buf, &ev.source);
    write_i64(&mut buf, ev.authority_priority as i64);
    write_string(&mut buf, &ev.provenance_uri);
    write_string(&mut buf, &ev.provenance_rev);
    write_i64(&mut buf, ev.byte_span[0]);
    write_i64(&mut buf, ev.byte_span[1]);
    write_sorted_strings(&mut buf, &ev.depends_on_revs);
    write_string(&mut buf, &ev.mandatory_exception_of_fact);
    write_u8(&mut buf, u8::from(ev.scoped_summary_approved));
    write_i64(&mut buf, ev.valid_from);
    write_i64(&mut buf, ev.valid_to);
    sha256_hex(&buf)
}

/// Computes `uketori:ingest-payload:v1` digest over an ordered batch of `FactEvent`s.
pub fn compute_ingest_payload_digest(events: &[FactEvent]) -> String {
    let mut buf = Vec::with_capacity(64 + events.len() * 256);
    write_domain(&mut buf, "uketori:ingest-payload:v1");
    write_u32(&mut buf, events.len() as u32);
    for ev in events {
        write_string(&mut buf, &ev.fact_id);
        write_string(&mut buf, ev.op.as_str());
        write_string(&mut buf, &ev.entity);
        write_string(&mut buf, &ev.attribute);
        write_string(&mut buf, &ev.value);
        write_string(&mut buf, &ev.canonical_decimal);
        write_string(&mut buf, &ev.unit);
        write_string(&mut buf, ev.polarity.as_str());
        write_string(&mut buf, &ev.exception);
        write_string(&mut buf, &ev.provenance_uri);
        write_string(&mut buf, &ev.provenance_rev);
        write_i64(&mut buf, ev.byte_span[0]);
        write_i64(&mut buf, ev.byte_span[1]);
        write_string(&mut buf, &ev.raw_source);
        write_string(&mut buf, &ev.source);
        write_i64(&mut buf, ev.authority_priority as i64);
        write_string(&mut buf, &ev.scope);
        write_u64(&mut buf, ev.permission_epoch);
        write_sorted_strings(&mut buf, &ev.depends_on_revs);
        write_string(&mut buf, &ev.mandatory_exception_of_fact);
        write_u8(&mut buf, u8::from(ev.scoped_summary_approved));
        write_i64(&mut buf, ev.valid_from);
        write_i64(&mut buf, ev.valid_to);
        write_i64(&mut buf, ev.observed_at);
        write_i64(&mut buf, ev.published_at);
        match &ev.expected_previous_rev {
            None => write_u8(&mut buf, 0u8),
            Some(prev) => {
                write_u8(&mut buf, 1u8);
                write_string(&mut buf, prev);
            }
        }
    }
    sha256_hex(&buf)
}

/// Computes `uketori:head-anchor:v1` digest chaining WAL sequence and transaction hash.
pub fn compute_head_anchor_digest(current_seq: u64, current_tx_hash: &str) -> String {
    let mut buf = Vec::with_capacity(48 + current_tx_hash.len());
    write_domain(&mut buf, "uketori:head-anchor:v1");
    write_u64(&mut buf, current_seq);
    write_string(&mut buf, current_tx_hash);
    sha256_hex(&buf)
}

/// Commits a `FactEvent` into an immutable digest-addressed `FactRevision`.
///
/// Defaults `permission_epoch == 0` to `1` before computing the scoped bundle digest.
pub fn commit_fact_revision(seq: u64, record_index: usize, mut ev: FactEvent) -> FactRevision {
    if ev.permission_epoch == 0 {
        ev.permission_epoch = 1;
    }
    let raw_digest = compute_raw_digest(
        &ev.raw_source,
        &ev.provenance_uri,
        &ev.provenance_rev,
        ev.byte_span,
    );
    let canonical_fact_digest = compute_canonical_fact_digest(&ev);
    let scoped_bundle_digest =
        compute_scoped_bundle_digest(&ev, &raw_digest, &canonical_fact_digest);
    FactRevision {
        seq,
        record_index,
        event: ev,
        raw_digest,
        canonical_fact_digest,
        scoped_bundle_digest,
    }
}

// ---------------------------------------------------------------------------
// Direct domain-tag digests (NO `1u32` schema version, matching Go `render` & `receipt`)
// ---------------------------------------------------------------------------

/// Computes `uketori:tokens:v1` digest over a tokenizer ID and ordered token ID sequence.
pub fn compute_token_digest(tokenizer_id: &str, ids: &[u32]) -> String {
    let mut buf = Vec::with_capacity(32 + tokenizer_id.len() + ids.len() * 4);
    buf.extend_from_slice(b"uketori:tokens:v1\0");
    write_string(&mut buf, tokenizer_id);
    write_u32(&mut buf, ids.len() as u32);
    for &id in ids {
        write_u32(&mut buf, id);
    }
    sha256_hex(&buf)
}

/// Computes `uketori:manifest:v1` digest over a `FinalManifest` (excluding `manifest_digest`).
pub fn compute_manifest_digest(m: &FinalManifest) -> String {
    let mut buf = Vec::with_capacity(256 + m.group_spans.len() * 128);
    buf.extend_from_slice(b"uketori:manifest:v1\0");
    write_string(&mut buf, &m.request_id);
    write_u64(&mut buf, m.attempt);
    write_u64(&mut buf, m.snapshot_seq);
    write_i64(&mut buf, m.valid_at);
    write_string(&mut buf, &m.scope);
    write_u64(&mut buf, m.permission_epoch);
    write_u64(&mut buf, m.context_epoch);
    write_string(&mut buf, &m.model_id);
    write_string(&mut buf, &m.backend_revision);
    write_string(&mut buf, &m.tokenizer_id);
    write_u8(&mut buf, u8::from(m.tokenizer_exact));
    write_string(&mut buf, &m.payload_sha256);
    write_u64(&mut buf, m.payload_byte_len as u64);
    write_u64(&mut buf, m.total_tokens as u64);
    write_string(&mut buf, &m.complete_token_digest);
    write_u32(&mut buf, m.group_spans.len() as u32);
    for span in &m.group_spans {
        write_string(&mut buf, &span.fact_id);
        write_string(&mut buf, &span.rev_digest);
        write_u64(&mut buf, span.byte_start as u64);
        write_u64(&mut buf, span.byte_end as u64);
        write_u64(&mut buf, span.token_start as u64);
        write_u64(&mut buf, span.token_end as u64);
        write_u8(&mut buf, u8::from(span.complete_atomic_group));
    }
    sha256_hex(&buf)
}

fn encode_attestation_fields(buf: &mut Vec<u8>, att: &ConsumerAttestation) {
    write_string(buf, &att.adapter_id);
    write_string(buf, &att.request_id);
    write_u64(buf, att.attempt);
    write_u64(buf, att.assurance.as_u64());
    write_string(buf, &att.tokenizer_id);
    write_string(buf, &att.accepted_token_digest);
    write_u64(buf, att.accepted_token_count as u64);
    write_u64(buf, att.accepted_byte_len as u64);
    write_u8(buf, u8::from(att.server_truncated));
    write_u64(buf, att.permission_epoch);
    write_u64(buf, att.context_epoch);
}

/// Computes `uketori:l3-hmac-witness:v2.1` HMAC-SHA256 witness over a `ConsumerAttestation`.
pub fn compute_l3_hmac_witness(hmac_key: &[u8], att: &ConsumerAttestation) -> String {
    let mut buf = Vec::with_capacity(256);
    buf.extend_from_slice(b"uketori:l3-hmac-witness:v2.1\0");
    encode_attestation_fields(&mut buf, att);
    hmac_sha256_hex(hmac_key, &buf)
}

/// Computes `uketori:l2-timings-witness:v2.1` SHA-256 witness over a `ConsumerAttestation`.
pub fn compute_l2_timings_witness(att: &ConsumerAttestation) -> String {
    let mut buf = Vec::with_capacity(256);
    buf.extend_from_slice(b"uketori:l2-timings-witness:v2.1\0");
    encode_attestation_fields(&mut buf, att);
    sha256_hex(&buf)
}

// ---------------------------------------------------------------------------
// `.bsrc` 4,096-byte Page Merkle `Bproof` bridge
// ---------------------------------------------------------------------------

/// Computes the 4,096-byte page Merkle root (`0x00 || page` leaves, `0x01 || left || right`
/// internal nodes, odd-node promotion) as lowercase hex.
pub fn compute_bsrc_merkle_root_4k(bsrc_bytes: &[u8]) -> String {
    let mut level: Vec<[u8; 32]> = if bsrc_bytes.is_empty() {
        vec![sha256_bytes(&[0x00])]
    } else {
        bsrc_bytes
            .chunks(BSRC_MERKLE_PAGE_SIZE)
            .map(|page| {
                let mut leaf = Vec::with_capacity(1 + page.len());
                leaf.push(0x00);
                leaf.extend_from_slice(page);
                sha256_bytes(&leaf)
            })
            .collect()
    };

    let mut internal = [0u8; 65];
    internal[0] = 0x01;
    while level.len() > 1 {
        let mut next = Vec::with_capacity((level.len() + 1) / 2);
        let mut i = 0;
        while i + 1 < level.len() {
            internal[1..33].copy_from_slice(&level[i]);
            internal[33..65].copy_from_slice(&level[i + 1]);
            next.push(sha256_bytes(&internal));
            i += 2;
        }
        if i < level.len() {
            next.push(level[i]);
        }
        level = next;
    }

    bytes_to_lower_hex(&level[0])
}

/// Formats a canonical `.bsrc` Merkle-anchored provenance URI.
pub fn format_bsrc_provenance_uri(source_id: u32, merkle_root_hex: &str) -> String {
    format!("bsrc://{source_id}#merkle={merkle_root_hex}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nist_sha256_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // Multi-block padding boundary check (55, 56, 64 bytes)
        assert_eq!(
            sha256_hex(&vec![b'a'; 55]),
            "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"
        );
        assert_eq!(
            sha256_hex(&vec![b'a'; 56]),
            "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"
        );
        assert_eq!(
            sha256_hex(&vec![b'a'; 64]),
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"
        );
    }

    #[test]
    fn test_rfc4231_hmac_sha256_vectors() {
        // Test Case 1
        assert_eq!(
            hmac_sha256_hex(&[0x0b; 20], b"Hi There"),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        // Test Case 2
        assert_eq!(
            hmac_sha256_hex(b"Jefe", b"what do ya want for nothing?"),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        // Test Case 6 (key longer than 64-byte block size)
        assert_eq!(
            hmac_sha256_hex(
                &[0xaa; 131],
                b"Test Using Larger Than Block-Size Key - Hash Key First"
            ),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }

    #[test]
    fn test_ct_eq_bytes() {
        assert!(ct_eq_bytes(b"", b""));
        assert!(ct_eq_bytes(b"uketori-v1", b"uketori-v1"));
        assert!(!ct_eq_bytes(b"uketori-v1", b"uketori-v2"));
        assert!(!ct_eq_bytes(b"short", b"longer"));
        assert!(!ct_eq_bytes(b"longer", b"short"));
    }

    #[test]
    fn test_go_uketori_raw_fact_bundle_digests_and_commit() {
        let mut ev = FactEvent {
            fact_id: String::from("f1"),
            op: OpKind::Assert,
            entity: String::from("svc"),
            attribute: String::from("timeout"),
            value: String::from("30"),
            canonical_decimal: String::from("30"),
            unit: String::from("s"),
            polarity: Polarity::Affirmative,
            exception: String::from(""),
            provenance_uri: String::from("doc://spec"),
            provenance_rev: String::from("r1"),
            byte_span: [0, 12],
            raw_source: String::from("timeout=30s"),
            source: String::from("spec"),
            authority_priority: 10,
            scope: String::from("prod"),
            permission_epoch: 0, // should default to 1 in commit_fact_revision
            depends_on_revs: vec![String::from("dep-b"), String::from("dep-a")],
            mandatory_exception_of_fact: String::from(""),
            scoped_summary_approved: true,
            valid_from: 1,
            valid_to: 100,
            observed_at: 2,
            published_at: 3,
            expected_previous_rev: None,
        };

        let rev = commit_fact_revision(7, 0, ev.clone());
        assert_eq!(rev.seq, 7);
        assert_eq!(rev.record_index, 0);
        assert_eq!(rev.event.permission_epoch, 1);
        assert_eq!(rev.rev_digest(), rev.scoped_bundle_digest.as_str());
        assert_eq!(rev.raw_digest.len(), 64);
        assert_eq!(rev.canonical_fact_digest.len(), 64);
        assert_eq!(rev.scoped_bundle_digest.len(), 64);

        // depends_on_revs order invariance
        ev.depends_on_revs.reverse();
        let rev_reordered = commit_fact_revision(7, 0, ev.clone());
        assert_eq!(rev.canonical_fact_digest, rev_reordered.canonical_fact_digest);
        assert_eq!(rev.scoped_bundle_digest, rev_reordered.scoped_bundle_digest);

        // Ingest payload digest distinguishes expected_previous_rev None vs Some
        let d_none = compute_ingest_payload_digest(std::slice::from_ref(&ev));
        ev.expected_previous_rev = Some(String::from("prev-rev-1"));
        let d_some = compute_ingest_payload_digest(std::slice::from_ref(&ev));
        assert_ne!(d_none, d_some);

        // Head anchor digest sensitivity
        let h1 = compute_head_anchor_digest(1, "txhash");
        let h2 = compute_head_anchor_digest(2, "txhash");
        assert_ne!(h1, h2);
        assert_eq!(h1.len(), 64);
    }

    #[test]
    fn test_direct_domain_digests_and_witnesses() {
        let tok_a = compute_token_digest("bvocab:v1", &[1, 2, 3]);
        let tok_b = compute_token_digest("bvocab:v1", &[1, 2, 4]);
        assert_eq!(tok_a.len(), 64);
        assert_ne!(tok_a, tok_b);

        let m = FinalManifest {
            request_id: String::from("req-1"),
            attempt: 1,
            snapshot_seq: 5,
            valid_at: 10,
            scope: String::from("default"),
            permission_epoch: 1,
            context_epoch: 2,
            model_id: String::from("m1"),
            backend_revision: String::from("rev1"),
            tokenizer_id: String::from("bvocab:v1"),
            tokenizer_exact: true,
            payload_sha256: sha256_hex(b"hello"),
            payload_byte_len: 5,
            total_tokens: 3,
            complete_token_digest: tok_a.clone(),
            group_spans: vec![GroupSpan {
                fact_id: String::from("f1"),
                rev_digest: String::from("abc"),
                byte_start: 0,
                byte_end: 5,
                token_start: 0,
                token_end: 3,
                complete_atomic_group: true,
            }],
            manifest_digest: String::new(),
        };
        let md1 = compute_manifest_digest(&m);
        let mut m2 = m.clone();
        m2.manifest_digest = String::from("ignored-self-digest");
        assert_eq!(md1, compute_manifest_digest(&m2));
        m2.total_tokens = 4;
        assert_ne!(md1, compute_manifest_digest(&m2));

        let att = ConsumerAttestation {
            adapter_id: String::from("adp-1"),
            request_id: String::from("req-1"),
            attempt: 1,
            assurance: AssuranceLevel::L3Admitted,
            tokenizer_id: String::from("bvocab:v1"),
            accepted_token_digest: tok_a,
            accepted_token_count: 3,
            accepted_byte_len: 5,
            server_truncated: false,
            permission_epoch: 1,
            context_epoch: 2,
            witness_digest: String::new(),
        };
        let l3 = compute_l3_hmac_witness(b"secret-key", &att);
        let l3_other = compute_l3_hmac_witness(b"other-key", &att);
        let l2 = compute_l2_timings_witness(&att);
        assert_eq!(l3.len(), 64);
        assert_ne!(l3, l3_other);
        assert_ne!(l3, l2);
    }

    #[test]
    fn test_bsrc_merkle_4k_and_tamper_detection() {
        // Empty input -> single empty leaf 0x00
        assert_eq!(compute_bsrc_merkle_root_4k(&[]), sha256_hex(&[0x00]));

        // Single page
        let single = vec![0x42u8; 128];
        let mut expected_single = vec![0x00];
        expected_single.extend_from_slice(&single);
        assert_eq!(
            compute_bsrc_merkle_root_4k(&single),
            sha256_hex(&expected_single)
        );

        // 3 pages -> tests internal hashing and odd-node promotion
        let mut data = vec![0x11u8; 4096];
        data.extend(vec![0x22u8; 4096]);
        data.extend(vec![0x33u8; 100]);

        let root = compute_bsrc_merkle_root_4k(&data);
        let mut p0 = vec![0x00];
        p0.extend_from_slice(&data[0..4096]);
        let mut p1 = vec![0x00];
        p1.extend_from_slice(&data[4096..8192]);
        let mut p2 = vec![0x00];
        p2.extend_from_slice(&data[8192..]);
        let l0 = sha256_bytes(&p0);
        let l1 = sha256_bytes(&p1);
        let l2 = sha256_bytes(&p2);
        let mut n01 = [0u8; 65];
        n01[0] = 0x01;
        n01[1..33].copy_from_slice(&l0);
        n01[33..65].copy_from_slice(&l1);
        let h01 = sha256_bytes(&n01);
        let mut r = [0u8; 65];
        r[0] = 0x01;
        r[1..33].copy_from_slice(&h01);
        r[33..65].copy_from_slice(&l2);
        assert_eq!(root, sha256_hex(&r));

        // 1-byte tamper in page 2 changes root
        let mut tampered = data.clone();
        tampered[4096 + 7] ^= 0x01;
        assert_ne!(root, compute_bsrc_merkle_root_4k(&tampered));

        assert_eq!(
            format_bsrc_provenance_uri(42, &root),
            format!("bsrc://42#merkle={root}")
        );
    }
}
