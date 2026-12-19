//! Phase 22 SW4: `.bvocab` v1 exact L1 tokenizer, `Closure(S) ⊆ S` subset selector,
//! and adaptive full-string retokenized renderer (`#184 P22-SW4`).
//!
//! Compatible with `#![forbid(unsafe_code)]`, `0` external crates, and `wasm32-unknown-unknown`.

use std::collections::{BTreeMap, BTreeSet};

use super::crypto_digest::compute_token_digest;
use super::types::*;

/// 8-byte magic header identifying Babelea `.bvocab` v1 binary files.
const BVOCAB_MAGIC: [u8; 8] = *b"BVOC\x00\x01\x00\x00";
const BVOCAB_VERSION: u32 = 1;
const BVOCAB_HEADER_SIZE: usize = 64;
const BVOCAB_FLAGS_RAW_BYTES: u32 = 2;
const FIRST_BYTE_BOUNDS_LEN: usize = 257;
/// Hard cap on candidate count per closure selection call to prevent quadratic memory DoS.
pub const MAX_CLOSURE_CANDIDATES: usize = 2_048;

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0100_0000_01b3;

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = FNV1A_OFFSET_BASIS;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

#[inline]
fn align4_pad(len: usize) -> usize {
    (4 - (len % 4)) % 4
}

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, &'static str> {
    let slice = bytes.get(off..off + 2).ok_or("truncated bvocab u16")?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, &'static str> {
    let slice = bytes.get(off..off + 4).ok_or("truncated bvocab u32")?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_u64_le(bytes: &[u8], off: usize) -> Result<u64, &'static str> {
    let slice = bytes.get(off..off + 8).ok_or("truncated bvocab u64")?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

// ============================================================================
// 1. Tokenizers implementing `ExactOrEstimatedTokenizer`
// ============================================================================

/// Pure-Rust, zero-dependency `.bvocab` v1 exact longest-match subword tokenizer (`L1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BvocabExactTokenizer {
    id: String,
    delimiter: u32,
    delimiter_text: String,
    flags: u32,
    /// Lexicographically sorted `(piece_bytes, rank)` entries.
    sorted_pieces: Vec<(Vec<u8>, u32)>,
    first_byte_bounds: [u32; FIRST_BYTE_BOUNDS_LEN],
    max_piece_len: usize,
}

impl BvocabExactTokenizer {
    /// Build a `.bvocab` exact tokenizer with all 256 single-byte fallback pieces (`0..256`)
    /// plus any additional non-empty subword byte slices starting at rank `256`.
    pub fn from_subwords(id: &str, extra_subwords: &[&[u8]]) -> Self {
        let mut seen = BTreeSet::<Vec<u8>>::new();
        let mut pieces: Vec<(Vec<u8>, u32)> = Vec::with_capacity(256 + extra_subwords.len());

        for b in 0u8..=255u8 {
            let p = vec![b];
            seen.insert(p.clone());
            pieces.push((p, b as u32));
        }

        let mut next_rank: u32 = 256;
        for &sub in extra_subwords {
            if sub.is_empty() {
                continue;
            }
            let p = sub.to_vec();
            if seen.insert(p.clone()) {
                pieces.push((p, next_rank));
                next_rank = next_rank.saturating_add(1);
            }
        }

        Self::from_unsorted_pieces(
            id.to_string(),
            next_rank,
            "<|endoftext|>".to_string(),
            BVOCAB_FLAGS_RAW_BYTES,
            pieces,
        )
    }

    fn from_unsorted_pieces(
        id: String,
        delimiter: u32,
        delimiter_text: String,
        flags: u32,
        mut pieces: Vec<(Vec<u8>, u32)>,
    ) -> Self {
        pieces.sort_by(|a, b| a.0.cmp(&b.0));

        let mut first_byte_bounds = [0u32; FIRST_BYTE_BOUNDS_LEN];
        let mut max_piece_len = 0usize;
        for (i, (p, _)) in pieces.iter().enumerate() {
            if !p.is_empty() {
                let fb = p[0] as usize;
                first_byte_bounds[fb + 1] = (i + 1) as u32;
                if p.len() > max_piece_len {
                    max_piece_len = p.len();
                }
            }
        }
        for b in 1..FIRST_BYTE_BOUNDS_LEN {
            if first_byte_bounds[b] < first_byte_bounds[b - 1] {
                first_byte_bounds[b] = first_byte_bounds[b - 1];
            }
        }

        Self {
            id,
            delimiter,
            delimiter_text,
            flags,
            sorted_pieces: pieces,
            first_byte_bounds,
            max_piece_len,
        }
    }

    /// Number of vocabulary pieces in this tokenizer.
    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.sorted_pieces.len()
    }

    /// Serialize to canonical Babelea `.bvocab` v1 binary format (64-byte header + payload).
    pub fn to_bvocab_v1_bytes(&self) -> Vec<u8> {
        let num_pieces = self.sorted_pieces.len() as u32;
        let num_merges = 0u32;
        let id_bytes = self.id.as_bytes();
        let delim_bytes = self.delimiter_text.as_bytes();

        let max_rank = self
            .sorted_pieces
            .iter()
            .map(|(_, r)| *r)
            .max()
            .unwrap_or(0);
        let dense_rank_limit: u32 = if (max_rank as usize) < self.sorted_pieces.len().saturating_mul(2)
            && (max_rank as usize) < 1_048_576
        {
            max_rank + 1
        } else {
            0
        };

        let mut piece_blob = Vec::new();
        let mut sorted_offsets = Vec::with_capacity(self.sorted_pieces.len() + 1);
        let mut sorted_ranks = Vec::with_capacity(self.sorted_pieces.len());
        sorted_offsets.push(0u32);
        for (p, r) in &self.sorted_pieces {
            piece_blob.extend_from_slice(p);
            sorted_offsets.push(piece_blob.len() as u32);
            sorted_ranks.push(*r);
        }
        let piece_blob_len = piece_blob.len() as u32;

        // Build payload
        let mut payload = Vec::new();
        payload.extend_from_slice(id_bytes);
        payload.extend_from_slice(delim_bytes);
        let meta_pad = align4_pad(id_bytes.len() + delim_bytes.len());
        payload.resize(payload.len() + meta_pad, 0);

        for &bound in &self.first_byte_bounds {
            payload.extend_from_slice(&bound.to_le_bytes());
        }
        for &off in &sorted_offsets {
            payload.extend_from_slice(&off.to_le_bytes());
        }
        for &r in &sorted_ranks {
            payload.extend_from_slice(&r.to_le_bytes());
        }
        payload.extend_from_slice(&piece_blob);
        let blob_pad = align4_pad(piece_blob.len());
        payload.resize(payload.len() + blob_pad, 0);

        if dense_rank_limit > 0 {
            let mut rank_to_sorted = vec![u32::MAX; dense_rank_limit as usize];
            for (sorted_idx, (_, r)) in self.sorted_pieces.iter().enumerate() {
                rank_to_sorted[*r as usize] = sorted_idx as u32;
            }
            for &idx in &rank_to_sorted {
                payload.extend_from_slice(&idx.to_le_bytes());
            }
        } else {
            let mut sparse: Vec<(u32, u32)> = self
                .sorted_pieces
                .iter()
                .enumerate()
                .map(|(idx, (_, r))| (*r, idx as u32))
                .collect();
            sparse.sort_by_key(|&(r, _)| r);
            for (r, idx) in sparse {
                payload.extend_from_slice(&r.to_le_bytes());
                payload.extend_from_slice(&idx.to_le_bytes());
            }
        }

        // Build 64-byte header
        let mut out = Vec::with_capacity(BVOCAB_HEADER_SIZE + payload.len());
        out.extend_from_slice(&BVOCAB_MAGIC); // 0..8
        out.extend_from_slice(&BVOCAB_VERSION.to_le_bytes()); // 8..12
        out.extend_from_slice(&self.flags.to_le_bytes()); // 12..16
        out.extend_from_slice(&self.delimiter.to_le_bytes()); // 16..20
        out.extend_from_slice(&num_pieces.to_le_bytes()); // 20..24
        out.extend_from_slice(&num_merges.to_le_bytes()); // 24..28
        out.extend_from_slice(&(id_bytes.len() as u16).to_le_bytes()); // 28..30
        out.extend_from_slice(&(delim_bytes.len() as u16).to_le_bytes()); // 30..32
        out.extend_from_slice(&dense_rank_limit.to_le_bytes()); // 32..36
        out.extend_from_slice(&piece_blob_len.to_le_bytes()); // 36..40
        out.extend_from_slice(&0u64.to_le_bytes()); // 40..48 reserved=0

        let hdr_fnv1a = fnv1a_64(&out[0..48]);
        let pay_fnv1a = fnv1a_64(&payload);
        out.extend_from_slice(&hdr_fnv1a.to_le_bytes()); // 48..56
        out.extend_from_slice(&pay_fnv1a.to_le_bytes()); // 56..64
        out.extend_from_slice(&payload);
        out
    }

    /// Parse and verify a canonical Babelea `.bvocab` v1 binary image.
    pub fn from_bvocab_v1_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() < BVOCAB_HEADER_SIZE {
            return Err("bvocab header truncated");
        }
        if bytes[0..8] != BVOCAB_MAGIC {
            return Err("invalid bvocab magic");
        }
        let version = read_u32_le(bytes, 8)?;
        if version != BVOCAB_VERSION {
            return Err("unsupported bvocab version");
        }
        let flags = read_u32_le(bytes, 12)?;
        let delimiter = read_u32_le(bytes, 16)?;
        let num_pieces = read_u32_le(bytes, 20)? as usize;
        let num_merges = read_u32_le(bytes, 24)? as usize;
        let id_len = read_u16_le(bytes, 28)? as usize;
        let delim_text_len = read_u16_le(bytes, 30)? as usize;
        let dense_rank_limit = read_u32_le(bytes, 32)? as usize;
        let piece_blob_len = read_u32_le(bytes, 36)? as usize;
        let reserved = read_u64_le(bytes, 40)?;
        if reserved != 0 {
            return Err("bvocab reserved field must be zero");
        }
        let hdr_fnv1a = read_u64_le(bytes, 48)?;
        let pay_fnv1a = read_u64_le(bytes, 56)?;

        let actual_hdr = fnv1a_64(&bytes[0..48]);
        if actual_hdr != hdr_fnv1a {
            return Err("bvocab header checksum mismatch");
        }
        let payload = &bytes[BVOCAB_HEADER_SIZE..];
        let actual_pay = fnv1a_64(payload);
        if actual_pay != pay_fnv1a {
            return Err("bvocab payload checksum mismatch");
        }
        if num_pieces == 0 {
            return Err("bvocab vocabulary is empty");
        }

        let mut cursor = 0usize;
        let id_slice = payload
            .get(cursor..cursor + id_len)
            .ok_or("truncated bvocab id")?;
        let id = std::str::from_utf8(id_slice)
            .map_err(|_| "invalid utf8 in bvocab id")?
            .to_string();
        cursor += id_len;

        let delim_slice = payload
            .get(cursor..cursor + delim_text_len)
            .ok_or("truncated bvocab delimiter_text")?;
        let delimiter_text = std::str::from_utf8(delim_slice)
            .map_err(|_| "invalid utf8 in bvocab delimiter_text")?
            .to_string();
        cursor += delim_text_len;
        cursor += align4_pad(id_len + delim_text_len);

        // first_byte_bounds: [u32; 257]
        let fbb_bytes = FIRST_BYTE_BOUNDS_LEN
            .checked_mul(4)
            .ok_or("bvocab overflow")?;
        if payload.len() < cursor.saturating_add(fbb_bytes) {
            return Err("truncated bvocab first_byte_bounds");
        }
        let mut first_byte_bounds = [0u32; FIRST_BYTE_BOUNDS_LEN];
        for (i, slot) in first_byte_bounds.iter_mut().enumerate() {
            *slot = read_u32_le(payload, cursor + i * 4)?;
        }
        for i in 0..256 {
            if first_byte_bounds[i] > first_byte_bounds[i + 1] {
                return Err("non-monotonic bvocab first_byte_bounds");
            }
        }
        if (first_byte_bounds[256] as usize) > num_pieces {
            return Err("bvocab first_byte_bounds exceeds num_pieces");
        }
        cursor += fbb_bytes;

        // sorted_offsets: [u32; num_pieces + 1]
        let off_count = num_pieces.checked_add(1).ok_or("bvocab overflow")?;
        let off_bytes = off_count.checked_mul(4).ok_or("bvocab overflow")?;
        if payload.len() < cursor.saturating_add(off_bytes) {
            return Err("truncated bvocab sorted_offsets");
        }
        let mut sorted_offsets = Vec::with_capacity(off_count);
        for i in 0..off_count {
            sorted_offsets.push(read_u32_le(payload, cursor + i * 4)? as usize);
        }
        cursor += off_bytes;

        // sorted_ranks: [u32; num_pieces]
        let rank_bytes = num_pieces.checked_mul(4).ok_or("bvocab overflow")?;
        if payload.len() < cursor.saturating_add(rank_bytes) {
            return Err("truncated bvocab sorted_ranks");
        }
        let mut sorted_ranks = Vec::with_capacity(num_pieces);
        for i in 0..num_pieces {
            sorted_ranks.push(read_u32_le(payload, cursor + i * 4)?);
        }
        cursor += rank_bytes;

        // piece_blob + 4B align pad
        if payload.len() < cursor.saturating_add(piece_blob_len) {
            return Err("truncated bvocab piece_blob");
        }
        let piece_blob = &payload[cursor..cursor + piece_blob_len];
        cursor += piece_blob_len;
        cursor += align4_pad(piece_blob_len);

        // decode table validation
        let decode_bytes = if dense_rank_limit > 0 {
            dense_rank_limit.checked_mul(4).ok_or("bvocab overflow")?
        } else {
            num_pieces.checked_mul(8).ok_or("bvocab overflow")?
        };
        if payload.len() < cursor.saturating_add(decode_bytes) {
            return Err("truncated bvocab decode table");
        }
        cursor += decode_bytes;

        // merge rules validation
        let merge_bytes = num_merges.checked_mul(12).ok_or("bvocab overflow")?;
        if payload.len() < cursor.saturating_add(merge_bytes) {
            return Err("truncated bvocab merge rules");
        }

        let mut sorted_pieces = Vec::with_capacity(num_pieces);
        let mut max_piece_len = 0usize;
        for i in 0..num_pieces {
            let start = sorted_offsets[i];
            let end = sorted_offsets[i + 1];
            if end < start || end > piece_blob.len() {
                return Err("invalid bvocab piece offset bounds");
            }
            let p = piece_blob[start..end].to_vec();
            if p.len() > max_piece_len {
                max_piece_len = p.len();
            }
            sorted_pieces.push((p, sorted_ranks[i]));
        }

        Ok(Self {
            id,
            delimiter,
            delimiter_text,
            flags,
            sorted_pieces,
            first_byte_bounds,
            max_piece_len,
        })
    }
}

impl ExactOrEstimatedTokenizer for BvocabExactTokenizer {
    fn tokenizer_id(&self) -> &str {
        &self.id
    }

    fn is_exact(&self) -> bool {
        true
    }

    fn tokenize_full(&self, text: &str) -> Result<Tokenization, &'static str> {
        let bytes = text.as_bytes();
        let mut ids = Vec::with_capacity(bytes.len() / 2 + 1);
        let mut byte_spans = Vec::with_capacity(bytes.len() / 2 + 1);
        let mut pos = 0usize;

        while pos < bytes.len() {
            let fb = bytes[pos] as usize;
            let start_idx = self.first_byte_bounds[fb] as usize;
            let end_idx = self.first_byte_bounds[fb + 1] as usize;
            let rem = &bytes[pos..bytes.len().min(pos + self.max_piece_len.max(1))];

            let mut best_len = 0usize;
            let mut best_rank: Option<u32> = None;

            for (piece, rank) in &self.sorted_pieces[start_idx..end_idx] {
                if piece.len() > rem.len() {
                    continue;
                }
                if rem.starts_with(piece) && piece.len() > best_len {
                    best_len = piece.len();
                    best_rank = Some(*rank);
                }
            }

            let rank = best_rank.ok_or("unmapped byte in bvocab exact tokenizer")?;
            ids.push(rank);
            byte_spans.push([pos, pos + best_len]);
            pos += best_len;
        }

        let complete_token_digest = compute_token_digest(&self.id, &ids);
        Ok(Tokenization {
            tokenizer_id: self.id.clone(),
            exact_model_tokens: true,
            strict_upper_bound: false,
            ids,
            byte_spans,
            complete_token_digest,
        })
    }

    fn count_tokens_full(&self, text: &str) -> Result<usize, &'static str> {
        let bytes = text.as_bytes();
        let mut count = 0usize;
        let mut pos = 0usize;
        let max_len = self.max_piece_len.max(1);

        while pos < bytes.len() {
            let fb = bytes[pos] as usize;
            let start_idx = self.first_byte_bounds[fb] as usize;
            let end_idx = self.first_byte_bounds[fb + 1] as usize;
            let rem = &bytes[pos..bytes.len().min(pos + max_len)];

            let mut best_len = 0usize;
            for (piece, _) in &self.sorted_pieces[start_idx..end_idx] {
                let plen = piece.len();
                if plen > best_len && plen <= rem.len() && rem.starts_with(piece) {
                    best_len = plen;
                }
            }
            if best_len == 0 {
                return Err("unmapped byte in bvocab exact tokenizer");
            }
            count += 1;
            pos += best_len;
        }
        Ok(count)
    }
}

/// Exact adapter wrapping any `crate::tokenizer::Tokenizer`.
pub struct BabeleaTokenizerExactAdapter<'a, T: crate::tokenizer::Tokenizer + ?Sized> {
    inner: &'a T,
}

impl<'a, T: crate::tokenizer::Tokenizer + ?Sized> BabeleaTokenizerExactAdapter<'a, T> {
    #[inline]
    pub fn new(inner: &'a T) -> Self {
        Self { inner }
    }
}

impl<'a, T: crate::tokenizer::Tokenizer + ?Sized> ExactOrEstimatedTokenizer
    for BabeleaTokenizerExactAdapter<'a, T>
{
    fn tokenizer_id(&self) -> &str {
        self.inner.id()
    }

    fn is_exact(&self) -> bool {
        self.inner.is_exact_model_bpe()
    }

    fn tokenize_full(&self, text: &str) -> Result<Tokenization, &'static str> {
        let ids = self.inner.encode_text(text);
        let bytes = text.as_bytes();
        let total_len = bytes.len();
        let mut byte_spans = Vec::with_capacity(ids.len());
        let mut cursor = 0usize;

        for &tok in &ids {
            let decoded = self.inner.decode(&[tok]);
            let db = decoded.as_bytes();

            if !db.is_empty()
                && cursor.saturating_add(db.len()) <= total_len
                && &bytes[cursor..cursor + db.len()] == db
            {
                byte_spans.push([cursor, cursor + db.len()]);
                cursor += db.len();
            } else if !db.is_empty() && cursor < total_len {
                // Allow monotonic forward alignment if tokenizer skips leading whitespace
                // or emits placeholder text for non-invertible tokens.
                let search_end = total_len.min(cursor.saturating_add(64 + db.len()));
                let window = &bytes[cursor..search_end];
                if let Some(rel) = window.windows(db.len()).position(|w| w == db) {
                    let s = cursor + rel;
                    let e = s + db.len();
                    byte_spans.push([s, e]);
                    cursor = e;
                } else {
                    let e = cursor.saturating_add(db.len()).min(total_len);
                    byte_spans.push([cursor, e]);
                    cursor = e;
                }
            } else {
                byte_spans.push([cursor, cursor]);
            }
        }

        let complete_token_digest = compute_token_digest(self.inner.id(), &ids);
        let exact = self.is_exact();
        Ok(Tokenization {
            tokenizer_id: self.inner.id().to_string(),
            exact_model_tokens: exact,
            strict_upper_bound: false,
            ids,
            byte_spans,
            complete_token_digest,
        })
    }

    fn count_tokens_full(&self, text: &str) -> Result<usize, &'static str> {
        Ok(self.inner.encode_text(text).len())
    }
}

/// Offline `L0` byte heuristic estimator: `ceil(ascii / 3) + ceil(1.15 * non_ascii)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct L0ByteEstimator;

impl L0ByteEstimator {
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl ExactOrEstimatedTokenizer for L0ByteEstimator {
    fn tokenizer_id(&self) -> &str {
        "uketori-byte-estimator-v1"
    }

    fn is_exact(&self) -> bool {
        false
    }

    fn tokenize_full(&self, text: &str) -> Result<Tokenization, &'static str> {
        let bytes = text.as_bytes();
        let mut ascii_bytes = 0usize;
        let mut non_ascii_bytes = 0usize;
        for &b in bytes {
            if b < 0x80 {
                ascii_bytes += 1;
            } else {
                non_ascii_bytes += 1;
            }
        }
        let ascii_toks = ascii_bytes.div_ceil(3);
        let non_ascii_toks = ((non_ascii_bytes as f64) * 1.15).ceil() as usize;
        let total = ascii_toks + non_ascii_toks;

        let mut ids = Vec::with_capacity(total);
        let mut byte_spans = Vec::with_capacity(total);
        if total > 0 {
            let len = bytes.len();
            for i in 0..total {
                let s = (i * len) / total;
                let e = (((i + 1) * len) / total).max(s);
                ids.push(i as u32);
                byte_spans.push([s, e]);
            }
        }

        let complete_token_digest = compute_token_digest(self.tokenizer_id(), &ids);
        Ok(Tokenization {
            tokenizer_id: self.tokenizer_id().to_string(),
            exact_model_tokens: false,
            strict_upper_bound: false,
            ids,
            byte_spans,
            complete_token_digest,
        })
    }

    fn count_tokens_full(&self, text: &str) -> Result<usize, &'static str> {
        let mut ascii_bytes = 0usize;
        let mut non_ascii_bytes = 0usize;
        for &b in text.as_bytes() {
            if b < 0x80 {
                ascii_bytes += 1;
            } else {
                non_ascii_bytes += 1;
            }
        }
        let ascii_toks = ascii_bytes.div_ceil(3);
        let non_ascii_toks = ((non_ascii_bytes as f64) * 1.15).ceil() as usize;
        Ok(ascii_toks + non_ascii_toks)
    }
}

/// Offline `L0` conservative strict upper-bound tokenizer: `1 byte = 1 token + 4 framing tokens`.
#[derive(Clone, Copy, Debug, Default)]
pub struct StrictByteUpperBoundTokenizer;

impl StrictByteUpperBoundTokenizer {
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl ExactOrEstimatedTokenizer for StrictByteUpperBoundTokenizer {
    fn tokenizer_id(&self) -> &str {
        "uketori-strict-byte-ub-v1"
    }

    fn is_exact(&self) -> bool {
        false
    }

    fn is_strict_upper_bound(&self) -> bool {
        true
    }

    fn tokenize_full(&self, text: &str) -> Result<Tokenization, &'static str> {
        let bytes = text.as_bytes();
        let mut ids = Vec::with_capacity(bytes.len() + 4);
        let mut byte_spans = Vec::with_capacity(bytes.len() + 4);

        for (i, &b) in bytes.iter().enumerate() {
            ids.push(b as u32);
            byte_spans.push([i, i + 1]);
        }
        let end = bytes.len();
        for f in 0u32..4u32 {
            ids.push(0x100 + f);
            byte_spans.push([end, end]);
        }

        let complete_token_digest = compute_token_digest(self.tokenizer_id(), &ids);
        Ok(Tokenization {
            tokenizer_id: self.tokenizer_id().to_string(),
            exact_model_tokens: false,
            strict_upper_bound: true,
            ids,
            byte_spans,
            complete_token_digest,
        })
    }

    fn count_tokens_full(&self, text: &str) -> Result<usize, &'static str> {
        Ok(text.len() + 4)
    }
}

// ============================================================================
// 2. Standard 11-Budget Sweep
// ============================================================================

/// Returns the canonical 11-point budget ladder:
/// `0, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192`, and `BudgetSpec::full(0)`.
pub fn standard_11_budgets() -> [BudgetSpec; 11] {
    [
        BudgetSpec::tokens(0),
        BudgetSpec::tokens(32),
        BudgetSpec::tokens(64),
        BudgetSpec::tokens(128),
        BudgetSpec::tokens(256),
        BudgetSpec::tokens(512),
        BudgetSpec::tokens(1024),
        BudgetSpec::tokens(2048),
        BudgetSpec::tokens(4096),
        BudgetSpec::tokens(8192),
        BudgetSpec::full(0),
    ]
}

// ============================================================================
// 3. Adaptive Formatting & Span Alignment Helpers
// ============================================================================

const FACT_DSL_HEADER: &str = "#FACT_DSL v1 (id entity attr=value unit pol exc)\n";
const TSV_HEADER: &str = "#FORMAT:TSV_EVIDENCE_V1 (compact tab-separated atomic fact table)\nid\tentity\tattribute\tvalue\tunit\tpol\texception\n";

fn short_polarity_dsl(p: Polarity) -> &'static str {
    match p {
        Polarity::Affirmative => "aff",
        Polarity::Negative => "neg",
        Polarity::Uncertain => "unc",
    }
}

fn short_polarity_tsv(p: Polarity) -> &'static str {
    match p {
        Polarity::Affirmative => "+",
        Polarity::Negative => "-",
        Polarity::Uncertain => "?",
    }
}

fn format_group_row(format: FormatKind, g: &AtomicFactGroup) -> String {
    match format {
        FormatKind::Prose | FormatKind::Adaptive => {
            let unit_part = if g.unit.is_empty() {
                String::new()
            } else {
                format!(" {}", g.unit)
            };
            let exc_part = if g.exception.is_empty() {
                String::new()
            } else {
                format!("; exception: {}", g.exception)
            };
            format!(
                "Recorded fact {}: the {} of {} is {}{} (polarity: {}{}).",
                g.fact_id,
                g.attribute,
                g.entity,
                g.value,
                unit_part,
                g.polarity.as_str(),
                exc_part
            )
        }
        FormatKind::FactDsl => {
            let unit_part = if g.unit.is_empty() {
                String::new()
            } else {
                format!(" {}", g.unit)
            };
            let exc_part = if g.exception.is_empty() {
                String::new()
            } else {
                format!(" !{}", g.exception)
            };
            format!(
                "fact({}) {} {}={}{} pol={}{}",
                g.fact_id,
                g.entity,
                g.attribute,
                g.value,
                unit_part,
                short_polarity_dsl(g.polarity),
                exc_part
            )
        }
        FormatKind::Tsv => {
            format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                g.fact_id,
                g.entity,
                g.attribute,
                g.value,
                g.unit,
                short_polarity_tsv(g.polarity),
                g.exception
            )
        }
    }
}

fn format_header(format: FormatKind) -> &'static str {
    match format {
        FormatKind::Prose | FormatKind::Adaptive => "",
        FormatKind::FactDsl => FACT_DSL_HEADER,
        FormatKind::Tsv => TSV_HEADER,
    }
}

fn build_base_prompt(req: &RenderRequest) -> String {
    let mut out = String::new();
    if !req.system_prompt.is_empty() {
        out.push_str(&req.system_prompt);
        out.push('\n');
    }
    if !req.user_query.is_empty() {
        out.push_str(&req.user_query);
        out.push('\n');
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn assemble_and_tokenize<T: ExactOrEstimatedTokenizer>(
    tok: &T,
    req: &RenderRequest,
    base_prompt: &str,
    base_prompt_tokens: usize,
    format: FormatKind,
    include_notice: bool,
    admitted_indices: &[usize],
    candidates: &[EvidenceCandidate],
) -> Result<(RenderResult, bool), &'static str> {
    let mut final_prompt = String::from(base_prompt);
    let mut notice_included = false;
    if include_notice && !req.notice.is_empty() {
        final_prompt.push_str(&req.notice);
        final_prompt.push('\n');
        notice_included = true;
    }

    let mut raw_byte_spans: Vec<(usize, usize, usize)> = Vec::with_capacity(admitted_indices.len());
    if !admitted_indices.is_empty() {
        final_prompt.push_str(format_header(format));
        for &idx in admitted_indices {
            let row = format_group_row(format, &candidates[idx].group);
            let byte_start = final_prompt.len();
            final_prompt.push_str(&row);
            let byte_end = final_prompt.len();
            final_prompt.push('\n');
            raw_byte_spans.push((idx, byte_start, byte_end));
        }
    }

    let tokenization = tok.tokenize_full(&final_prompt)?;
    let total_tokens = tokenization.count();
    let added_evidence_tokens = total_tokens.saturating_sub(base_prompt_tokens);

    let ok_added = req.budget.unlimited || added_evidence_tokens <= req.budget.max_added_tokens;
    let ok_total = req.budget.max_total_context == 0 || total_tokens <= req.budget.max_total_context;
    let fits = ok_added && ok_total;

    let admitted_set: BTreeSet<usize> = admitted_indices.iter().copied().collect();
    let mut admitted_groups = Vec::with_capacity(admitted_indices.len());
    let mut dropped_groups = Vec::with_capacity(candidates.len().saturating_sub(admitted_indices.len()));
    let mut group_spans = Vec::with_capacity(admitted_indices.len());

    for (idx, byte_start, byte_end) in raw_byte_spans {
        let g = &candidates[idx].group;
        let (token_start, token_end) = covering_token_interval(&tokenization.byte_spans, byte_start, byte_end);
        admitted_groups.push(g.clone());
        group_spans.push(GroupSpan {
            fact_id: g.fact_id.clone(),
            rev_digest: g.rev_digest.clone(),
            byte_start,
            byte_end,
            token_start,
            token_end,
            complete_atomic_group: true,
        });
    }
    for (i, c) in candidates.iter().enumerate() {
        if !admitted_set.contains(&i) {
            dropped_groups.push(c.group.clone());
        }
    }

    let res = RenderResult {
        chosen_format: format,
        final_prompt,
        base_prompt_tokens,
        total_tokens,
        added_evidence_tokens,
        notice_included,
        tokenization,
        admitted_groups,
        dropped_groups,
        group_spans,
    };
    Ok((res, fits))
}

fn covering_token_interval(spans: &[[usize; 2]], byte_start: usize, byte_end: usize) -> (usize, usize) {
    if spans.is_empty() {
        return (0, 0);
    }
    let mut token_start = spans.len();
    let mut token_end = 0usize;
    for (i, sp) in spans.iter().enumerate() {
        if sp[1] > byte_start && sp[0] < byte_end {
            if i < token_start {
                token_start = i;
            }
            if i + 1 > token_end {
                token_end = i + 1;
            }
        }
    }
    if token_start > token_end {
        // Zero-width or exact gap fallback
        let pos = spans
            .iter()
            .position(|sp| sp[0] >= byte_start)
            .unwrap_or(spans.len());
        (pos, pos)
    } else {
        (token_start, token_end)
    }
}

fn candidate_formats(req_format: FormatKind) -> &'static [FormatKind] {
    match req_format {
        FormatKind::Adaptive => &[FormatKind::Prose, FormatKind::FactDsl, FormatKind::Tsv],
        FormatKind::Prose => &[FormatKind::Prose],
        FormatKind::FactDsl => &[FormatKind::FactDsl],
        FormatKind::Tsv => &[FormatKind::Tsv],
    }
}

fn render_best_format<T: ExactOrEstimatedTokenizer>(
    tok: &T,
    req: &RenderRequest,
    base_prompt: &str,
    base_prompt_tokens: usize,
    admitted_indices: &[usize],
    candidates: &[EvidenceCandidate],
) -> Result<Option<RenderResult>, &'static str> {
    let try_notice_modes: &[bool] = if req.notice.is_empty() {
        &[false]
    } else if req.always_include_notice {
        &[true]
    } else {
        &[true, false]
    };

    for &include_notice in try_notice_modes {
        let mut best: Option<RenderResult> = None;
        for &fmt in candidate_formats(req.format) {
            let (res, fits) = assemble_and_tokenize(
                tok,
                req,
                base_prompt,
                base_prompt_tokens,
                fmt,
                include_notice,
                admitted_indices,
                candidates,
            )?;
            if !fits {
                continue;
            }
            let replace = match &best {
                None => true,
                Some(prev) => {
                    res.total_tokens < prev.total_tokens
                        || (res.total_tokens == prev.total_tokens
                            && res.added_evidence_tokens < prev.added_evidence_tokens)
                }
            };
            if replace {
                best = Some(res);
            }
        }
        if best.is_some() {
            return Ok(best);
        }
    }
    Ok(None)
}

// ============================================================================
// 4. Naive Top-K Baseline (Suite 7 Falsification)
// ============================================================================

/// Dependency-unaware baseline sorting strictly by `utility` descending (tie-break `fact_id`)
/// and packing greedily without redundancy deduplication or exception closure.
pub fn naive_topk_select<T: ExactOrEstimatedTokenizer>(
    tok: &T,
    req: &RenderRequest,
    candidates: &[EvidenceCandidate],
) -> Result<RenderResult, &'static str> {
    if candidates.len() > MAX_CLOSURE_CANDIDATES {
        return Err("candidate count exceeds MAX_CLOSURE_CANDIDATES");
    }
    for c in candidates {
        c.group.validate()?;
    }
    let base_prompt = build_base_prompt(req);
    let base_prompt_tokens = tok.tokenize_full(&base_prompt)?.count();

    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| {
        candidates[b]
            .utility
            .partial_cmp(&candidates[a].utility)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| candidates[a].group.fact_id.cmp(&candidates[b].group.fact_id))
    });

    let mut selected: Vec<usize> = Vec::new();
    let mut best = render_best_format(tok, req, &base_prompt, base_prompt_tokens, &selected, candidates)?
        .ok_or("insufficient token budget for base prompt or mandatory notice")?;

    for idx in order {
        selected.push(idx);
        if let Some(next_res) =
            render_best_format(tok, req, &base_prompt, base_prompt_tokens, &selected, candidates)?
        {
            best = next_res;
        } else {
            selected.pop();
        }
    }

    Ok(best)
}

// ============================================================================
// 5. Closure-Preserving, Redundancy-Aware Selector (`Closure(S) ⊆ S`)
// ============================================================================

fn extract_terms(g: &AtomicFactGroup) -> BTreeSet<String> {
    let mut terms = BTreeSet::new();
    for field in [
        g.entity.as_str(),
        g.attribute.as_str(),
        g.value.as_str(),
        g.unit.as_str(),
        g.polarity.as_str(),
        g.exception.as_str(),
    ] {
        let mut cur = String::new();
        for ch in field.chars() {
            if ch.is_alphanumeric() {
                for lc in ch.to_lowercase() {
                    cur.push(lc);
                }
            } else if !cur.is_empty() {
                terms.insert(std::mem::take(&mut cur));
            }
        }
        if !cur.is_empty() {
            terms.insert(cur);
        }
    }
    terms
}

fn jaccard_similarity(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let inter = a.intersection(b).count();
    let union = a.union(b).count();
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

fn compute_transitive_closure(
    seed: &BTreeSet<usize>,
    candidates: &[EvidenceCandidate],
    by_fact_id: &BTreeMap<String, Vec<usize>>,
    by_rev_digest: &BTreeMap<String, usize>,
) -> BTreeSet<usize> {
    let mut closed = seed.clone();
    loop {
        let mut added = false;
        let current: Vec<usize> = closed.iter().copied().collect();
        for idx in current {
            let g = &candidates[idx].group;
            // Rule 1: if base A is in S, every candidate C with C.mandatory_exception_of_fact == A.fact_id MUST be in S
            for (j, cj) in candidates.iter().enumerate() {
                if !cj.group.mandatory_exception_of_fact.is_empty()
                    && cj.group.mandatory_exception_of_fact == g.fact_id
                    && closed.insert(j)
                {
                    added = true;
                }
            }
            // Rule 2: if C lists D.rev_digest or D.fact_id in C.depends_on_revs, D MUST be in S
            for dep in &g.depends_on_revs {
                if let Some(&j) = by_rev_digest.get(dep) {
                    if closed.insert(j) {
                        added = true;
                    }
                } else if let Some(js) = by_fact_id.get(dep) {
                    for &j in js {
                        if closed.insert(j) {
                            added = true;
                        }
                    }
                }
            }
        }
        if !added {
            break;
        }
    }
    closed
}

fn objective_score(
    indices: &[usize],
    added_evidence_tokens: usize,
    candidates: &[EvidenceCandidate],
    sim_matrix: &[f64],
    n: usize,
    policy: &SelectionPolicy,
) -> f64 {
    let coverage: f64 = indices.iter().map(|&i| candidates[i].utility).sum();
    let mut redundancy = 0.0f64;
    for a in 0..indices.len() {
        for b in (a + 1)..indices.len() {
            let s = sim_matrix[indices[a] * n + indices[b]];
            if s >= policy.jaccard_sim_floor {
                redundancy += s;
            }
        }
    }
    let energy = policy.joules_per_token * (added_evidence_tokens as f64);
    coverage - policy.alpha_redundancy * redundancy - policy.beta_energy * energy
}

fn sorted_vec(set: &BTreeSet<usize>) -> Vec<usize> {
    set.iter().copied().collect()
}

/// Validates all `AtomicFactGroup`s, enforces `Closure(S) ⊆ S` and `Mandatory ⊆ S`,
/// maximizes `Coverage(S) - alpha_redundancy * Redundancy(S) - beta_energy * Energy(S)`,
/// verifies budget via full-string retokenization, and adaptively selects the tightest
/// format across `Prose`, `FactDsl`, and `Tsv`.
struct PreformattedCandidateRows {
    prose: String,
    dsl: String,
    tsv: String,
}

impl PreformattedCandidateRows {
    fn from_group(req_format: FormatKind, g: &AtomicFactGroup) -> Self {
        match req_format {
            FormatKind::Prose => Self {
                prose: format_group_row(FormatKind::Prose, g),
                dsl: String::new(),
                tsv: String::new(),
            },
            FormatKind::FactDsl => Self {
                prose: String::new(),
                dsl: format_group_row(FormatKind::FactDsl, g),
                tsv: String::new(),
            },
            FormatKind::Tsv => Self {
                prose: String::new(),
                dsl: String::new(),
                tsv: format_group_row(FormatKind::Tsv, g),
            },
            FormatKind::Adaptive => Self {
                prose: format_group_row(FormatKind::Prose, g),
                dsl: format_group_row(FormatKind::FactDsl, g),
                tsv: format_group_row(FormatKind::Tsv, g),
            },
        }
    }

    #[inline]
    fn row_for(&self, fmt: FormatKind) -> &str {
        match fmt {
            FormatKind::Prose | FormatKind::Adaptive => &self.prose,
            FormatKind::FactDsl => &self.dsl,
            FormatKind::Tsv => &self.tsv,
        }
    }
}

#[derive(Clone, Copy)]
struct FormatProbe {
    format: FormatKind,
    include_notice: bool,
    total_tokens: usize,
    added_evidence_tokens: usize,
}

#[allow(clippy::too_many_arguments)]
fn probe_best_format<T: ExactOrEstimatedTokenizer>(
    tok: &T,
    req: &RenderRequest,
    base_prompt: &str,
    base_prompt_tokens: usize,
    admitted_indices: &[usize],
    rows: &[PreformattedCandidateRows],
    scratch: &mut String,
) -> Result<Option<FormatProbe>, &'static str> {
    let try_notice_modes: &[bool] = if req.notice.is_empty() {
        &[false]
    } else if req.always_include_notice {
        &[true]
    } else {
        &[true, false]
    };

    for &include_notice in try_notice_modes {
        let mut best: Option<FormatProbe> = None;
        for &fmt in candidate_formats(req.format) {
            scratch.clear();
            scratch.push_str(base_prompt);
            if include_notice && !req.notice.is_empty() {
                scratch.push_str(&req.notice);
                scratch.push('\n');
            }
            if !admitted_indices.is_empty() {
                scratch.push_str(format_header(fmt));
                for &idx in admitted_indices {
                    scratch.push_str(rows[idx].row_for(fmt));
                    scratch.push('\n');
                }
            }
            let total_tokens = tok.count_tokens_full(scratch)?;
            let added_evidence_tokens = total_tokens.saturating_sub(base_prompt_tokens);
            let ok_added = req.budget.unlimited || added_evidence_tokens <= req.budget.max_added_tokens;
            let ok_total = req.budget.max_total_context == 0 || total_tokens <= req.budget.max_total_context;
            if !(ok_added && ok_total) {
                continue;
            }
            let replace = match &best {
                None => true,
                Some(prev) => {
                    total_tokens < prev.total_tokens
                        || (total_tokens == prev.total_tokens
                            && added_evidence_tokens < prev.added_evidence_tokens)
                }
            };
            if replace {
                best = Some(FormatProbe {
                    format: fmt,
                    include_notice,
                    total_tokens,
                    added_evidence_tokens,
                });
            }
        }
        if best.is_some() {
            return Ok(best);
        }
    }
    Ok(None)
}

pub fn select_and_render_closed<T: ExactOrEstimatedTokenizer>(
    tok: &T,
    req: &RenderRequest,
    candidates: &[EvidenceCandidate],
    policy: &SelectionPolicy,
) -> Result<RenderResult, &'static str> {
    if candidates.len() > MAX_CLOSURE_CANDIDATES {
        return Err("candidate count exceeds MAX_CLOSURE_CANDIDATES");
    }
    for c in candidates {
        c.group.validate()?;
    }

    if !req.budget.unlimited && req.budget.max_added_tokens == 0 {
        return Err("insufficient token budget for mandatory atomic closure");
    }

    let base_prompt = build_base_prompt(req);
    let base_prompt_tokens = tok.count_tokens_full(&base_prompt)?;

    let n = candidates.len();
    let rows: Vec<PreformattedCandidateRows> = candidates
        .iter()
        .map(|c| PreformattedCandidateRows::from_group(req.format, &c.group))
        .collect();
    let mut scratch = String::with_capacity(base_prompt.len() + n * 96 + 128);

    let mut by_fact_id: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut by_rev_digest: BTreeMap<String, usize> = BTreeMap::new();
    for (i, c) in candidates.iter().enumerate() {
        by_fact_id
            .entry(c.group.fact_id.clone())
            .or_default()
            .push(i);
        by_rev_digest.insert(c.group.rev_digest.clone(), i);
    }

    let mut mandatory_seed = BTreeSet::new();
    for (i, c) in candidates.iter().enumerate() {
        if c.group.mandatory {
            mandatory_seed.insert(i);
        }
    }
    let mandatory_closed =
        compute_transitive_closure(&mandatory_seed, candidates, &by_fact_id, &by_rev_digest);
    let mandatory_vec = sorted_vec(&mandatory_closed);

    let mandatory_probe = probe_best_format(
        tok,
        req,
        &base_prompt,
        base_prompt_tokens,
        &mandatory_vec,
        &rows,
        &mut scratch,
    )?
    .ok_or("insufficient token budget for mandatory atomic closure")?;

    // Flat pairwise Jaccard similarity matrix (bounded by MAX_CLOSURE_CANDIDATES)
    let term_sets: Vec<BTreeSet<String>> = candidates.iter().map(|c| extract_terms(&c.group)).collect();
    let mut sim_matrix = vec![0.0f64; n * n];
    let mut has_high_sim = false;
    for i in 0..n {
        for j in (i + 1)..n {
            let s = jaccard_similarity(&term_sets[i], &term_sets[j]);
            sim_matrix[i * n + j] = s;
            sim_matrix[j * n + i] = s;
            if s >= policy.jaccard_sim_floor {
                has_high_sim = true;
            }
        }
    }

    let mut best_score = objective_score(
        &mandatory_vec,
        mandatory_probe.added_evidence_tokens,
        candidates,
        &sim_matrix,
        n,
        policy,
    );
    let mut best_vec = mandatory_vec.clone();
    let mut best_probe = mandatory_probe;

    let finalize = |chosen_vec: &[usize], chosen_probe: FormatProbe| -> Result<RenderResult, &'static str> {
        let (res, _) = assemble_and_tokenize(
            tok,
            req,
            &base_prompt,
            base_prompt_tokens,
            chosen_probe.format,
            chosen_probe.include_notice,
            chosen_vec,
            candidates,
        )?;
        Ok(res)
    };

    if n == 0 || mandatory_closed.len() == n {
        return finalize(&best_vec, best_probe);
    }

    // Fast path: if all candidates fit and no redundant pairs exist with positive utilities
    let all_positive = candidates.iter().all(|c| c.utility >= 0.0);
    if !has_high_sim && all_positive && policy.beta_energy >= 0.0 {
        let all_vec: Vec<usize> = (0..n).collect();
        if let Some(all_probe) = probe_best_format(
            tok,
            req,
            &base_prompt,
            base_prompt_tokens,
            &all_vec,
            &rows,
            &mut scratch,
        )? {
            let all_score = objective_score(
                &all_vec,
                all_probe.added_evidence_tokens,
                candidates,
                &sim_matrix,
                n,
                policy,
            );
            if all_score > best_score {
                return finalize(&all_vec, all_probe);
            }
        }
    }

    // Build distinct closed unit additions relative to mandatory_closed
    let mut unique_closures: Vec<BTreeSet<usize>> = Vec::new();
    let mut seen_closures: BTreeSet<Vec<usize>> = BTreeSet::new();
    seen_closures.insert(mandatory_vec.clone());

    for i in 0..n {
        if mandatory_closed.contains(&i) {
            continue;
        }
        let mut seed = mandatory_closed.clone();
        seed.insert(i);
        let closed = compute_transitive_closure(&seed, candidates, &by_fact_id, &by_rev_digest);
        let key = sorted_vec(&closed);
        if seen_closures.insert(key) {
            unique_closures.push(closed);
        }
    }

    // Exact search over all unique closed unions for small instances
    if n <= policy.max_exact_search_size && n <= 10 {
        let mut visited: BTreeSet<Vec<usize>> = BTreeSet::new();
        let mut stack: Vec<BTreeSet<usize>> = vec![mandatory_closed.clone()];
        visited.insert(mandatory_vec);

        while let Some(cur) = stack.pop() {
            for unit in &unique_closures {
                if unit.is_subset(&cur) {
                    continue;
                }
                let next: BTreeSet<usize> = cur.union(unit).copied().collect();
                let next_vec = sorted_vec(&next);
                if !visited.insert(next_vec.clone()) {
                    continue;
                }
                if let Some(probe) = probe_best_format(
                    tok,
                    req,
                    &base_prompt,
                    base_prompt_tokens,
                    &next_vec,
                    &rows,
                    &mut scratch,
                )? {
                    let score = objective_score(
                        &next_vec,
                        probe.added_evidence_tokens,
                        candidates,
                        &sim_matrix,
                        n,
                        policy,
                    );
                    let better = score > best_score + 1e-9
                        || ((score - best_score).abs() <= 1e-9
                            && probe.total_tokens < best_probe.total_tokens);
                    if better {
                        best_score = score;
                        best_vec = next_vec;
                        best_probe = probe;
                    }
                    stack.push(next);
                }
            }
        }
        return finalize(&best_vec, best_probe);
    }

    // Larger instances: greedy closure-unit packing
    let mut current = mandatory_closed;
    let mut current_score = best_score;

    loop {
        let mut best_step: Option<(BTreeSet<usize>, Vec<usize>, f64, FormatProbe)> = None;
        for unit in &unique_closures {
            if unit.is_subset(&current) {
                continue;
            }
            let next: BTreeSet<usize> = current.union(unit).copied().collect();
            let next_vec = sorted_vec(&next);
            if let Some(probe) = probe_best_format(
                tok,
                req,
                &base_prompt,
                base_prompt_tokens,
                &next_vec,
                &rows,
                &mut scratch,
            )? {
                let score = objective_score(
                    &next_vec,
                    probe.added_evidence_tokens,
                    candidates,
                    &sim_matrix,
                    n,
                    policy,
                );
                if score > current_score + 1e-9 {
                    let replace = match &best_step {
                        None => true,
                        Some((_, _, prev_score, prev_probe)) => {
                            score > *prev_score + 1e-9
                                || ((score - *prev_score).abs() <= 1e-9
                                    && probe.total_tokens < prev_probe.total_tokens)
                        }
                    };
                    if replace {
                        best_step = Some((next, next_vec, score, probe));
                    }
                }
            }
        }
        if let Some((next, next_vec, score, probe)) = best_step {
            current = next;
            current_score = score;
            if score > best_score + 1e-9
                || ((score - best_score).abs() <= 1e-9
                    && probe.total_tokens < best_probe.total_tokens)
            {
                best_score = score;
                best_vec = next_vec;
                best_probe = probe;
            }
        } else {
            break;
        }
    }

    finalize(&best_vec, best_probe)
}

// ============================================================================
// 6. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn mk_candidate(
        fact_id: &str,
        entity: &str,
        attribute: &str,
        value: &str,
        unit: &str,
        polarity: Polarity,
        exception: &str,
        utility: f64,
        mandatory_exception_of_fact: &str,
        depends_on_revs: &[&str],
        mandatory: bool,
    ) -> EvidenceCandidate {
        let rev_digest = format!("rev-{fact_id}");
        EvidenceCandidate {
            group: AtomicFactGroup {
                fact_id: fact_id.to_string(),
                rev_digest,
                entity: entity.to_string(),
                attribute: attribute.to_string(),
                value: value.to_string(),
                unit: unit.to_string(),
                polarity,
                exception: exception.to_string(),
                provenance_uri: format!("doc://{fact_id}"),
                provenance_rev: "v1".to_string(),
                byte_span: [0, 10],
                depends_on_revs: depends_on_revs.iter().map(|s| s.to_string()).collect(),
                mandatory_exception_of_fact: mandatory_exception_of_fact.to_string(),
                mandatory,
            },
            utility,
            valid_from: 0,
            critical_edge_anchor: false,
        }
    }

    #[test]
    fn bvocab_v1_round_trip_and_exact_spans() {
        let subwords: &[&[u8]] = &[b"Recorded", b"fact", b"Acme", b"revenue", b"JPY", b" -> "];
        let tok = BvocabExactTokenizer::from_subwords("test-bvocab-v1", subwords);
        assert!(tok.is_exact());
        assert!(!tok.is_strict_upper_bound());
        assert_eq!(tok.vocab_size(), 256 + subwords.len());

        let blob = tok.to_bvocab_v1_bytes();
        assert_eq!(&blob[0..8], b"BVOC\x00\x01\x00\x00");
        assert_eq!(u32::from_le_bytes(blob[8..12].try_into().unwrap()), 1);

        let decoded = BvocabExactTokenizer::from_bvocab_v1_bytes(&blob).expect("round-trip");
        assert_eq!(decoded.tokenizer_id(), "test-bvocab-v1");
        assert_eq!(decoded.vocab_size(), tok.vocab_size());

        let text = "Recorded fact Acme revenue 100 JPY -> ok";
        let t1 = tok.tokenize_full(text).unwrap();
        let t2 = decoded.tokenize_full(text).unwrap();
        assert_eq!(t1, t2);
        assert!(t1.exact_model_tokens);
        assert_eq!(t1.byte_spans.first().unwrap()[0], 0);
        assert_eq!(t1.byte_spans.last().unwrap()[1], text.len());
        // Verify monotonic contiguous coverage
        for w in t1.byte_spans.windows(2) {
            assert_eq!(w[0][1], w[1][0]);
        }
    }

    #[test]
    fn suite7_closure_selects_acd_over_naive_abe() {
        let tok = L0ByteEstimator::new();
        let policy = SelectionPolicy {
            alpha_redundancy: 1.5,
            beta_energy: 0.001,
            joules_per_token: 0.02,
            jaccard_sim_floor: 0.55,
            max_exact_search_size: 16,
        };

        // A: high utility base rule
        // B: near-duplicate synonym of A (high Jaccard) with slightly higher utility than C/D
        // C: mandatory exception of A (depends on D)
        // D: prerequisite definition required by C
        // E: unrelated distractor with higher standalone utility than C/D
        let candidates = vec![
            mk_candidate(
                "A",
                "AcmeCorp",
                "refund_policy",
                "full_refund_30_days",
                "days",
                Polarity::Affirmative,
                "",
                10.0,
                "",
                &[],
                false,
            ),
            mk_candidate(
                "B",
                "AcmeCorp",
                "refund_policy",
                "full_refund_30_days",
                "days",
                Polarity::Affirmative,
                "",
                8.0,
                "",
                &[],
                false,
            ),
            mk_candidate(
                "C",
                "AcmeCorp",
                "refund_exception",
                "no_final_sale_items",
                "",
                Polarity::Negative,
                "clearance",
                4.5,
                "A",
                &["rev-D"],
                false,
            ),
            mk_candidate(
                "D",
                "AcmeCorp",
                "clearance_def",
                "markdown_over_50pct",
                "pct",
                Polarity::Affirmative,
                "",
                3.5,
                "",
                &[],
                false,
            ),
            mk_candidate(
                "E",
                "AcmeCorp",
                "office_coffee",
                "dark_roast_available",
                "",
                Polarity::Affirmative,
                "",
                6.0,
                "",
                &[],
                false,
            ),
        ];

        // Choose a budget that holds 3 facts (A, B, E for naive OR A, C, D for closed)
        let req_probe = RenderRequest {
            system_prompt: "SYS".to_string(),
            user_query: "Q".to_string(),
            format: FormatKind::FactDsl,
            budget: BudgetSpec::full(0),
            notice: String::new(),
            always_include_notice: false,
        };
        let acd_only = vec![candidates[0].clone(), candidates[2].clone(), candidates[3].clone()];
        let acd_tokens = select_and_render_closed(&tok, &req_probe, &acd_only, &policy)
            .unwrap()
            .added_evidence_tokens;

        let req = RenderRequest {
            budget: BudgetSpec::tokens(acd_tokens + 2),
            ..req_probe
        };

        let naive = naive_topk_select(&tok, &req, &candidates).unwrap();
        let naive_ids: BTreeSet<&str> = naive.admitted_groups.iter().map(|g| g.fact_id.as_str()).collect();
        assert_eq!(naive_ids, BTreeSet::from(["A", "B", "E"]));

        let closed = select_and_render_closed(&tok, &req, &candidates, &policy).unwrap();
        let closed_ids: BTreeSet<&str> = closed.admitted_groups.iter().map(|g| g.fact_id.as_str()).collect();
        assert_eq!(closed_ids, BTreeSet::from(["A", "C", "D"]));
        assert!(closed.added_evidence_tokens <= req.budget.max_added_tokens);
        assert!(closed.group_spans.iter().all(|s| s.complete_atomic_group));
    }

    #[test]
    fn suite5_11_budgets_zero_overruns_and_format_crossover() {
        let tok = L0ByteEstimator::new();
        let policy = SelectionPolicy::default();

        let make_n = |n: usize| -> Vec<EvidenceCandidate> {
            (0..n)
                .map(|i| {
                    mk_candidate(
                        &format!("F{i:02}"),
                        &format!("Entity{i:02}"),
                        &format!("metric_{i:02}"),
                        &format!("{}", 100 + i * 7),
                        "ms",
                        Polarity::Affirmative,
                        "",
                        10.0 - (i as f64) * 0.1,
                        "",
                        &[],
                        false,
                    )
                })
                .collect()
        };

        // 11-budget sweep: 0 overruns
        let c15 = make_n(15);
        for budget in standard_11_budgets() {
            let req = RenderRequest {
                system_prompt: "You are a precise assistant.".to_string(),
                user_query: "Summarize metrics.".to_string(),
                format: FormatKind::Adaptive,
                budget,
                notice: String::new(),
                always_include_notice: false,
            };
            let res = select_and_render_closed(&tok, &req, &c15, &policy);
            if !budget.unlimited && budget.max_added_tokens == 0 {
                assert!(res.is_err(), "budget=0 must return Err");
            } else {
                let r = res.expect("positive budget should succeed");
                if !budget.unlimited {
                    assert!(
                        r.added_evidence_tokens <= budget.max_added_tokens,
                        "overrun: {} > {}",
                        r.added_evidence_tokens,
                        budget.max_added_tokens
                    );
                }
            }
        }

        // Adaptive crossover: Prose (n=1) -> FactDsl (n=3) -> Tsv (n=15)
        let req_full = RenderRequest {
            system_prompt: "SYS".to_string(),
            user_query: "Q".to_string(),
            format: FormatKind::Adaptive,
            budget: BudgetSpec::full(0),
            notice: String::new(),
            always_include_notice: false,
        };
        let r1 = select_and_render_closed(&tok, &req_full, &make_n(1), &policy).unwrap();
        assert_eq!(r1.chosen_format, FormatKind::Prose);

        let r3 = select_and_render_closed(&tok, &req_full, &make_n(3), &policy).unwrap();
        assert_eq!(r3.chosen_format, FormatKind::FactDsl);

        let r15 = select_and_render_closed(&tok, &req_full, &make_n(15), &policy).unwrap();
        assert_eq!(r15.chosen_format, FormatKind::Tsv);
    }
}
