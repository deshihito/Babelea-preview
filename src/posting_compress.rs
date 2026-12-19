//! Zero-dependency, deterministic compressed posting lists and front-coded
//! dictionary for `.bpack` / inverted-index storage and WAND/intersection.
//!
//! Components:
//! 1. [`DeltaVarintPostings`] & [`DeltaVarintCursor`]: 128-entry block-max
//!    delta + LEB128 varint postings with bit-packed per-block term frequencies,
//!    per-block skip metadata `(max_doc_id, max_tf, byte_offset)`, and
//!    zero-allocation `next()` / `advance_to(target)` cursors.
//! 2. [`EliasFanoSeq`]: classic Elias-Fano monotone non-decreasing `u32`
//!    sequence with packed `low_bits`, unary `high_bits`, O(1) select-accelerated
//!    `get(index)` and `next_geq(target)`, and strict fail-closed binary
//!    serialization.
//! 3. [`FrontCodedDict`]: prefix-compressed sorted byte-string dictionary with
//!    configurable restart interval, O(log N) binary search `lookup(key)`,
//!    direct `get(id)`, and strict fail-closed binary serialization.

use std::cmp::Ordering;
use std::error::Error;
use std::fmt;

/// Posting block size, matching `crate::bpack::BLOCK_SIZE`.
pub const BLOCK_SIZE: usize = 128;

/// Default restart interval for [`FrontCodedDict`].
pub const DEFAULT_RESTART_INTERVAL: usize = 16;

const MAGIC_DVPL: [u8; 4] = *b"DVPL";
const MAGIC_EFMS: [u8; 4] = *b"EFMS";
const MAGIC_FCDT: [u8; 4] = *b"FCDT";
const FORMAT_VERSION: u8 = 1;

const DVPL_HEADER_BYTES: usize = 16;
const DVPL_SKIP_ENTRY_BYTES: usize = 10; // max_doc_id (u32) + max_tf (u16) + byte_offset (u32)
const EFMS_HEADER_BYTES: usize = 16;
const FCDT_HEADER_BYTES: usize = 16;

/// Sampling stride for Elias-Fano `select1` and `select0` acceleration tables.
const SELECT_SAMPLE_STRIDE: usize = 64;

/// Errors returned by posting compression, Elias-Fano, and front-coded
/// dictionary encoders and decoders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PostingCompressError {
    LengthMismatch {
        doc_ids_len: usize,
        tfs_len: usize,
    },
    NotStrictlyIncreasing {
        index: usize,
        prev: u32,
        curr: u32,
    },
    NotMonotone {
        index: usize,
        prev: u32,
        curr: u32,
    },
    NotStrictlySorted {
        index: usize,
    },
    InvalidMagic,
    UnsupportedVersion(u8),
    TruncatedData,
    TrailingData {
        expected: usize,
        actual: usize,
    },
    CorruptData(&'static str),
    InvalidVarint,
    InvalidRestartInterval,
    Overflow(&'static str),
}

impl fmt::Display for PostingCompressError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                doc_ids_len,
                tfs_len,
            } => write!(
                f,
                "doc_ids length ({doc_ids_len}) does not match tfs length ({tfs_len})"
            ),
            Self::NotStrictlyIncreasing { index, prev, curr } => write!(
                f,
                "doc_ids not strictly increasing at index {index}: {prev} >= {curr}"
            ),
            Self::NotMonotone { index, prev, curr } => write!(
                f,
                "sequence not monotone non-decreasing at index {index}: {prev} > {curr}"
            ),
            Self::NotStrictlySorted { index } => {
                write!(f, "dictionary keys not strictly sorted at index {index}")
            }
            Self::InvalidMagic => write!(f, "invalid binary magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported format version {v}"),
            Self::TruncatedData => write!(f, "unexpected end of compressed buffer"),
            Self::TrailingData { expected, actual } => write!(
                f,
                "unexpected trailing bytes: expected {expected}, got {actual}"
            ),
            Self::CorruptData(msg) => write!(f, "corrupt compressed data: {msg}"),
            Self::InvalidVarint => write!(f, "malformed or overflowing LEB128 varint"),
            Self::InvalidRestartInterval => {
                write!(f, "restart interval must be at least 1")
            }
            Self::Overflow(msg) => write!(f, "numeric overflow: {msg}"),
        }
    }
}

impl Error for PostingCompressError {}

// ---------------------------------------------------------------------------
// LEB128 Varint & Little-Endian Helpers
// ---------------------------------------------------------------------------

#[inline]
fn encode_varint_u32(mut v: u32, out: &mut Vec<u8>) {
    loop {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
            out.push(byte);
        } else {
            out.push(byte);
            break;
        }
    }
}

#[inline]
fn decode_varint_u32(buf: &[u8], pos: &mut usize) -> Result<u32, PostingCompressError> {
    let mut result: u32 = 0;
    let mut shift: u32 = 0;
    for _ in 0..5 {
        let &byte = buf.get(*pos).ok_or(PostingCompressError::TruncatedData)?;
        *pos += 1;
        let payload = (byte & 0x7f) as u32;
        if shift == 28 && payload > 0x0f {
            return Err(PostingCompressError::InvalidVarint);
        }
        result |= payload << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
    Err(PostingCompressError::InvalidVarint)
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, PostingCompressError> {
    let slice = buf
        .get(off..off + 2)
        .ok_or(PostingCompressError::TruncatedData)?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, PostingCompressError> {
    let slice = buf
        .get(off..off + 4)
        .ok_or(PostingCompressError::TruncatedData)?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

// ---------------------------------------------------------------------------
// 1. Delta + LEB128 Varint Block Postings (DeltaVarintPostings)
// ---------------------------------------------------------------------------

/// Per-block skip metadata for Block-Max WAND and fast `advance_to` skipping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockSkipMeta {
    pub max_doc_id: u32,
    pub max_tf: u16,
    pub byte_offset: u32,
}

/// Compressed posting list storing strictly increasing `u32` doc IDs and `u16`
/// term frequencies in 128-entry blocks with per-block skip metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaVarintPostings {
    bytes: Vec<u8>,
    num_entries: u32,
    num_blocks: u32,
}

impl DeltaVarintPostings {
    /// Encodes strictly increasing `doc_ids` and aligned `tfs` into a
    /// deterministic binary posting buffer.
    pub fn encode(doc_ids: &[u32], tfs: &[u16]) -> Result<Vec<u8>, PostingCompressError> {
        if doc_ids.len() != tfs.len() {
            return Err(PostingCompressError::LengthMismatch {
                doc_ids_len: doc_ids.len(),
                tfs_len: tfs.len(),
            });
        }
        let num_entries = u32::try_from(doc_ids.len())
            .map_err(|_| PostingCompressError::Overflow("posting list exceeds u32::MAX"))?;

        for i in 1..doc_ids.len() {
            if doc_ids[i] <= doc_ids[i - 1] {
                return Err(PostingCompressError::NotStrictlyIncreasing {
                    index: i,
                    prev: doc_ids[i - 1],
                    curr: doc_ids[i],
                });
            }
        }

        let num_blocks = doc_ids.len().div_ceil(BLOCK_SIZE);
        let num_blocks_u32 = u32::try_from(num_blocks)
            .map_err(|_| PostingCompressError::Overflow("block count exceeds u32::MAX"))?;

        let mut skip_table = Vec::with_capacity(num_blocks);
        let mut payload = Vec::with_capacity(doc_ids.len().saturating_mul(2));

        let mut prev_block_max: u32 = 0;
        for b in 0..num_blocks {
            let start = b * BLOCK_SIZE;
            let end = (start + BLOCK_SIZE).min(doc_ids.len());
            let block_docs = &doc_ids[start..end];
            let block_tfs = &tfs[start..end];

            let byte_offset = u32::try_from(payload.len())
                .map_err(|_| PostingCompressError::Overflow("payload exceeds u32::MAX bytes"))?;
            let max_doc_id = *block_docs.last().expect("non-empty block");

            let mut max_tf: u16 = 0;
            let mut min_tf: u16 = u16::MAX;
            for &tf in block_tfs {
                if tf > max_tf {
                    max_tf = tf;
                }
                if tf < min_tf {
                    min_tf = tf;
                }
            }

            skip_table.push(BlockSkipMeta {
                max_doc_id,
                max_tf,
                byte_offset,
            });

            // Determine compact TF encoding mode for this block:
            //   0       => all TFs in the block equal `max_tf` (0 bytes stored)
            //   1..=16  => fixed bit-width packed TFs (LSB-first)
            let tf_mode: u8 = if min_tf == max_tf {
                0
            } else {
                (16 - max_tf.leading_zeros()) as u8
            };
            payload.push(tf_mode);

            // Encode doc_ids as Delta + LEB128 varint.
            // Block 0, entry 0 stores doc_ids[0] directly; every subsequent
            // entry (and block b > 0 entry 0 relative to prev_block_max) stores
            // `delta - 1` so unit stride encodes as 0 (1 byte).
            for (k, &doc_id) in block_docs.iter().enumerate() {
                let encoded_delta = if b == 0 && k == 0 {
                    doc_id
                } else {
                    let prev = if k == 0 {
                        prev_block_max
                    } else {
                        block_docs[k - 1]
                    };
                    (doc_id - prev) - 1
                };
                encode_varint_u32(encoded_delta, &mut payload);
            }

            // Encode bit-packed TFs if not constant across the block.
            if tf_mode > 0 {
                pack_tfs(block_tfs, tf_mode, &mut payload);
            }

            prev_block_max = max_doc_id;
        }

        let total_len = DVPL_HEADER_BYTES
            .checked_add(num_blocks.saturating_mul(DVPL_SKIP_ENTRY_BYTES))
            .and_then(|n| n.checked_add(payload.len()))
            .ok_or(PostingCompressError::Overflow("encoded buffer too large"))?;
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&MAGIC_DVPL);
        out.push(FORMAT_VERSION);
        out.push(0); // reserved
        out.extend_from_slice(&(BLOCK_SIZE as u16).to_le_bytes());
        out.extend_from_slice(&num_entries.to_le_bytes());
        out.extend_from_slice(&num_blocks_u32.to_le_bytes());

        for skip in &skip_table {
            out.extend_from_slice(&skip.max_doc_id.to_le_bytes());
            out.extend_from_slice(&skip.max_tf.to_le_bytes());
            out.extend_from_slice(&skip.byte_offset.to_le_bytes());
        }
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Encodes and returns a validated [`DeltaVarintPostings`] instance.
    pub fn build(doc_ids: &[u32], tfs: &[u16]) -> Result<Self, PostingCompressError> {
        let bytes = Self::encode(doc_ids, tfs)?;
        Self::from_bytes(bytes)
    }

    /// Parses and strictly validates a serialized posting buffer (fail-closed
    /// on truncated, corrupted, or non-monotone payloads).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, PostingCompressError> {
        let (num_entries, num_blocks) = validate_dvpl_all(&bytes)?;
        Ok(Self {
            bytes,
            num_entries,
            num_blocks,
        })
    }

    /// Decodes all `(doc_ids, tfs)` from a raw serialized posting buffer.
    pub fn decode_all_bytes(bytes: &[u8]) -> Result<(Vec<u32>, Vec<u16>), PostingCompressError> {
        let (num_entries, num_blocks) = parse_dvpl_header_and_skips(bytes)?;
        let cap = (num_entries as usize).min(65_536);
        let mut doc_ids = Vec::with_capacity(cap);
        let mut tfs = Vec::with_capacity(cap);
        let mut doc_buf = [0u32; BLOCK_SIZE];
        let mut tf_buf = [0u16; BLOCK_SIZE];

        for b in 0..(num_blocks as usize) {
            let block_len = decode_dvpl_block(
                bytes,
                num_entries,
                num_blocks,
                b,
                &mut doc_buf,
                &mut tf_buf,
            )?;
            doc_ids.extend_from_slice(&doc_buf[..block_len]);
            tfs.extend_from_slice(&tf_buf[..block_len]);
        }
        Ok((doc_ids, tfs))
    }

    /// Decodes all `(doc_ids, tfs)` stored in this posting list.
    pub fn decode_all(&self) -> Result<(Vec<u32>, Vec<u16>), PostingCompressError> {
        Self::decode_all_bytes(&self.bytes)
    }

    /// Returns the underlying deterministic byte representation.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Number of postings in this list.
    #[inline]
    pub fn len(&self) -> usize {
        self.num_entries as usize
    }

    /// Returns `true` if the posting list contains zero entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_entries == 0
    }

    /// Number of 128-entry blocks.
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.num_blocks as usize
    }

    /// Returns per-block skip metadata `(max_doc_id, max_tf, byte_offset)` for
    /// `block_idx`.
    pub fn skip_entry(&self, block_idx: usize) -> Option<BlockSkipMeta> {
        if block_idx >= self.num_blocks as usize {
            return None;
        }
        read_dvpl_skip(&self.bytes, block_idx).ok()
    }

    /// Creates a zero-allocation skip cursor positioned before the first entry.
    #[inline]
    pub fn cursor(&self) -> DeltaVarintCursor<'_> {
        DeltaVarintCursor {
            bytes: &self.bytes,
            num_entries: self.num_entries,
            num_blocks: self.num_blocks,
            cur_block: usize::MAX,
            block_len: 0,
            pos_in_block: 0,
            doc_buf: [0u32; BLOCK_SIZE],
            tf_buf: [0u16; BLOCK_SIZE],
            exhausted: self.num_entries == 0,
        }
    }
}

/// Zero-allocation block-skipping cursor over a [`DeltaVarintPostings`] buffer.
///
/// Decodes at most one 128-entry block at a time into fixed-size stack arrays
/// and uses binary search over the per-block skip table during `advance_to`.
pub struct DeltaVarintCursor<'a> {
    bytes: &'a [u8],
    num_entries: u32,
    num_blocks: u32,
    cur_block: usize,
    block_len: usize,
    pos_in_block: usize,
    doc_buf: [u32; BLOCK_SIZE],
    tf_buf: [u16; BLOCK_SIZE],
    exhausted: bool,
}

impl<'a> DeltaVarintCursor<'a> {
    /// Creates a validated zero-allocation cursor directly from a raw posting
    /// byte slice.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, PostingCompressError> {
        let (num_entries, num_blocks) = validate_dvpl_all(bytes)?;
        Ok(Self {
            bytes,
            num_entries,
            num_blocks,
            cur_block: usize::MAX,
            block_len: 0,
            pos_in_block: 0,
            doc_buf: [0u32; BLOCK_SIZE],
            tf_buf: [0u16; BLOCK_SIZE],
            exhausted: num_entries == 0,
        })
    }

    /// Returns the skip metadata of the currently loaded block, if any.
    pub fn current_block_skip(&self) -> Option<BlockSkipMeta> {
        if self.cur_block < self.num_blocks as usize {
            read_dvpl_skip(self.bytes, self.cur_block).ok()
        } else {
            None
        }
    }

    /// Returns the current `(doc_id, tf)` without advancing, if positioned on
    /// an entry (after a call to `next()` or `advance_to()`).
    #[inline]
    pub fn current(&self) -> Option<(u32, u16)> {
        if self.exhausted || self.cur_block == usize::MAX || self.pos_in_block == 0 {
            return None;
        }
        let idx = self.pos_in_block - 1;
        if idx < self.block_len {
            Some((self.doc_buf[idx], self.tf_buf[idx]))
        } else {
            None
        }
    }

    /// Advances to the next `(doc_id, tf)` entry.
    pub fn next_entry(&mut self) -> Option<(u32, u16)> {
        if self.exhausted {
            return None;
        }
        if self.cur_block == usize::MAX {
            if !self.load_block(0) {
                self.exhausted = true;
                return None;
            }
        } else if self.pos_in_block >= self.block_len {
            let next_b = self.cur_block + 1;
            if next_b >= self.num_blocks as usize || !self.load_block(next_b) {
                self.exhausted = true;
                return None;
            }
        }
        let idx = self.pos_in_block;
        self.pos_in_block += 1;
        Some((self.doc_buf[idx], self.tf_buf[idx]))
    }

    /// Advances the cursor to the first entry with `doc_id >= target` using
    /// O(log B) block-skip binary search, returning `Some((doc_id, tf))` or
    /// `None` if no such entry exists.
    pub fn advance_to(&mut self, target: u32) -> Option<(u32, u16)> {
        if self.exhausted {
            return None;
        }
        let num_blocks = self.num_blocks as usize;

        // If a block is already loaded, check if the target can be satisfied
        // within the unread portion of the current block (or the current entry
        // if we haven't stepped past it yet).
        let search_lo = if self.cur_block == usize::MAX {
            0
        } else {
            if let Ok(cur_skip) = read_dvpl_skip(self.bytes, self.cur_block) {
                if target <= cur_skip.max_doc_id {
                    // If the last returned entry already satisfies `>= target`,
                    // return it without moving backwards or skipping it.
                    if self.pos_in_block > 0 && self.doc_buf[self.pos_in_block - 1] >= target {
                        let idx = self.pos_in_block - 1;
                        return Some((self.doc_buf[idx], self.tf_buf[idx]));
                    }
                    let slice = &self.doc_buf[self.pos_in_block..self.block_len];
                    let rel = slice.partition_point(|&d| d < target);
                    let idx = self.pos_in_block + rel;
                    if idx < self.block_len {
                        self.pos_in_block = idx + 1;
                        return Some((self.doc_buf[idx], self.tf_buf[idx]));
                    }
                }
            }
            self.cur_block + 1
        };

        if search_lo >= num_blocks {
            self.exhausted = true;
            return None;
        }

        // Binary search skip table for the first block with max_doc_id >= target.
        let mut lo = search_lo;
        let mut hi = num_blocks;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let mid_max = match read_dvpl_skip(self.bytes, mid) {
                Ok(s) => s.max_doc_id,
                Err(_) => {
                    self.exhausted = true;
                    return None;
                }
            };
            if mid_max < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        if lo >= num_blocks {
            self.exhausted = true;
            return None;
        }

        if !self.load_block(lo) {
            self.exhausted = true;
            return None;
        }
        let idx = self.doc_buf[..self.block_len].partition_point(|&d| d < target);
        if idx < self.block_len {
            self.pos_in_block = idx + 1;
            Some((self.doc_buf[idx], self.tf_buf[idx]))
        } else {
            self.exhausted = true;
            None
        }
    }

    fn load_block(&mut self, block_idx: usize) -> bool {
        match decode_dvpl_block(
            self.bytes,
            self.num_entries,
            self.num_blocks,
            block_idx,
            &mut self.doc_buf,
            &mut self.tf_buf,
        ) {
            Ok(len) => {
                self.cur_block = block_idx;
                self.block_len = len;
                self.pos_in_block = 0;
                true
            }
            Err(_) => false,
        }
    }
}

impl Iterator for DeltaVarintCursor<'_> {
    type Item = (u32, u16);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.next_entry()
    }
}

/// Computes the exact doc-ID intersection of multiple [`DeltaVarintCursor`]s
/// using leapfrog `advance_to` skipping.
pub fn intersect_cursors(cursors: &mut [DeltaVarintCursor<'_>]) -> Vec<u32> {
    if cursors.is_empty() {
        return Vec::new();
    }
    if cursors.len() == 1 {
        return cursors[0].by_ref().map(|(d, _)| d).collect();
    }

    let mut out = Vec::new();
    let Some((mut target, _)) = cursors[0].next_entry() else {
        return out;
    };

    loop {
        let mut all_match = true;
        for cursor in cursors.iter_mut().skip(1) {
            match cursor.advance_to(target) {
                Some((doc_id, _)) => {
                    if doc_id > target {
                        target = doc_id;
                        all_match = false;
                        break;
                    }
                }
                None => return out,
            }
        }
        if all_match {
            out.push(target);
            match cursors[0].next_entry() {
                Some((next_doc, _)) => target = next_doc,
                None => return out,
            }
        } else {
            match cursors[0].advance_to(target) {
                Some((doc_id, _)) => target = doc_id,
                None => return out,
            }
        }
    }
}

fn pack_tfs(tfs: &[u16], bits_per_tf: u8, out: &mut Vec<u8>) {
    let width = bits_per_tf as usize;
    let total_bytes = (tfs.len() * width).div_ceil(8);
    let start = out.len();
    out.resize(start + total_bytes, 0);
    let dst = &mut out[start..];

    let mut bit_pos: usize = 0;
    for &tf in tfs {
        let mut val = tf as u32;
        let mut rem = width;
        while rem > 0 {
            let byte_idx = bit_pos / 8;
            let bit_off = bit_pos % 8;
            let take = rem.min(8 - bit_off);
            let mask = (1u32 << take) - 1;
            dst[byte_idx] |= ((val & mask) as u8) << bit_off;
            val >>= take;
            bit_pos += take;
            rem -= take;
        }
    }
}

fn unpack_tfs(
    src: &[u8],
    count: usize,
    bits_per_tf: u8,
    tf_buf: &mut [u16; BLOCK_SIZE],
) -> Result<usize, PostingCompressError> {
    let width = bits_per_tf as usize;
    let total_bits = count * width;
    let total_bytes = total_bits.div_ceil(8);
    if src.len() < total_bytes {
        return Err(PostingCompressError::TruncatedData);
    }

    let mut bit_pos: usize = 0;
    for slot in tf_buf.iter_mut().take(count) {
        let mut val: u32 = 0;
        let mut filled: usize = 0;
        let mut rem = width;
        while rem > 0 {
            let byte_idx = bit_pos / 8;
            let bit_off = bit_pos % 8;
            let take = rem.min(8 - bit_off);
            let mask = (1u32 << take) - 1;
            let chunk = ((src[byte_idx] >> bit_off) as u32) & mask;
            val |= chunk << filled;
            bit_pos += take;
            filled += take;
            rem -= take;
        }
        *slot = val as u16;
    }

    // Verify unused trailing bits in the final packed byte are zero.
    let trailing_bits = total_bytes * 8 - total_bits;
    if trailing_bits > 0 && total_bytes > 0 {
        let last = src[total_bytes - 1];
        let used = 8 - trailing_bits;
        if (last >> used) != 0 {
            return Err(PostingCompressError::CorruptData(
                "non-zero padding bits in packed TF block",
            ));
        }
    }

    Ok(total_bytes)
}

#[inline]
fn read_dvpl_skip(bytes: &[u8], block_idx: usize) -> Result<BlockSkipMeta, PostingCompressError> {
    let off = DVPL_HEADER_BYTES + block_idx * DVPL_SKIP_ENTRY_BYTES;
    let max_doc_id = read_u32_le(bytes, off)?;
    let max_tf = read_u16_le(bytes, off + 4)?;
    let byte_offset = read_u32_le(bytes, off + 6)?;
    Ok(BlockSkipMeta {
        max_doc_id,
        max_tf,
        byte_offset,
    })
}

fn parse_dvpl_header_and_skips(bytes: &[u8]) -> Result<(u32, u32), PostingCompressError> {
    if bytes.len() < DVPL_HEADER_BYTES {
        return Err(PostingCompressError::TruncatedData);
    }
    if bytes[0..4] != MAGIC_DVPL {
        return Err(PostingCompressError::InvalidMagic);
    }
    if bytes[4] != FORMAT_VERSION {
        return Err(PostingCompressError::UnsupportedVersion(bytes[4]));
    }
    if bytes[5] != 0 {
        return Err(PostingCompressError::CorruptData("non-zero reserved byte"));
    }
    let block_size = read_u16_le(bytes, 6)? as usize;
    if block_size != BLOCK_SIZE {
        return Err(PostingCompressError::CorruptData("unexpected block_size"));
    }
    let num_entries = read_u32_le(bytes, 8)?;
    let num_blocks = read_u32_le(bytes, 12)?;
    let expected_blocks = num_entries.div_ceil(BLOCK_SIZE as u32);
    if num_blocks != expected_blocks {
        return Err(PostingCompressError::CorruptData(
            "num_blocks does not match num_entries",
        ));
    }

    let skip_bytes = (num_blocks as usize)
        .checked_mul(DVPL_SKIP_ENTRY_BYTES)
        .ok_or(PostingCompressError::Overflow("skip table size overflow"))?;
    let payload_start = DVPL_HEADER_BYTES
        .checked_add(skip_bytes)
        .ok_or(PostingCompressError::Overflow("payload_start overflow"))?;
    if bytes.len() < payload_start {
        return Err(PostingCompressError::TruncatedData);
    }
    let payload_len = bytes.len() - payload_start;

    if num_blocks == 0 {
        if payload_len != 0 {
            return Err(PostingCompressError::TrailingData {
                expected: payload_start,
                actual: bytes.len(),
            });
        }
        return Ok((0, 0));
    }

    let mut prev_max_doc = 0u32;
    let mut prev_offset = 0u32;
    for b in 0..(num_blocks as usize) {
        let skip = read_dvpl_skip(bytes, b)?;
        if b == 0 {
            if skip.byte_offset != 0 {
                return Err(PostingCompressError::CorruptData(
                    "first block byte_offset must be 0",
                ));
            }
        } else {
            if skip.max_doc_id <= prev_max_doc {
                return Err(PostingCompressError::NotStrictlyIncreasing {
                    index: b * BLOCK_SIZE,
                    prev: prev_max_doc,
                    curr: skip.max_doc_id,
                });
            }
            if skip.byte_offset <= prev_offset {
                return Err(PostingCompressError::CorruptData(
                    "block byte_offsets must strictly increase",
                ));
            }
        }
        if (skip.byte_offset as usize) >= payload_len {
            return Err(PostingCompressError::TruncatedData);
        }
        prev_max_doc = skip.max_doc_id;
        prev_offset = skip.byte_offset;
    }

    Ok((num_entries, num_blocks))
}

fn decode_dvpl_block(
    bytes: &[u8],
    num_entries: u32,
    num_blocks: u32,
    block_idx: usize,
    doc_buf: &mut [u32; BLOCK_SIZE],
    tf_buf: &mut [u16; BLOCK_SIZE],
) -> Result<usize, PostingCompressError> {
    let payload_start = DVPL_HEADER_BYTES + (num_blocks as usize) * DVPL_SKIP_ENTRY_BYTES;
    let payload = &bytes[payload_start..];
    let skip = read_dvpl_skip(bytes, block_idx)?;
    let start_off = skip.byte_offset as usize;
    let end_off = if block_idx + 1 < num_blocks as usize {
        read_dvpl_skip(bytes, block_idx + 1)?.byte_offset as usize
    } else {
        payload.len()
    };
    if start_off >= end_off || end_off > payload.len() {
        return Err(PostingCompressError::TruncatedData);
    }
    let block_slice = &payload[start_off..end_off];
    let block_len = if block_idx + 1 < num_blocks as usize {
        BLOCK_SIZE
    } else {
        (num_entries as usize) - block_idx * BLOCK_SIZE
    };

    let tf_mode = block_slice[0];
    if tf_mode > 16 {
        return Err(PostingCompressError::CorruptData("invalid tf_mode"));
    }

    let mut pos = 1usize;
    let mut prev_doc = if block_idx == 0 {
        0u32
    } else {
        read_dvpl_skip(bytes, block_idx - 1)?.max_doc_id
    };

    for (k, slot) in doc_buf.iter_mut().take(block_len).enumerate() {
        let delta_raw = decode_varint_u32(block_slice, &mut pos)?;
        let doc_id = if block_idx == 0 && k == 0 {
            delta_raw
        } else {
            let step = delta_raw
                .checked_add(1)
                .ok_or(PostingCompressError::Overflow("doc_id delta overflow"))?;
            prev_doc
                .checked_add(step)
                .ok_or(PostingCompressError::Overflow("doc_id sum overflow"))?
        };
        *slot = doc_id;
        prev_doc = doc_id;
    }

    if prev_doc != skip.max_doc_id {
        return Err(PostingCompressError::CorruptData(
            "decoded block max_doc_id mismatch",
        ));
    }

    if tf_mode == 0 {
        for slot in tf_buf.iter_mut().take(block_len) {
            *slot = skip.max_tf;
        }
    } else {
        let consumed = unpack_tfs(&block_slice[pos..], block_len, tf_mode, tf_buf)?;
        pos += consumed;
        let mut observed_max = 0u16;
        for &tf in tf_buf.iter().take(block_len) {
            if tf > observed_max {
                observed_max = tf;
            }
        }
        if observed_max != skip.max_tf {
            return Err(PostingCompressError::CorruptData(
                "decoded block max_tf mismatch",
            ));
        }
    }

    if pos != block_slice.len() {
        return Err(PostingCompressError::TrailingData {
            expected: pos,
            actual: block_slice.len(),
        });
    }

    Ok(block_len)
}

fn validate_dvpl_all(bytes: &[u8]) -> Result<(u32, u32), PostingCompressError> {
    let (num_entries, num_blocks) = parse_dvpl_header_and_skips(bytes)?;
    let mut doc_buf = [0u32; BLOCK_SIZE];
    let mut tf_buf = [0u16; BLOCK_SIZE];
    for b in 0..(num_blocks as usize) {
        decode_dvpl_block(
            bytes,
            num_entries,
            num_blocks,
            b,
            &mut doc_buf,
            &mut tf_buf,
        )?;
    }
    Ok((num_entries, num_blocks))
}

// ---------------------------------------------------------------------------
// 2. Elias-Fano Monotone Sequence (EliasFanoSeq)
// ---------------------------------------------------------------------------

/// Classic Elias-Fano representation of a monotone non-decreasing sequence of
/// `u32` integers with O(1) random access (`get`) and fast `next_geq`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EliasFanoSeq {
    len: usize,
    universe: u32,
    low_bits_width: u8,
    low_bits: Vec<u64>,
    high_bit_len: usize,
    high_bits: Vec<u64>,
    select1_samples: Vec<u32>,
    select0_samples: Vec<u32>,
}

impl EliasFanoSeq {
    /// Builds an [`EliasFanoSeq`] from a monotone non-decreasing `values` slice.
    pub fn build(values: &[u32]) -> Result<Self, PostingCompressError> {
        let len = values.len();
        let _ = u32::try_from(len)
            .map_err(|_| PostingCompressError::Overflow("sequence length exceeds u32::MAX"))?;

        for i in 1..len {
            if values[i] < values[i - 1] {
                return Err(PostingCompressError::NotMonotone {
                    index: i,
                    prev: values[i - 1],
                    curr: values[i],
                });
            }
        }

        if len == 0 {
            return Ok(Self {
                len: 0,
                universe: 0,
                low_bits_width: 0,
                low_bits: Vec::new(),
                high_bit_len: 0,
                high_bits: Vec::new(),
                select1_samples: Vec::new(),
                select0_samples: Vec::new(),
            });
        }

        let universe = values[len - 1];
        let low_bits_width = compute_low_bits_width(universe, len);
        let low_mask: u64 = if low_bits_width == 0 {
            0
        } else {
            (1u64 << low_bits_width) - 1
        };

        let low_total_bits = len
            .checked_mul(low_bits_width as usize)
            .ok_or(PostingCompressError::Overflow("low_bits length overflow"))?;
        let mut low_bits = vec![0u64; low_total_bits.div_ceil(64)];

        let high_max = (universe >> low_bits_width) as usize;
        let high_bit_len = high_max
            .checked_add(len)
            .ok_or(PostingCompressError::Overflow("high_bits length overflow"))?;
        let mut high_bits = vec![0u64; high_bit_len.div_ceil(64)];

        for (i, &val) in values.iter().enumerate() {
            if low_bits_width > 0 {
                let low = (val as u64) & low_mask;
                let bit_pos = i * (low_bits_width as usize);
                let word_idx = bit_pos / 64;
                let bit_off = bit_pos % 64;
                low_bits[word_idx] |= low << bit_off;
                if bit_off + (low_bits_width as usize) > 64 {
                    low_bits[word_idx + 1] |= low >> (64 - bit_off);
                }
            }
            let high = (val >> low_bits_width) as usize;
            let unary_pos = high + i;
            high_bits[unary_pos / 64] |= 1u64 << (unary_pos % 64);
        }

        let (select1_samples, select0_samples) =
            build_select_tables(&high_bits, high_bit_len, len)?;

        Ok(Self {
            len,
            universe,
            low_bits_width,
            low_bits,
            high_bit_len,
            high_bits,
            select1_samples,
            select0_samples,
        })
    }

    /// Number of elements in the sequence.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the sequence is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the maximum element (universe), or `0` if empty.
    #[inline]
    pub fn universe(&self) -> u32 {
        self.universe
    }

    /// Returns the number of low bits per element (`l`).
    #[inline]
    pub fn low_bits_width(&self) -> u8 {
        self.low_bits_width
    }

    /// O(1) random access to the `index`-th element.
    pub fn get(&self, index: usize) -> Option<u32> {
        if index >= self.len {
            return None;
        }
        let pos = self.select1(index)?;
        let high = (pos - index) as u32;
        let low = self.get_low(index);
        Some((high << self.low_bits_width) | low)
    }

    /// Returns `Some((index, value))` for the first element `>= target`, or
    /// `None` if `target > universe` or the sequence is empty.
    pub fn next_geq(&self, target: u32) -> Option<(usize, u32)> {
        if self.len == 0 || target > self.universe {
            return None;
        }
        let target_high = (target >> self.low_bits_width) as usize;
        let low_mask = if self.low_bits_width == 0 {
            0u32
        } else {
            (1u32 << self.low_bits_width) - 1
        };
        let target_low = target & low_mask;

        let (mut idx, mut scan_pos) = if target_high == 0 {
            (0usize, 0usize)
        } else {
            let zero_pos = self.select0(target_high - 1)?;
            let idx = (zero_pos + 1).saturating_sub(target_high);
            (idx, zero_pos + 1)
        };

        while idx < self.len {
            let bit_pos = self.next_one_at_or_after(scan_pos)?;
            let h = bit_pos - idx;
            let low = self.get_low(idx);
            if h > target_high || low >= target_low {
                let val = ((h as u32) << self.low_bits_width) | low;
                return Some((idx, val));
            }
            idx += 1;
            scan_pos = bit_pos + 1;
        }
        None
    }

    /// Decodes the entire sequence into a `Vec<u32>`.
    pub fn to_vec(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.len);
        let mut scan_pos = 0usize;
        for i in 0..self.len {
            if let Some(bit_pos) = self.next_one_at_or_after(scan_pos) {
                let high = (bit_pos - i) as u32;
                let low = self.get_low(i);
                out.push((high << self.low_bits_width) | low);
                scan_pos = bit_pos + 1;
            }
        }
        out
    }

    /// Serializes the Elias-Fano sequence to a deterministic byte vector.
    ///
    /// Acceleration tables (`select1_samples`, `select0_samples`) are omitted
    /// on disk and rebuilt deterministically in [`Self::from_bytes`].
    pub fn to_bytes(&self) -> Vec<u8> {
        let low_bytes_len = (self.len * (self.low_bits_width as usize)).div_ceil(8);
        let high_bytes_len = self.high_bit_len.div_ceil(8);
        let mut out = Vec::with_capacity(EFMS_HEADER_BYTES + low_bytes_len + high_bytes_len);

        out.extend_from_slice(&MAGIC_EFMS);
        out.push(FORMAT_VERSION);
        out.push(self.low_bits_width);
        out.extend_from_slice(&0u16.to_le_bytes()); // reserved
        out.extend_from_slice(&(self.len as u32).to_le_bytes());
        out.extend_from_slice(&self.universe.to_le_bytes());

        write_words_as_le_bytes(&self.low_bits, low_bytes_len, &mut out);
        write_words_as_le_bytes(&self.high_bits, high_bytes_len, &mut out);
        out
    }

    /// Deserializes and strictly validates an [`EliasFanoSeq`] from bytes.
    ///
    /// Fails closed on invalid magic/version, truncated or trailing bytes,
    /// non-zero padding bits, mismatched 1-bit population count, mismatched
    /// universe, or non-monotone decoded values.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PostingCompressError> {
        if bytes.len() < EFMS_HEADER_BYTES {
            return Err(PostingCompressError::TruncatedData);
        }
        if bytes[0..4] != MAGIC_EFMS {
            return Err(PostingCompressError::InvalidMagic);
        }
        if bytes[4] != FORMAT_VERSION {
            return Err(PostingCompressError::UnsupportedVersion(bytes[4]));
        }
        let low_bits_width = bytes[5];
        if low_bits_width > 31 {
            return Err(PostingCompressError::CorruptData("low_bits_width > 31"));
        }
        let reserved = read_u16_le(bytes, 6)?;
        if reserved != 0 {
            return Err(PostingCompressError::CorruptData("non-zero reserved field"));
        }
        let len = read_u32_le(bytes, 8)? as usize;
        let universe = read_u32_le(bytes, 12)?;

        if len == 0 {
            if universe != 0 || low_bits_width != 0 {
                return Err(PostingCompressError::CorruptData(
                    "empty sequence must have universe=0 and low_bits_width=0",
                ));
            }
            if bytes.len() != EFMS_HEADER_BYTES {
                return Err(PostingCompressError::TrailingData {
                    expected: EFMS_HEADER_BYTES,
                    actual: bytes.len(),
                });
            }
            return Ok(Self {
                len: 0,
                universe: 0,
                low_bits_width: 0,
                low_bits: Vec::new(),
                high_bit_len: 0,
                high_bits: Vec::new(),
                select1_samples: Vec::new(),
                select0_samples: Vec::new(),
            });
        }

        let low_total_bits = len
            .checked_mul(low_bits_width as usize)
            .ok_or(PostingCompressError::Overflow("low_bits length overflow"))?;
        let low_bytes_len = low_total_bits.div_ceil(8);
        let high_max = (universe >> low_bits_width) as usize;
        let high_bit_len = high_max
            .checked_add(len)
            .ok_or(PostingCompressError::Overflow("high_bits length overflow"))?;
        let high_bytes_len = high_bit_len.div_ceil(8);

        let expected_len = EFMS_HEADER_BYTES
            .checked_add(low_bytes_len)
            .and_then(|n| n.checked_add(high_bytes_len))
            .ok_or(PostingCompressError::Overflow("serialized size overflow"))?;
        if bytes.len() < expected_len {
            return Err(PostingCompressError::TruncatedData);
        }
        if bytes.len() > expected_len {
            return Err(PostingCompressError::TrailingData {
                expected: expected_len,
                actual: bytes.len(),
            });
        }

        let low_slice = &bytes[EFMS_HEADER_BYTES..EFMS_HEADER_BYTES + low_bytes_len];
        let high_slice = &bytes[EFMS_HEADER_BYTES + low_bytes_len..expected_len];

        verify_trailing_zero_bits(low_slice, low_total_bits)?;
        verify_trailing_zero_bits(high_slice, high_bit_len)?;

        let low_bits = read_le_bytes_as_words(low_slice);
        let high_bits = read_le_bytes_as_words(high_slice);

        // Build select tables and verify exact popcount == len.
        let (select1_samples, select0_samples) =
            build_select_tables(&high_bits, high_bit_len, len)?;

        // Verify the final bit of high_bits is 1 (since x_{n-1} == universe).
        let last_pos = high_bit_len - 1;
        if ((high_bits[last_pos / 64] >> (last_pos % 64)) & 1) == 0 {
            return Err(PostingCompressError::CorruptData(
                "high_bits final bit must be 1",
            ));
        }

        let seq = Self {
            len,
            universe,
            low_bits_width,
            low_bits,
            high_bit_len,
            high_bits,
            select1_samples,
            select0_samples,
        };

        // Strict fail-closed monotonicity & universe check across all elements.
        let mut prev = 0u32;
        let mut scan_pos = 0usize;
        for i in 0..len {
            let bit_pos = seq
                .next_one_at_or_after(scan_pos)
                .ok_or(PostingCompressError::CorruptData("missing 1-bit"))?;
            let high = u32::try_from(bit_pos - i)
                .map_err(|_| PostingCompressError::Overflow("high part overflow"))?;
            let high_shifted = high
                .checked_shl(low_bits_width as u32)
                .ok_or(PostingCompressError::Overflow("high shift overflow"))?;
            let val = high_shifted | seq.get_low(i);
            if i > 0 && val < prev {
                return Err(PostingCompressError::NotMonotone {
                    index: i,
                    prev,
                    curr: val,
                });
            }
            prev = val;
            scan_pos = bit_pos + 1;
        }
        if prev != universe {
            return Err(PostingCompressError::CorruptData(
                "final decoded element does not match universe",
            ));
        }

        Ok(seq)
    }

    #[inline]
    fn get_low(&self, index: usize) -> u32 {
        let w = self.low_bits_width as usize;
        if w == 0 {
            return 0;
        }
        let bit_pos = index * w;
        let word_idx = bit_pos / 64;
        let bit_off = bit_pos % 64;
        let mask = (1u64 << w) - 1;
        let mut val = self.low_bits[word_idx] >> bit_off;
        if bit_off + w > 64 {
            val |= self.low_bits[word_idx + 1] << (64 - bit_off);
        }
        (val & mask) as u32
    }

    /// Returns the bit position of the `rank`-th 1-bit (0-indexed).
    fn select1(&self, rank: usize) -> Option<usize> {
        if rank >= self.len {
            return None;
        }
        let sample_idx = rank / SELECT_SAMPLE_STRIDE;
        let mut rem = rank % SELECT_SAMPLE_STRIDE;
        let start_pos = *self.select1_samples.get(sample_idx)? as usize;
        if rem == 0 {
            return Some(start_pos);
        }

        let mut word_idx = start_pos / 64;
        let bit_off = start_pos % 64;
        // Mask out bits up to and including `start_pos`.
        let mut word = if bit_off == 63 {
            0u64
        } else {
            self.high_bits[word_idx] & (!0u64 << (bit_off + 1))
        };

        loop {
            let ones = word.count_ones() as usize;
            if rem <= ones {
                let bit_in_word = select_nth_one_in_word(word, rem - 1);
                let pos = word_idx * 64 + bit_in_word;
                return (pos < self.high_bit_len).then_some(pos);
            }
            rem -= ones;
            word_idx += 1;
            word = *self.high_bits.get(word_idx)?;
        }
    }

    /// Returns the bit position of the `rank`-th 0-bit (0-indexed).
    fn select0(&self, rank: usize) -> Option<usize> {
        let total_zeros = self.high_bit_len.saturating_sub(self.len);
        if rank >= total_zeros {
            return None;
        }
        let sample_idx = rank / SELECT_SAMPLE_STRIDE;
        let mut rem = rank % SELECT_SAMPLE_STRIDE;
        let start_pos = *self.select0_samples.get(sample_idx)? as usize;
        if rem == 0 {
            return Some(start_pos);
        }

        let mut word_idx = start_pos / 64;
        let bit_off = start_pos % 64;
        let mut inv = !self.high_bits[word_idx];
        inv = if bit_off == 63 {
            0u64
        } else {
            inv & (!0u64 << (bit_off + 1))
        };

        loop {
            let valid_bits = (self.high_bit_len - word_idx * 64).min(64);
            if valid_bits < 64 {
                inv &= (1u64 << valid_bits) - 1;
            }
            let zeros = inv.count_ones() as usize;
            if rem <= zeros {
                let bit_in_word = select_nth_one_in_word(inv, rem - 1);
                let pos = word_idx * 64 + bit_in_word;
                return (pos < self.high_bit_len).then_some(pos);
            }
            rem -= zeros;
            word_idx += 1;
            inv = !(*self.high_bits.get(word_idx)?);
        }
    }

    /// Returns the position of the first 1-bit at or after `from_pos`.
    #[inline]
    fn next_one_at_or_after(&self, from_pos: usize) -> Option<usize> {
        if from_pos >= self.high_bit_len {
            return None;
        }
        let mut word_idx = from_pos / 64;
        let bit_off = from_pos % 64;
        let mut word = self.high_bits[word_idx] & (!0u64 << bit_off);
        loop {
            if word != 0 {
                let pos = word_idx * 64 + (word.trailing_zeros() as usize);
                return (pos < self.high_bit_len).then_some(pos);
            }
            word_idx += 1;
            word = *self.high_bits.get(word_idx)?;
        }
    }
}

#[inline]
fn compute_low_bits_width(universe: u32, len: usize) -> u8 {
    if len == 0 || universe == 0 {
        return 0;
    }
    let ratio = (universe as u64) / (len as u64);
    if ratio <= 1 {
        0
    } else {
        (63 - ratio.leading_zeros()) as u8
    }
}

#[inline]
fn select_nth_one_in_word(mut word: u64, mut n: usize) -> usize {
    while n > 0 {
        word &= word - 1;
        n -= 1;
    }
    word.trailing_zeros() as usize
}

fn build_select_tables(
    high_bits: &[u64],
    high_bit_len: usize,
    expected_ones: usize,
) -> Result<(Vec<u32>, Vec<u32>), PostingCompressError> {
    let expected_zeros = high_bit_len.saturating_sub(expected_ones);
    let mut select1 = Vec::with_capacity(expected_ones.div_ceil(SELECT_SAMPLE_STRIDE));
    let mut select0 = Vec::with_capacity(expected_zeros.div_ceil(SELECT_SAMPLE_STRIDE));

    let mut ones_seen = 0usize;
    let mut zeros_seen = 0usize;

    for (word_idx, &word) in high_bits.iter().enumerate() {
        let valid_bits = (high_bit_len.saturating_sub(word_idx * 64)).min(64);
        if valid_bits == 0 {
            break;
        }
        let valid_mask = if valid_bits == 64 {
            !0u64
        } else {
            (1u64 << valid_bits) - 1
        };

        let w1 = word & valid_mask;
        let c1 = w1.count_ones() as usize;
        if c1 > 0 {
            let mut next_sample = select1.len() * SELECT_SAMPLE_STRIDE;
            while next_sample < ones_seen + c1 {
                let offset_in_word = select_nth_one_in_word(w1, next_sample - ones_seen);
                select1.push((word_idx * 64 + offset_in_word) as u32);
                next_sample += SELECT_SAMPLE_STRIDE;
            }
            ones_seen += c1;
        }

        let w0 = (!word) & valid_mask;
        let c0 = w0.count_ones() as usize;
        if c0 > 0 {
            let mut next_sample = select0.len() * SELECT_SAMPLE_STRIDE;
            while next_sample < zeros_seen + c0 {
                let offset_in_word = select_nth_one_in_word(w0, next_sample - zeros_seen);
                select0.push((word_idx * 64 + offset_in_word) as u32);
                next_sample += SELECT_SAMPLE_STRIDE;
            }
            zeros_seen += c0;
        }
    }

    if ones_seen != expected_ones {
        return Err(PostingCompressError::CorruptData(
            "high_bits 1-bit count does not match sequence length",
        ));
    }

    Ok((select1, select0))
}

fn write_words_as_le_bytes(words: &[u64], byte_len: usize, out: &mut Vec<u8>) {
    let mut remaining = byte_len;
    for &w in words {
        if remaining == 0 {
            break;
        }
        let le = w.to_le_bytes();
        let take = remaining.min(8);
        out.extend_from_slice(&le[..take]);
        remaining -= take;
    }
}

fn read_le_bytes_as_words(slice: &[u8]) -> Vec<u64> {
    let mut words = Vec::with_capacity(slice.len().div_ceil(8));
    for chunk in slice.chunks(8) {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        words.push(u64::from_le_bytes(buf));
    }
    words
}

fn verify_trailing_zero_bits(slice: &[u8], total_bits: usize) -> Result<(), PostingCompressError> {
    let used_in_last = total_bits % 8;
    if used_in_last > 0 {
        if let Some(&last) = slice.last() {
            if (last >> used_in_last) != 0 {
                return Err(PostingCompressError::CorruptData(
                    "non-zero trailing padding bits",
                ));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 3. Front-Coded Sorted Dictionary (FrontCodedDict)
// ---------------------------------------------------------------------------

/// Prefix-compressed sorted byte-string dictionary with configurable restart
/// interval, supporting O(log N) binary search `lookup` and direct `get(id)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrontCodedDict {
    num_keys: u32,
    restart_interval: u32,
    block_offsets: Vec<u32>,
    data: Vec<u8>,
}

impl FrontCodedDict {
    /// Builds a [`FrontCodedDict`] from strictly lexicographically sorted keys.
    pub fn build<T: AsRef<[u8]>>(
        keys: &[T],
        restart_interval: usize,
    ) -> Result<Self, PostingCompressError> {
        if restart_interval == 0 {
            return Err(PostingCompressError::InvalidRestartInterval);
        }
        let restart_interval_u32 = u32::try_from(restart_interval)
            .map_err(|_| PostingCompressError::Overflow("restart_interval exceeds u32::MAX"))?;
        let num_keys = u32::try_from(keys.len())
            .map_err(|_| PostingCompressError::Overflow("dictionary exceeds u32::MAX keys"))?;

        for i in 1..keys.len() {
            if keys[i].as_ref() <= keys[i - 1].as_ref() {
                return Err(PostingCompressError::NotStrictlySorted { index: i });
            }
        }

        let num_blocks = keys.len().div_ceil(restart_interval);
        let mut block_offsets = Vec::with_capacity(num_blocks);
        let mut data = Vec::new();

        for (i, item) in keys.iter().enumerate() {
            let key = item.as_ref();
            let key_len_u32 = u32::try_from(key.len())
                .map_err(|_| PostingCompressError::Overflow("key length exceeds u32::MAX"))?;

            if i % restart_interval == 0 {
                let off = u32::try_from(data.len()).map_err(|_| {
                    PostingCompressError::Overflow("dictionary data exceeds u32::MAX bytes")
                })?;
                block_offsets.push(off);
                encode_varint_u32(key_len_u32, &mut data);
                data.extend_from_slice(key);
            } else {
                let prev = keys[i - 1].as_ref();
                let lcp = longest_common_prefix(prev, key);
                let suffix = &key[lcp..];
                encode_varint_u32(lcp as u32, &mut data);
                encode_varint_u32(suffix.len() as u32, &mut data);
                data.extend_from_slice(suffix);
            }
        }

        Ok(Self {
            num_keys,
            restart_interval: restart_interval_u32,
            block_offsets,
            data,
        })
    }

    /// Number of keys in the dictionary.
    #[inline]
    pub fn len(&self) -> usize {
        self.num_keys as usize
    }

    /// Returns `true` if the dictionary is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_keys == 0
    }

    /// Configured restart interval.
    #[inline]
    pub fn restart_interval(&self) -> usize {
        self.restart_interval as usize
    }

    /// Looks up `key` in O(log(N / R) + R) time, returning its dense `u32` ID.
    pub fn lookup(&self, key: &[u8]) -> Option<u32> {
        if self.num_keys == 0 {
            return None;
        }
        let num_blocks = self.block_offsets.len();
        let mut lo = 0usize;
        let mut hi = num_blocks;

        // Binary search restart keys (zero-copy slice comparison).
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (restart_key, _) = self.read_restart_key(mid)?;
            match restart_key.cmp(key) {
                Ordering::Equal => return Some((mid as u32) * self.restart_interval),
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
            }
        }

        if lo == 0 {
            return None;
        }
        let block_idx = lo - 1;
        let (restart_key, mut pos) = self.read_restart_key(block_idx)?;
        let base_id = (block_idx as u32) * self.restart_interval;
        let block_len = self.block_len(block_idx);

        let mut buf = restart_key.to_vec();
        for offset in 1..block_len {
            let lcp = decode_varint_u32(&self.data, &mut pos).ok()? as usize;
            let suffix_len = decode_varint_u32(&self.data, &mut pos).ok()? as usize;
            if lcp > buf.len() || pos + suffix_len > self.data.len() {
                return None;
            }
            buf.truncate(lcp);
            buf.extend_from_slice(&self.data[pos..pos + suffix_len]);
            pos += suffix_len;

            match buf.as_slice().cmp(key) {
                Ordering::Equal => return Some(base_id + (offset as u32)),
                Ordering::Greater => return None,
                Ordering::Less => {}
            }
        }
        None
    }

    /// Retrieves the key at dense `id`, or `None` if `id >= len()`.
    pub fn get(&self, id: u32) -> Option<Vec<u8>> {
        if id >= self.num_keys {
            return None;
        }
        let block_idx = (id / self.restart_interval) as usize;
        let offset_in_block = (id % self.restart_interval) as usize;
        let (restart_key, mut pos) = self.read_restart_key(block_idx)?;
        let mut buf = restart_key.to_vec();

        for _ in 0..offset_in_block {
            let lcp = decode_varint_u32(&self.data, &mut pos).ok()? as usize;
            let suffix_len = decode_varint_u32(&self.data, &mut pos).ok()? as usize;
            let end = pos.checked_add(suffix_len)?;
            if lcp > buf.len() || end > self.data.len() {
                return None;
            }
            buf.truncate(lcp);
            buf.extend_from_slice(&self.data[pos..end]);
            pos = end;
        }
        Some(buf)
    }

    /// Serializes the dictionary to a deterministic byte vector.
    pub fn to_bytes(&self) -> Vec<u8> {
        let total_len = FCDT_HEADER_BYTES + self.block_offsets.len() * 4 + self.data.len();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&MAGIC_FCDT);
        out.push(FORMAT_VERSION);
        out.extend_from_slice(&[0u8; 3]); // reserved
        out.extend_from_slice(&self.num_keys.to_le_bytes());
        out.extend_from_slice(&self.restart_interval.to_le_bytes());
        for &off in &self.block_offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        out.extend_from_slice(&self.data);
        out
    }

    /// Deserializes and strictly validates a [`FrontCodedDict`] from bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PostingCompressError> {
        if bytes.len() < FCDT_HEADER_BYTES {
            return Err(PostingCompressError::TruncatedData);
        }
        if bytes[0..4] != MAGIC_FCDT {
            return Err(PostingCompressError::InvalidMagic);
        }
        if bytes[4] != FORMAT_VERSION {
            return Err(PostingCompressError::UnsupportedVersion(bytes[4]));
        }
        if bytes[5..8] != [0, 0, 0] {
            return Err(PostingCompressError::CorruptData("non-zero reserved bytes"));
        }
        let num_keys = read_u32_le(bytes, 8)?;
        let restart_interval = read_u32_le(bytes, 12)?;
        if restart_interval == 0 {
            return Err(PostingCompressError::InvalidRestartInterval);
        }

        let num_blocks = (num_keys as usize).div_ceil(restart_interval as usize);
        let offsets_bytes = num_blocks
            .checked_mul(4)
            .ok_or(PostingCompressError::Overflow("block_offsets size overflow"))?;
        let data_start = FCDT_HEADER_BYTES
            .checked_add(offsets_bytes)
            .ok_or(PostingCompressError::Overflow("data_start overflow"))?;
        if bytes.len() < data_start {
            return Err(PostingCompressError::TruncatedData);
        }

        let mut block_offsets = Vec::with_capacity(num_blocks);
        for b in 0..num_blocks {
            block_offsets.push(read_u32_le(bytes, FCDT_HEADER_BYTES + b * 4)?);
        }
        let data = bytes[data_start..].to_vec();

        if num_keys == 0 {
            if !data.is_empty() {
                return Err(PostingCompressError::TrailingData {
                    expected: data_start,
                    actual: bytes.len(),
                });
            }
            return Ok(Self {
                num_keys: 0,
                restart_interval,
                block_offsets,
                data,
            });
        }

        // Validate every block offset, prefix length, exact byte consumption,
        // and strict global lexicographic ordering.
        let mut prev_global: Option<Vec<u8>> = None;
        let mut buf = Vec::new();
        for b in 0..num_blocks {
            let start = block_offsets[b] as usize;
            let end = if b + 1 < num_blocks {
                block_offsets[b + 1] as usize
            } else {
                data.len()
            };
            if b == 0 && start != 0 {
                return Err(PostingCompressError::CorruptData(
                    "first dictionary block offset must be 0",
                ));
            }
            if start >= end || end > data.len() {
                return Err(PostingCompressError::CorruptData(
                    "invalid dictionary block offset bounds",
                ));
            }

            let block_len = if b + 1 < num_blocks {
                restart_interval as usize
            } else {
                (num_keys as usize) - b * (restart_interval as usize)
            };

            let mut pos = start;
            let restart_len = decode_varint_u32(&data, &mut pos)? as usize;
            let key_end = pos
                .checked_add(restart_len)
                .ok_or(PostingCompressError::Overflow("key_end overflow"))?;
            if key_end > end {
                return Err(PostingCompressError::TruncatedData);
            }
            buf.clear();
            buf.extend_from_slice(&data[pos..key_end]);
            pos = key_end;

            let global_base = b * (restart_interval as usize);
            if let Some(prev) = &prev_global {
                if buf.as_slice() <= prev.as_slice() {
                    return Err(PostingCompressError::NotStrictlySorted { index: global_base });
                }
            }

            for k in 1..block_len {
                let lcp = decode_varint_u32(&data, &mut pos)? as usize;
                let suffix_len = decode_varint_u32(&data, &mut pos)? as usize;
                if lcp > buf.len() {
                    return Err(PostingCompressError::CorruptData(
                        "shared prefix length exceeds previous key",
                    ));
                }
                let s_end = pos
                    .checked_add(suffix_len)
                    .ok_or(PostingCompressError::Overflow("suffix_end overflow"))?;
                if s_end > end {
                    return Err(PostingCompressError::TruncatedData);
                }
                let prev_copy = buf.clone();
                buf.truncate(lcp);
                buf.extend_from_slice(&data[pos..s_end]);
                pos = s_end;

                if buf.as_slice() <= prev_copy.as_slice() {
                    return Err(PostingCompressError::NotStrictlySorted {
                        index: global_base + k,
                    });
                }
            }

            if pos != end {
                return Err(PostingCompressError::TrailingData {
                    expected: pos,
                    actual: end,
                });
            }
            prev_global = Some(buf.clone());
        }

        Ok(Self {
            num_keys,
            restart_interval,
            block_offsets,
            data,
        })
    }

    #[inline]
    fn block_len(&self, block_idx: usize) -> usize {
        let num_blocks = self.block_offsets.len();
        if block_idx + 1 < num_blocks {
            self.restart_interval as usize
        } else {
            (self.num_keys as usize) - block_idx * (self.restart_interval as usize)
        }
    }

    #[inline]
    fn read_restart_key(&self, block_idx: usize) -> Option<(&[u8], usize)> {
        let mut pos = *self.block_offsets.get(block_idx)? as usize;
        let len = decode_varint_u32(&self.data, &mut pos).ok()? as usize;
        let end = pos.checked_add(len)?;
        let key = self.data.get(pos..end)?;
        Some((key, end))
    }
}

#[inline]
fn longest_common_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}
