//! Zero-dependency, deterministic, random-access block-compressed `.bsrc` codec
//! (`BSRCZ\x00\x01\x00`).
//!
//! # Binary Layout (all little-endian)
//!
//! 1. **Fixed Header (48 bytes)**:
//!    - `0..8`: `magic` (`b"BSRCZ\x00\x01\x00"`)
//!    - `8..12`: `version` (`u32`, currently `1`)
//!    - `12..16`: `block_size_bytes` (`u32`, default `32_768` or `65_536`)
//!    - `16..24`: `total_uncompressed_len` (`u64`)
//!    - `24..28`: `block_count` (`u32`)
//!    - `28..32`: `flags` (`u32`, must be `0` in v1)
//!    - `32..40`: `index_offset` (`u64`, byte offset to block offset index table)
//!    - `40..44`: `reserved` (`u32`, must be `0`)
//!    - `44..48`: `header_crc32` (`u32`, IEEE 802.3 CRC-32 over header bytes `0..44`)
//! 2. **Compressed Block Payloads**:
//!    - Contiguous sequence of `block_count` independently compressed blocks starting at byte `48`.
//!    - Each block uses either `BlockCodec::RawDeflateFixedHuffman` (RFC 1951 fixed-Huffman LZ77)
//!      or `BlockCodec::Stored` (automatic fallback when compressed payload `>=` raw length).
//! 3. **Block Offset Index Table** (at `index_offset`, `block_count * 24` bytes):
//!    - `0..8`: `compressed_offset` (`u64`, file offset of block payload)
//!    - `8..12`: `compressed_len` (`u32`, byte length of stored/compressed payload)
//!    - `12..16`: `uncompressed_len` (`u32`, exact uncompressed byte length of block)
//!    - `16..20`: `block_crc32` (`u32`, IEEE 802.3 CRC-32 of uncompressed block bytes)
//!    - `20..21`: `codec` (`u8`: `0` = Stored, `1` = RawDeflateFixedHuffman)
//!    - `21..24`: `reserved` (`[u8; 3]`, must be `[0, 0, 0]`)
//!
//! Because every non-final block has exact uncompressed length `block_size_bytes`,
//! any arbitrary byte span `[offset, offset + len)` maps in O(1) arithmetic to the
//! exact range of touched blocks, decompressing and CRC-verifying only those blocks.

use crate::bpack::{BsrcStore, BSRC_MEDIA_MAGIC};
use crate::ingest::media_deflate::{crc32, inflate_raw};
use std::error::Error;
use std::fmt;
use std::ops::RangeInclusive;

/// 8-byte magic header identifying a block-compressed `.bsrc` container.
pub const BSRCZ_MAGIC: [u8; 8] = *b"BSRCZ\x00\x01\x00";

/// Current container format version.
pub const BSRCZ_VERSION: u32 = 1;

/// Fixed byte length of the `BSRCZ` header.
pub const BSRCZ_HEADER_LEN: usize = 48;

/// Fixed byte length of each entry in the block offset index table.
pub const BSRCZ_BLOCK_ENTRY_LEN: usize = 24;

/// Default uncompressed block size (32 KiB).
pub const DEFAULT_BLOCK_SIZE_BYTES: u32 = 32_768;

/// Alternative 64 KiB uncompressed block size.
pub const BLOCK_SIZE_64K_BYTES: u32 = 65_536;

/// Minimum supported uncompressed block size in bytes.
pub const MIN_BLOCK_SIZE_BYTES: u32 = 1;

/// Maximum supported uncompressed block size in bytes (1 MiB).
pub const MAX_BLOCK_SIZE_BYTES: u32 = 1_048_576;

/// Legacy canonical uncompressed `.bsrc` text sidecar magic (`BsrcStore`).
const LEGACY_BSRC_MAGIC: [u8; 8] = *b"BSRC\x00\x01\x00\x00";

/// Maximum LZ77 back-reference window distance allowed by RFC 1951 (`inflate_raw`).
const LZ77_WINDOW_SIZE: usize = 32_768;

/// Minimum and maximum LZ77 match lengths in RFC 1951.
const LZ77_MIN_MATCH: usize = 3;
const LZ77_MAX_MATCH: usize = 258;

/// Fixed hash table size for deterministic LZ77 match finding.
const HASH_BITS: usize = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;
const HASH_MASK: usize = HASH_SIZE - 1;

/// Maximum hash-chain walk per position (balances speed and compression ratio).
const MAX_CHAIN_LEN: usize = 64;

/// Sentinel for empty hash chain slots.
const CHAIN_NONE: u32 = u32::MAX;

/// RFC 1951 §3.2.5 base lengths for symbols 257..=285.
const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

/// RFC 1951 §3.2.5 extra bits for length symbols 257..=285.
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

/// RFC 1951 §3.2.5 base distances for distance symbols 0..=29.
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

/// RFC 1951 §3.2.5 extra bits for distance symbols 0..=29.
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Compression codec stored per block in the `BSRCZ` block index table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BlockCodec {
    /// Raw uncompressed bytes (used when Deflate does not shrink the block).
    Stored = 0,
    /// Raw RFC 1951 Deflate block encoded with fixed Huffman codes.
    RawDeflateFixedHuffman = 1,
}

impl BlockCodec {
    fn from_u8(v: u8) -> Result<Self, BsrcCompressError> {
        match v {
            0 => Ok(Self::Stored),
            1 => Ok(Self::RawDeflateFixedHuffman),
            other => Err(BsrcCompressError::UnsupportedCodec(other)),
        }
    }
}

/// Errors produced by `BSRCZ` compression, parsing, verification, or span reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BsrcCompressError {
    /// Configured or decoded block size is outside `[MIN_BLOCK_SIZE_BYTES, MAX_BLOCK_SIZE_BYTES]`.
    InvalidBlockSize(u32),
    /// Input buffer ended before the expected byte boundary.
    TruncatedData { expected: usize, actual: usize },
    /// Leading 8 bytes did not match `BSRCZ\x00\x01\x00`.
    InvalidMagic([u8; 8]),
    /// Container version is not supported.
    UnsupportedVersion(u32),
    /// Non-zero or unrecognized header flags.
    UnsupportedFlags(u32),
    /// Header CRC-32 did not match bytes `0..44`.
    HeaderCrcMismatch { expected: u32, actual: u32 },
    /// Block offset index table failed structural validation.
    MalformedBlockTable(&'static str),
    /// Unknown per-block codec identifier.
    UnsupportedCodec(u8),
    /// Decompressed block CRC-32 did not match the index table entry.
    BlockCrcMismatch {
        block_index: usize,
        expected: u32,
        actual: u32,
    },
    /// Raw Deflate decompression failed for a block.
    DecompressionFailed { block_index: usize, reason: String },
    /// Decompressed block byte length did not match `uncompressed_len`.
    DecompressedLengthMismatch {
        block_index: usize,
        expected: usize,
        actual: usize,
    },
    /// Requested byte span `[offset, offset + len)` exceeds `total_uncompressed_len`.
    SpanOutOfBounds {
        offset: u64,
        len: usize,
        total_len: u64,
    },
    /// Requested output buffer allocation exceeded platform limits (`isize::MAX`) or failed.
    AllocationLimitExceeded { requested: u64 },
    /// Requested UTF-8 span contained invalid UTF-8 bytes.
    InvalidUtf8(String),
    /// Legacy `BSRC`/`BSRM` container failed validation.
    LegacyFormatError(String),
}

impl fmt::Display for BsrcCompressError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBlockSize(sz) => write!(
                f,
                "invalid BSRCZ block size {sz} (expected {MIN_BLOCK_SIZE_BYTES}..={MAX_BLOCK_SIZE_BYTES})"
            ),
            Self::TruncatedData { expected, actual } => {
                write!(f, "truncated BSRCZ data: expected at least {expected} bytes, got {actual}")
            }
            Self::InvalidMagic(magic) => write!(f, "invalid BSRCZ magic: {magic:?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported BSRCZ version: {v}"),
            Self::UnsupportedFlags(flags) => write!(f, "unsupported BSRCZ flags: {flags:#010x}"),
            Self::HeaderCrcMismatch { expected, actual } => write!(
                f,
                "BSRCZ header CRC32 mismatch: expected {expected:#010x}, got {actual:#010x}"
            ),
            Self::MalformedBlockTable(reason) => write!(f, "malformed BSRCZ block table: {reason}"),
            Self::UnsupportedCodec(c) => write!(f, "unsupported BSRCZ block codec: {c}"),
            Self::BlockCrcMismatch {
                block_index,
                expected,
                actual,
            } => write!(
                f,
                "BSRCZ block {block_index} CRC32 mismatch: expected {expected:#010x}, got {actual:#010x}"
            ),
            Self::DecompressionFailed {
                block_index,
                reason,
            } => write!(f, "BSRCZ block {block_index} decompression failed: {reason}"),
            Self::DecompressedLengthMismatch {
                block_index,
                expected,
                actual,
            } => write!(
                f,
                "BSRCZ block {block_index} length mismatch: expected {expected} bytes, got {actual}"
            ),
            Self::SpanOutOfBounds {
                offset,
                len,
                total_len,
            } => write!(
                f,
                "requested span [{offset}, +{len}) is out of bounds (total_len={total_len})"
            ),
            Self::AllocationLimitExceeded { requested } => write!(
                f,
                "requested allocation of {requested} bytes exceeds platform limit or available memory"
            ),
            Self::InvalidUtf8(reason) => write!(f, "span is not valid UTF-8: {reason}"),
            Self::LegacyFormatError(reason) => write!(f, "invalid legacy .bsrc container: {reason}"),
        }
    }
}

impl Error for BsrcCompressError {}

/// Parsed 48-byte `BSRCZ` container header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BsrczHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub block_size_bytes: u32,
    pub total_uncompressed_len: u64,
    pub block_count: u32,
    pub flags: u32,
    pub index_offset: u64,
    pub header_crc32: u32,
}

/// Parsed 24-byte entry from the `BSRCZ` block offset index table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockIndexEntry {
    pub compressed_offset: u64,
    pub compressed_len: u32,
    pub uncompressed_len: u32,
    pub block_crc32: u32,
    pub codec: BlockCodec,
}

/// Summary compression statistics for a `BSRCZ` container.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BsrczStats {
    pub block_size_bytes: u32,
    pub total_uncompressed_len: u64,
    pub total_compressed_len: u64,
    pub payload_compressed_len: u64,
    pub block_count: usize,
    pub compressed_blocks: usize,
    pub stored_blocks: usize,
    pub compression_ratio: f64,
}

// ============================================================================
// Deterministic RFC 1951 Fixed-Huffman LZ77 Compressor
// ============================================================================

/// LSB-first bitstream writer for RFC 1951 raw Deflate streams.
struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits_lsb(&mut self, value: u32, count: u8) {
        if count == 0 {
            return;
        }
        self.buf |= u64::from(value) << self.bits;
        self.bits += u32::from(count);
        while self.bits >= 8 {
            self.out.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }

    /// Writes `count` bits of `code` MSB-first into the LSB-first bitstream
    /// (RFC 1951 §3.1.1 Huffman code bit ordering).
    #[inline]
    fn write_huffman_msb(&mut self, code: u16, count: u8) {
        let rev = reverse_bits(code, count);
        self.write_bits_lsb(u32::from(rev), count);
    }

    #[inline]
    fn write_fixed_litlen(&mut self, sym: u16) {
        match sym {
            0..=143 => self.write_huffman_msb(0b0011_0000 + sym, 8),
            144..=255 => self.write_huffman_msb(0b1_1001_0000 + (sym - 144), 9),
            256..=279 => self.write_huffman_msb(sym - 256, 7),
            280..=287 => self.write_huffman_msb(0b1100_0000 + (sym - 280), 8),
            _ => unreachable!("litlen symbol out of range"),
        }
    }

    #[inline]
    fn write_fixed_dist(&mut self, dist_sym: u16) {
        self.write_huffman_msb(dist_sym, 5);
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push((self.buf & 0xFF) as u8);
            self.buf = 0;
            self.bits = 0;
        }
        self.out
    }
}

#[inline]
fn reverse_bits(mut code: u16, count: u8) -> u16 {
    let mut out = 0u16;
    for _ in 0..count {
        out = (out << 1) | (code & 1);
        code >>= 1;
    }
    out
}

#[inline]
fn hash3(data: &[u8], pos: usize) -> usize {
    let v = u32::from(data[pos])
        | (u32::from(data[pos + 1]) << 8)
        | (u32::from(data[pos + 2]) << 16);
    ((v.wrapping_mul(0x1E35_A7BD)) >> (32 - HASH_BITS)) as usize & HASH_MASK
}

#[inline]
fn length_code(length: usize) -> (u16, u8, u32) {
    debug_assert!((LZ77_MIN_MATCH..=LZ77_MAX_MATCH).contains(&length));
    if length == 258 {
        return (285, 0, 0);
    }
    // Find largest LEN_BASE[idx] <= length.
    let len_u16 = length as u16;
    let mut lo = 0usize;
    let mut hi = 28usize;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if LEN_BASE[mid] <= len_u16 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let idx = lo;
    let extra_bits = LEN_EXTRA[idx];
    let extra_val = u32::from(len_u16 - LEN_BASE[idx]);
    (257 + idx as u16, extra_bits, extra_val)
}

#[inline]
fn dist_code(distance: usize) -> (u16, u8, u32) {
    debug_assert!((1..=LZ77_WINDOW_SIZE).contains(&distance));
    let dist_u16 = distance as u16;
    let mut lo = 0usize;
    let mut hi = DIST_BASE.len();
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if DIST_BASE[mid] <= dist_u16 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let idx = lo;
    let extra_bits = DIST_EXTRA[idx];
    let extra_val = u32::from(dist_u16 - DIST_BASE[idx]);
    (idx as u16, extra_bits, extra_val)
}

/// Finds the longest LZ77 match at `pos` within `LZ77_WINDOW_SIZE` using the
/// deterministic hash chain.
#[inline]
fn find_best_match(
    input: &[u8],
    pos: usize,
    head: &[u32],
    prev: &[u32],
) -> (usize, usize) {
    let remaining = input.len() - pos;
    if remaining < LZ77_MIN_MATCH {
        return (0, 0);
    }
    let max_len = remaining.min(LZ77_MAX_MATCH);
    let min_pos = pos.saturating_sub(LZ77_WINDOW_SIZE);
    let h = hash3(input, pos);

    let mut candidate = head[h];
    let mut best_len = 0usize;
    let mut best_dist = 0usize;
    let mut steps = 0usize;

    while candidate != CHAIN_NONE && steps < MAX_CHAIN_LEN {
        let cand_pos = candidate as usize;
        if cand_pos < min_pos || cand_pos >= pos {
            break;
        }
        // Quick tail-byte filter when we already have a candidate match.
        if best_len == 0 || input[cand_pos + best_len] == input[pos + best_len] {
            let mut l = 0usize;
            while l < max_len && input[cand_pos + l] == input[pos + l] {
                l += 1;
            }
            if l >= LZ77_MIN_MATCH && l > best_len {
                let dist = pos - cand_pos;
                // Avoid emitting a 3-byte match at very large distances where
                // fixed-Huffman match encoding (>= 24 bits) does not beat 3 literals.
                if !(l == 3 && dist > 4096) {
                    best_len = l;
                    best_dist = dist;
                    if best_len == max_len {
                        break;
                    }
                }
            }
        }
        candidate = prev[cand_pos];
        steps += 1;
    }

    (best_len, best_dist)
}

#[inline]
fn insert_hash(input: &[u8], pos: usize, head: &mut [u32], prev: &mut [u32]) {
    if pos + LZ77_MIN_MATCH <= input.len() {
        let h = hash3(input, pos);
        prev[pos] = head[h];
        head[h] = pos as u32;
    }
}

/// Compresses `input` into a deterministic RFC 1951 raw Deflate stream using
/// Fixed Huffman codes (`BFINAL = 1`, `BTYPE = 01`) with LZ77 hash-chain + lazy matching.
#[must_use]
pub fn compress_raw_deflate_fixed(input: &[u8]) -> Vec<u8> {
    let mut writer = BitWriter::with_capacity(input.len() / 2 + 16);

    // Block header: BFINAL = 1 (1 bit), BTYPE = 01 (2 bits).
    writer.write_bits_lsb(1, 1);
    writer.write_bits_lsb(1, 2);

    if input.is_empty() {
        writer.write_fixed_litlen(256);
        return writer.finish();
    }

    let mut head = vec![CHAIN_NONE; HASH_SIZE];
    let mut prev = vec![CHAIN_NONE; input.len()];

    let mut pos = 0usize;
    while pos < input.len() {
        let (match_len, match_dist) = find_best_match(input, pos, &head, &prev);
        insert_hash(input, pos, &mut head, &mut prev);

        if match_len >= LZ77_MIN_MATCH {
            // Lazy match: check if pos + 1 offers a strictly longer match.
            if match_len < 128 && pos + 1 + LZ77_MIN_MATCH <= input.len() {
                let (next_len, _next_dist) = find_best_match(input, pos + 1, &head, &prev);
                if next_len > match_len + 1 {
                    writer.write_fixed_litlen(u16::from(input[pos]));
                    pos += 1;
                    continue;
                }
            }

            let (len_sym, len_extra_bits, len_extra_val) = length_code(match_len);
            let (dist_sym, dist_extra_bits, dist_extra_val) = dist_code(match_dist);

            writer.write_fixed_litlen(len_sym);
            writer.write_bits_lsb(len_extra_val, len_extra_bits);
            writer.write_fixed_dist(dist_sym);
            writer.write_bits_lsb(dist_extra_val, dist_extra_bits);

            for p in (pos + 1)..(pos + match_len) {
                insert_hash(input, p, &mut head, &mut prev);
            }
            pos += match_len;
        } else {
            writer.write_fixed_litlen(u16::from(input[pos]));
            pos += 1;
        }
    }

    // End-of-block symbol (256).
    writer.write_fixed_litlen(256);
    writer.finish()
}

// ============================================================================
// Streaming Block-Compressed Writer
// ============================================================================

/// Streaming/chunked writer that builds a deterministic `BSRCZ\x00\x01\x00` container.
pub struct CompressedBsrcWriter {
    block_size_bytes: u32,
    total_uncompressed_len: u64,
    pending: Vec<u8>,
    payloads: Vec<u8>,
    entries: Vec<BlockIndexEntry>,
}

impl Default for CompressedBsrcWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl CompressedBsrcWriter {
    /// Creates a new writer using the default 32 KiB block size.
    #[must_use]
    pub fn new() -> Self {
        Self {
            block_size_bytes: DEFAULT_BLOCK_SIZE_BYTES,
            total_uncompressed_len: 0,
            pending: Vec::with_capacity(DEFAULT_BLOCK_SIZE_BYTES as usize),
            payloads: Vec::new(),
            entries: Vec::new(),
        }
    }

    /// Creates a new writer with an explicit uncompressed block size.
    pub fn with_block_size(block_size_bytes: u32) -> Result<Self, BsrcCompressError> {
        if !(MIN_BLOCK_SIZE_BYTES..=MAX_BLOCK_SIZE_BYTES).contains(&block_size_bytes) {
            return Err(BsrcCompressError::InvalidBlockSize(block_size_bytes));
        }
        Ok(Self {
            block_size_bytes,
            total_uncompressed_len: 0,
            pending: Vec::with_capacity(block_size_bytes as usize),
            payloads: Vec::new(),
            entries: Vec::new(),
        })
    }

    /// Appends raw bytes to the stream, flushing full blocks immediately.
    pub fn write(&mut self, mut data: &[u8]) {
        let block_size = self.block_size_bytes as usize;
        while !data.is_empty() {
            let space = block_size - self.pending.len();
            let take = space.min(data.len());
            self.pending.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.pending.len() == block_size {
                self.flush_pending_block();
            }
        }
    }

    /// Appends UTF-8 text to the stream.
    pub fn write_str(&mut self, text: &str) {
        self.write(text.as_bytes());
    }

    /// Compresses a byte slice in one call with the given block size.
    pub fn compress_bytes(data: &[u8], block_size_bytes: u32) -> Result<Vec<u8>, BsrcCompressError> {
        let mut writer = Self::with_block_size(block_size_bytes)?;
        writer.write(data);
        Ok(writer.finish())
    }

    fn flush_pending_block(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let block_crc32 = crc32(&self.pending);
        let uncompressed_len =
            u32::try_from(self.pending.len()).expect("pending block exceeds u32::MAX");
        let compressed_offset = (BSRCZ_HEADER_LEN as u64)
            .checked_add(self.payloads.len() as u64)
            .expect("compressed payload offset overflow");

        let deflated = compress_raw_deflate_fixed(&self.pending);
        let (codec, compressed_len) = if deflated.len() < self.pending.len() {
            let deflated_len =
                u32::try_from(deflated.len()).expect("deflated block exceeds u32::MAX");
            self.payloads.extend_from_slice(&deflated);
            (BlockCodec::RawDeflateFixedHuffman, deflated_len)
        } else {
            self.payloads.extend_from_slice(&self.pending);
            (BlockCodec::Stored, uncompressed_len)
        };

        self.entries.push(BlockIndexEntry {
            compressed_offset,
            compressed_len,
            uncompressed_len,
            block_crc32,
            codec,
        });
        self.total_uncompressed_len = self
            .total_uncompressed_len
            .checked_add(u64::from(uncompressed_len))
            .expect("total uncompressed length overflow");
        self.pending.clear();
    }

    /// Finalizes any buffered partial block, appends the block offset index table,
    /// writes the CRC-protected header, and returns the complete `BSRCZ` bytes.
    #[must_use]
    pub fn finish(mut self) -> Vec<u8> {
        if !self.pending.is_empty() {
            self.flush_pending_block();
        }

        let block_count =
            u32::try_from(self.entries.len()).expect("block count exceeds u32::MAX");
        let index_offset = (BSRCZ_HEADER_LEN as u64)
            .checked_add(self.payloads.len() as u64)
            .expect("index offset overflow");
        let index_len = self
            .entries
            .len()
            .checked_mul(BSRCZ_BLOCK_ENTRY_LEN)
            .expect("index table length overflow");
        let total_len = BSRCZ_HEADER_LEN
            .checked_add(self.payloads.len())
            .and_then(|n| n.checked_add(index_len))
            .expect("container total length overflow");

        let mut out = Vec::with_capacity(total_len);

        // Header bytes 0..44.
        out.extend_from_slice(&BSRCZ_MAGIC);
        out.extend_from_slice(&BSRCZ_VERSION.to_le_bytes());
        out.extend_from_slice(&self.block_size_bytes.to_le_bytes());
        out.extend_from_slice(&self.total_uncompressed_len.to_le_bytes());
        out.extend_from_slice(&block_count.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // flags
        out.extend_from_slice(&index_offset.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // reserved
        let header_crc32 = crc32(&out[..44]);
        out.extend_from_slice(&header_crc32.to_le_bytes());
        debug_assert_eq!(out.len(), BSRCZ_HEADER_LEN);

        // Compressed block payloads.
        out.extend_from_slice(&self.payloads);

        // Fixed-size block offset index table.
        for entry in &self.entries {
            out.extend_from_slice(&entry.compressed_offset.to_le_bytes());
            out.extend_from_slice(&entry.compressed_len.to_le_bytes());
            out.extend_from_slice(&entry.uncompressed_len.to_le_bytes());
            out.extend_from_slice(&entry.block_crc32.to_le_bytes());
            out.push(entry.codec as u8);
            out.extend_from_slice(&[0u8; 3]);
        }

        debug_assert_eq!(out.len(), total_len);
        out
    }
}

// ============================================================================
// Random-Access Block-Compressed Reader
// ============================================================================

/// Random-access reader for `BSRCZ\x00\x01\x00` block-compressed `.bsrc` containers.
///
/// Validates header magic, version, flags, header CRC-32, and the full block offset
/// index table up front, then decompresses and CRC-verifies only the blocks touched
/// by each [`read_span`](Self::read_span) request.
#[derive(Debug, Clone)]
pub struct CompressedBsrcReader {
    data: Vec<u8>,
    header: BsrczHeader,
    blocks: Vec<BlockIndexEntry>,
}

impl CompressedBsrcReader {
    /// Parses and structurally validates a `BSRCZ` container from owned bytes.
    pub fn from_bytes(data: Vec<u8>) -> Result<Self, BsrcCompressError> {
        if data.len() < BSRCZ_HEADER_LEN {
            return Err(BsrcCompressError::TruncatedData {
                expected: BSRCZ_HEADER_LEN,
                actual: data.len(),
            });
        }

        let magic: [u8; 8] = data[0..8].try_into().unwrap();
        if magic != BSRCZ_MAGIC {
            return Err(BsrcCompressError::InvalidMagic(magic));
        }

        let version = read_u32_le(&data, 8);
        if version != BSRCZ_VERSION {
            return Err(BsrcCompressError::UnsupportedVersion(version));
        }

        let block_size_bytes = read_u32_le(&data, 12);
        if !(MIN_BLOCK_SIZE_BYTES..=MAX_BLOCK_SIZE_BYTES).contains(&block_size_bytes) {
            return Err(BsrcCompressError::InvalidBlockSize(block_size_bytes));
        }

        let total_uncompressed_len = read_u64_le(&data, 16);
        let block_count = read_u32_le(&data, 24);
        let flags = read_u32_le(&data, 28);
        if flags != 0 {
            return Err(BsrcCompressError::UnsupportedFlags(flags));
        }

        let index_offset = read_u64_le(&data, 32);
        let reserved = read_u32_le(&data, 40);
        if reserved != 0 {
            return Err(BsrcCompressError::MalformedBlockTable(
                "non-zero reserved header field",
            ));
        }

        let header_crc32 = read_u32_le(&data, 44);
        let actual_header_crc32 = crc32(&data[..44]);
        if actual_header_crc32 != header_crc32 {
            return Err(BsrcCompressError::HeaderCrcMismatch {
                expected: header_crc32,
                actual: actual_header_crc32,
            });
        }

        // Validate index offset and table bounds.
        let index_offset_usize = usize::try_from(index_offset).map_err(|_| {
            BsrcCompressError::MalformedBlockTable("index_offset overflows usize")
        })?;
        if index_offset_usize < BSRCZ_HEADER_LEN || index_offset_usize > data.len() {
            return Err(BsrcCompressError::MalformedBlockTable(
                "index_offset out of file bounds",
            ));
        }

        let block_count_usize = usize::try_from(block_count).map_err(|_| {
            BsrcCompressError::MalformedBlockTable("block_count overflows usize")
        })?;
        let expected_index_bytes = block_count_usize
            .checked_mul(BSRCZ_BLOCK_ENTRY_LEN)
            .ok_or(BsrcCompressError::MalformedBlockTable(
                "block table size overflow",
            ))?;
        let expected_total_len = index_offset_usize
            .checked_add(expected_index_bytes)
            .ok_or(BsrcCompressError::MalformedBlockTable(
                "total container size overflow",
            ))?;
        if data.len() < expected_total_len {
            return Err(BsrcCompressError::TruncatedData {
                expected: expected_total_len,
                actual: data.len(),
            });
        }
        if data.len() != expected_total_len {
            return Err(BsrcCompressError::MalformedBlockTable(
                "trailing bytes after block index table",
            ));
        }

        // Verify block_count consistency with total_uncompressed_len.
        let expected_blocks = if total_uncompressed_len == 0 {
            0u64
        } else {
            total_uncompressed_len.div_ceil(u64::from(block_size_bytes))
        };
        if u64::from(block_count) != expected_blocks {
            return Err(BsrcCompressError::MalformedBlockTable(
                "block_count does not match total_uncompressed_len / block_size_bytes",
            ));
        }

        // Parse and validate every block index entry.
        let mut blocks = try_alloc_vec::<BlockIndexEntry>(block_count_usize)?;
        let mut expected_payload_offset = BSRCZ_HEADER_LEN as u64;
        let mut sum_uncompressed = 0u64;

        for idx in 0..block_count_usize {
            let base = index_offset_usize + idx * BSRCZ_BLOCK_ENTRY_LEN;
            let compressed_offset = read_u64_le(&data, base);
            let compressed_len = read_u32_le(&data, base + 8);
            let uncompressed_len = read_u32_le(&data, base + 12);
            let block_crc32 = read_u32_le(&data, base + 16);
            let codec = BlockCodec::from_u8(data[base + 20])?;
            if data[base + 21..base + 24] != [0, 0, 0] {
                return Err(BsrcCompressError::MalformedBlockTable(
                    "non-zero reserved bytes in block index entry",
                ));
            }

            if uncompressed_len == 0 || uncompressed_len > block_size_bytes {
                return Err(BsrcCompressError::MalformedBlockTable(
                    "block uncompressed_len out of range",
                ));
            }
            if idx + 1 < block_count_usize && uncompressed_len != block_size_bytes {
                return Err(BsrcCompressError::MalformedBlockTable(
                    "non-final block has uncompressed_len != block_size_bytes",
                ));
            }
            if codec == BlockCodec::Stored && compressed_len != uncompressed_len {
                return Err(BsrcCompressError::MalformedBlockTable(
                    "stored block has compressed_len != uncompressed_len",
                ));
            }
            if codec == BlockCodec::RawDeflateFixedHuffman && compressed_len == 0 {
                return Err(BsrcCompressError::MalformedBlockTable(
                    "compressed block has zero compressed_len",
                ));
            }
            if compressed_offset != expected_payload_offset {
                return Err(BsrcCompressError::MalformedBlockTable(
                    "non-contiguous or overlapping block payload offset",
                ));
            }
            let payload_end = compressed_offset
                .checked_add(u64::from(compressed_len))
                .ok_or(BsrcCompressError::MalformedBlockTable(
                    "block payload end overflow",
                ))?;
            if payload_end > index_offset {
                return Err(BsrcCompressError::MalformedBlockTable(
                    "block payload extends past index_offset",
                ));
            }

            expected_payload_offset = payload_end;
            sum_uncompressed = sum_uncompressed
                .checked_add(u64::from(uncompressed_len))
                .ok_or(BsrcCompressError::MalformedBlockTable(
                    "total uncompressed length overflow",
                ))?;

            blocks.push(BlockIndexEntry {
                compressed_offset,
                compressed_len,
                uncompressed_len,
                block_crc32,
                codec,
            });
        }

        if expected_payload_offset != index_offset {
            return Err(BsrcCompressError::MalformedBlockTable(
                "gap between last block payload and index_offset",
            ));
        }
        if sum_uncompressed != total_uncompressed_len {
            return Err(BsrcCompressError::MalformedBlockTable(
                "sum of block uncompressed_len does not match header total_uncompressed_len",
            ));
        }

        let header = BsrczHeader {
            magic,
            version,
            block_size_bytes,
            total_uncompressed_len,
            block_count,
            flags,
            index_offset,
            header_crc32,
        };

        Ok(Self {
            data,
            header,
            blocks,
        })
    }

    /// Returns the validated container header.
    #[must_use]
    pub fn header(&self) -> &BsrczHeader {
        &self.header
    }

    /// Returns the validated block offset index table.
    #[must_use]
    pub fn block_table(&self) -> &[BlockIndexEntry] {
        &self.blocks
    }

    /// Total uncompressed payload length in bytes.
    #[must_use]
    pub fn total_uncompressed_len(&self) -> u64 {
        self.header.total_uncompressed_len
    }

    /// Number of blocks in the container.
    #[must_use]
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Computes summary compression statistics for this container.
    #[must_use]
    pub fn stats(&self) -> BsrczStats {
        let mut payload_compressed_len = 0u64;
        let mut compressed_blocks = 0usize;
        let mut stored_blocks = 0usize;

        for entry in &self.blocks {
            payload_compressed_len += u64::from(entry.compressed_len);
            match entry.codec {
                BlockCodec::RawDeflateFixedHuffman => compressed_blocks += 1,
                BlockCodec::Stored => stored_blocks += 1,
            }
        }

        let total_compressed_len = self.data.len() as u64;
        let compression_ratio = if self.header.total_uncompressed_len == 0 {
            1.0
        } else {
            total_compressed_len as f64 / self.header.total_uncompressed_len as f64
        };

        BsrczStats {
            block_size_bytes: self.header.block_size_bytes,
            total_uncompressed_len: self.header.total_uncompressed_len,
            total_compressed_len,
            payload_compressed_len,
            block_count: self.blocks.len(),
            compressed_blocks,
            stored_blocks,
            compression_ratio,
        }
    }

    /// Computes the exact inclusive range of block indices touched by `[offset, offset + len)`.
    /// Returns `Ok(None)` for a valid empty span (`len == 0`).
    pub fn touched_block_range(
        &self,
        offset: u64,
        len: usize,
    ) -> Result<Option<RangeInclusive<usize>>, BsrcCompressError> {
        let end = offset
            .checked_add(len as u64)
            .ok_or(BsrcCompressError::SpanOutOfBounds {
                offset,
                len,
                total_len: self.header.total_uncompressed_len,
            })?;
        if end > self.header.total_uncompressed_len {
            return Err(BsrcCompressError::SpanOutOfBounds {
                offset,
                len,
                total_len: self.header.total_uncompressed_len,
            });
        }
        if len == 0 {
            return Ok(None);
        }
        let bs = u64::from(self.header.block_size_bytes);
        let first = usize::try_from(offset / bs).map_err(|_| {
            BsrcCompressError::MalformedBlockTable("first block index overflows usize")
        })?;
        let last = usize::try_from((end - 1) / bs).map_err(|_| {
            BsrcCompressError::MalformedBlockTable("last block index overflows usize")
        })?;
        if last >= self.blocks.len() {
            return Err(BsrcCompressError::MalformedBlockTable(
                "computed block index out of range",
            ));
        }
        Ok(Some(first..=last))
    }

    /// Decompresses and CRC-verifies a single block by index.
    pub fn read_block(&self, block_index: usize) -> Result<Vec<u8>, BsrcCompressError> {
        let entry = self
            .blocks
            .get(block_index)
            .ok_or(BsrcCompressError::MalformedBlockTable(
                "block index out of range",
            ))?;
        let start = usize::try_from(entry.compressed_offset).map_err(|_| {
            BsrcCompressError::MalformedBlockTable("block offset overflows usize")
        })?;
        let compressed_len = usize::try_from(entry.compressed_len).map_err(|_| {
            BsrcCompressError::MalformedBlockTable("block compressed_len overflows usize")
        })?;
        let end = start.checked_add(compressed_len).ok_or(
            BsrcCompressError::MalformedBlockTable("block payload end overflows usize"),
        )?;
        let payload = self
            .data
            .get(start..end)
            .ok_or(BsrcCompressError::MalformedBlockTable(
                "block payload slice out of bounds",
            ))?;
        let expected_len = usize::try_from(entry.uncompressed_len).map_err(|_| {
            BsrcCompressError::MalformedBlockTable("block uncompressed_len overflows usize")
        })?;

        let raw = match entry.codec {
            BlockCodec::Stored => {
                let mut buf = try_alloc_vec::<u8>(payload.len())?;
                buf.extend_from_slice(payload);
                buf
            }
            BlockCodec::RawDeflateFixedHuffman => {
                inflate_raw(payload, expected_len).map_err(|err| {
                    BsrcCompressError::DecompressionFailed {
                        block_index,
                        reason: err.to_string(),
                    }
                })?
            }
        };

        if raw.len() != expected_len {
            return Err(BsrcCompressError::DecompressedLengthMismatch {
                block_index,
                expected: expected_len,
                actual: raw.len(),
            });
        }

        let actual_crc = crc32(&raw);
        if actual_crc != entry.block_crc32 {
            return Err(BsrcCompressError::BlockCrcMismatch {
                block_index,
                expected: entry.block_crc32,
                actual: actual_crc,
            });
        }

        Ok(raw)
    }

    /// Reads an arbitrary byte span `[offset, offset + len)` on demand while
    /// enforcing an explicit upper bound `max_alloc_bytes` on the output buffer
    /// allocation, failing closed with [`BsrcCompressError::AllocationLimitExceeded`]
    /// instead of panicking on oversized spans or OOM.
    pub fn read_span_bounded(
        &self,
        offset: u64,
        len: usize,
        max_alloc_bytes: usize,
    ) -> Result<Vec<u8>, BsrcCompressError> {
        let Some(range) = self.touched_block_range(offset, len)? else {
            return Ok(Vec::new());
        };
        if len > max_alloc_bytes {
            return Err(BsrcCompressError::AllocationLimitExceeded {
                requested: len as u64,
            });
        }

        let bs = u64::from(self.header.block_size_bytes);
        let end = offset
            .checked_add(len as u64)
            .ok_or(BsrcCompressError::SpanOutOfBounds {
                offset,
                len,
                total_len: self.header.total_uncompressed_len,
            })?;
        let mut out = try_alloc_vec::<u8>(len)?;

        for block_idx in range {
            let block_data = self.read_block(block_idx)?;
            let block_start = (block_idx as u64).checked_mul(bs).ok_or(
                BsrcCompressError::MalformedBlockTable("block start offset overflow"),
            )?;
            let local_start_u64 = offset.saturating_sub(block_start);
            let local_end_u64 = end
                .saturating_sub(block_start)
                .min(block_data.len() as u64);
            let local_start = usize::try_from(local_start_u64).map_err(|_| {
                BsrcCompressError::MalformedBlockTable("local block start overflows usize")
            })?;
            let local_end = usize::try_from(local_end_u64).map_err(|_| {
                BsrcCompressError::MalformedBlockTable("local block end overflows usize")
            })?;
            out.extend_from_slice(&block_data[local_start..local_end]);
        }

        debug_assert_eq!(out.len(), len);
        Ok(out)
    }

    /// Reads an arbitrary byte span `[offset, offset + len)` on demand,
    /// decompressing and CRC-verifying **only** the touched blocks.
    pub fn read_span(&self, offset: u64, len: usize) -> Result<Vec<u8>, BsrcCompressError> {
        self.read_span_bounded(offset, len, isize::MAX as usize)
    }

    /// Decompresses and returns the entire uncompressed payload.
    pub fn read_all(&self) -> Result<Vec<u8>, BsrcCompressError> {
        let total = self.header.total_uncompressed_len;
        let len = usize::try_from(total)
            .ok()
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(BsrcCompressError::AllocationLimitExceeded { requested: total })?;
        self.read_span(0, len)
    }

    /// Decompresses and CRC-verifies every block in the container.
    pub fn verify_all_blocks(&self) -> Result<(), BsrcCompressError> {
        for block_idx in 0..self.blocks.len() {
            let _ = self.read_block(block_idx)?;
        }
        Ok(())
    }
}

// ============================================================================
// Transparent Unified `.bsrc` View (BSRCZ + Legacy Uncompressed)
// ============================================================================

/// Transparent reader over either a `BSRCZ` block-compressed `.bsrc` container
/// or a legacy uncompressed `.bsrc` (canonical `BSRC`/`BSRM` or raw headerless bytes).
pub enum UnifiedBsrcView {
    Compressed(CompressedBsrcReader),
    LegacyStore(BsrcStore),
    RawUncompressed(Vec<u8>),
}

impl UnifiedBsrcView {
    /// Opens `bytes` transparently:
    /// - `BSRCZ\x00\x01\x00` -> [`CompressedBsrcReader`]
    /// - `BSRC\x00\x01\x00\x00` or `BSRM\x00\x01\x00\x00` -> [`BsrcStore`]
    /// - Otherwise -> raw uncompressed byte slice (backward-compatible legacy fallback)
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, BsrcCompressError> {
        if bytes.len() >= BSRCZ_MAGIC.len() && bytes[..8] == BSRCZ_MAGIC {
            return Ok(Self::Compressed(CompressedBsrcReader::from_bytes(bytes)?));
        }
        if bytes.len() >= LEGACY_BSRC_MAGIC.len()
            && (bytes[..8] == LEGACY_BSRC_MAGIC || bytes[..8] == BSRC_MEDIA_MAGIC)
        {
            let store = BsrcStore::from_bytes(bytes)
                .map_err(|err| BsrcCompressError::LegacyFormatError(err.to_string()))?;
            return Ok(Self::LegacyStore(store));
        }
        Ok(Self::RawUncompressed(bytes))
    }

    /// Returns `true` if the backing container is `BSRCZ` block-compressed.
    #[must_use]
    pub fn is_compressed(&self) -> bool {
        matches!(self, Self::Compressed(_))
    }

    /// Total uncompressed payload length in bytes.
    #[must_use]
    pub fn total_len(&self) -> u64 {
        match self {
            Self::Compressed(r) => r.total_uncompressed_len(),
            Self::LegacyStore(s) => s.raw_bytes().len() as u64,
            Self::RawUncompressed(v) => v.len() as u64,
        }
    }

    /// Returns compression statistics if backed by a `BSRCZ` container, or `None` for legacy raw bytes.
    #[must_use]
    pub fn stats(&self) -> Option<BsrczStats> {
        match self {
            Self::Compressed(r) => Some(r.stats()),
            Self::LegacyStore(_) | Self::RawUncompressed(_) => None,
        }
    }

    /// Reads an arbitrary byte span `[offset, offset + len)` seamlessly across compressed or legacy formats.
    pub fn read_span(&self, offset: u64, len: usize) -> Result<Vec<u8>, BsrcCompressError> {
        match self {
            Self::Compressed(r) => r.read_span(offset, len),
            Self::LegacyStore(s) => slice_raw_span(s.raw_bytes(), offset, len),
            Self::RawUncompressed(v) => slice_raw_span(v, offset, len),
        }
    }

    /// Reads an arbitrary UTF-8 span `[offset, offset + len)`.
    pub fn read_str_span(&self, offset: u64, len: usize) -> Result<String, BsrcCompressError> {
        let bytes = self.read_span(offset, len)?;
        String::from_utf8(bytes).map_err(|err| BsrcCompressError::InvalidUtf8(err.to_string()))
    }

    /// Reads the entire uncompressed payload.
    pub fn read_all(&self) -> Result<Vec<u8>, BsrcCompressError> {
        match self {
            Self::Compressed(r) => r.read_all(),
            Self::LegacyStore(s) => {
                let raw = s.raw_bytes();
                let mut out = try_alloc_vec::<u8>(raw.len())?;
                out.extend_from_slice(raw);
                Ok(out)
            }
            Self::RawUncompressed(v) => {
                let mut out = try_alloc_vec::<u8>(v.len())?;
                out.extend_from_slice(v);
                Ok(out)
            }
        }
    }
}

/// Safely allocates an empty `Vec<T>` with exact capacity `len`, failing closed
/// with [`BsrcCompressError::AllocationLimitExceeded`] instead of panicking when
/// `len * size_of::<T>() > isize::MAX as usize` (e.g., `>= 2 GiB` on 32-bit/wasm32)
/// or when the allocator cannot satisfy the reservation.
fn try_alloc_vec<T>(len: usize) -> Result<Vec<T>, BsrcCompressError> {
    let byte_len = len
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(BsrcCompressError::AllocationLimitExceeded {
            requested: len as u64,
        })?;
    if byte_len > isize::MAX as usize {
        return Err(BsrcCompressError::AllocationLimitExceeded {
            requested: byte_len as u64,
        });
    }
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| {
        BsrcCompressError::AllocationLimitExceeded {
            requested: byte_len as u64,
        }
    })?;
    Ok(out)
}

fn slice_raw_span(raw: &[u8], offset: u64, len: usize) -> Result<Vec<u8>, BsrcCompressError> {
    let total_len = raw.len() as u64;
    let end = offset
        .checked_add(len as u64)
        .ok_or(BsrcCompressError::SpanOutOfBounds {
            offset,
            len,
            total_len,
        })?;
    if end > total_len {
        return Err(BsrcCompressError::SpanOutOfBounds {
            offset,
            len,
            total_len,
        });
    }
    let start_usize = usize::try_from(offset).map_err(|_| BsrcCompressError::SpanOutOfBounds {
        offset,
        len,
        total_len,
    })?;
    let end_usize = usize::try_from(end).map_err(|_| BsrcCompressError::SpanOutOfBounds {
        offset,
        len,
        total_len,
    })?;
    let mut out = try_alloc_vec::<u8>(len)?;
    out.extend_from_slice(&raw[start_usize..end_usize]);
    Ok(out)
}

#[inline]
fn read_u32_le(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
}

#[inline]
fn read_u64_le(data: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn try_alloc_vec_rejects_above_isize_max_without_panicking() {
        let over_limit = (isize::MAX as usize).saturating_add(1);
        assert!(matches!(
            try_alloc_vec::<u8>(over_limit),
            Err(BsrcCompressError::AllocationLimitExceeded { .. })
        ));
        assert!(matches!(
            try_alloc_vec::<u8>(usize::MAX),
            Err(BsrcCompressError::AllocationLimitExceeded { .. })
        ));
        // Element size multiplication overflow on multi-byte types.
        assert!(matches!(
            try_alloc_vec::<BlockIndexEntry>(usize::MAX / 2),
            Err(BsrcCompressError::AllocationLimitExceeded { .. })
        ));
    }
}
