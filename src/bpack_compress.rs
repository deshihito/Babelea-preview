//! Zero-dependency, deterministic `.bpack` compressed section wire container (`BPACKZ`)
//! and backward-compatible v1/v2/compressed reader.
//!
//! ## Wire Layout (`BPACKZ\x00\x01\x00`, all little-endian)
//! - **Header (64 bytes)**:
//!   - `0..9`: `BPACKZ_MAGIC` (`b"BPACKZ\x00\x01\x00"`)
//!   - `9`: `version` (`1`)
//!   - `10..12`: `reserved0` (`0`)
//!   - `12..16`: `flags` (`BPACK_FLAG_COMPRESSED_SECTIONS = 1 << 4`)
//!   - `16..24`: `total_raw_len: u64` (exact original `.bpack` byte length)
//!   - `24..28`: `entry_count: u32` (number of compressed section/chunk table entries)
//!   - `28..32`: `table_tag: u32` (`TAG_COMPRESSED_SECTION_TABLE = 20`)
//!   - `32..40`: `table_offset: u64` (`64`)
//!   - `40..44`: `full_raw_crc32: u32` (IEEE 802.3 CRC-32 of the complete original `.bpack`)
//!   - `44..48`: `header_table_crc32: u32` (CRC-32 over header excluding `44..48` + entry table)
//!   - `48..56`: `full_raw_fnv1a: u64` (FNV-1a 64-bit hash of the complete original `.bpack`)
//!   - `56..60`: `payload_crc32: u32` (IEEE 802.3 CRC-32 of the compressed payload region)
//!   - `60..64`: `reserved1: u32` (`0`)
//! - **Compressed Section Table (`entry_count * 40` bytes at offset 64)**:
//!   Each 40-byte entry stores `(tag, codec, raw_offset, raw_len, comp_offset, comp_len, raw_crc32)`.
//! - **Compressed Payload**:
//!   Contiguous deterministic per-section (or 64 KiB chunk) payloads encoded with either
//!   `CODEC_DEFLATE_FIXED` (RFC 1951 Fixed-Huffman LZ77, decoded via
//!   [`crate::ingest::media_deflate::inflate_raw`]) or `CODEC_RAW` when incompressible.
//!
//! Decompression reproduces the original `.bpack` v1/v2 byte sequence **bit-for-bit**
//! with fail-closed per-section CRC-32 and full-file CRC-32 / FNV-1a verification.

use crate::bpack::{Bpack, BPACK_MAGIC, BPACK_MAGIC_V1};
use crate::bpack_infinite_wire::{
    is_infinite_section_tag, TAG_BITEMPORAL_EPOCH, TAG_POLAR_QJL_INDEX, TAG_SUFFIX_AUTOMATON,
    TAG_SUMMARY_DAG,
};
use crate::fact::fnv1a;
use crate::ingest::media_deflate::{crc32, inflate_raw, DeflateError};
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

/// 9-byte magic prefix for the compressed `.bpack` section wire container.
pub const BPACKZ_MAGIC: [u8; 9] = *b"BPACKZ\x00\x01\x00";

/// Current `BPACKZ` wire container format version.
pub const BPACKZ_VERSION: u8 = 1;

/// Reserved section tag for the compressed section directory table.
pub const TAG_COMPRESSED_SECTION_TABLE: u32 = 20;

/// Header flag indicating section-level compressed `.bpack` wire layout.
pub const BPACK_FLAG_COMPRESSED_SECTIONS: u32 = 1 << 4;

/// Synthetic tag for the `.bpack` 64-byte header + section directory prefix.
pub const TAG_HEADER_AND_DIR: u32 = 0;

/// Synthetic tag for any non-zero inter-section or trailing gap bytes (for bit-exactness).
const TAG_GAP_RAW: u32 = u32::MAX;

/// Codec ID for uncompressed raw bytes (used when Deflate does not shrink a chunk).
pub const CODEC_RAW: u32 = 0;

/// Codec ID for deterministic LZ77 + RFC 1951 Fixed-Huffman raw Deflate.
pub const CODEC_DEFLATE_FIXED: u32 = 1;

/// Codec ID for stride-aware SoA byte-plane transposition + deterministic raw Deflate.
/// Payload layout: `[stride: u8 (2..=64)][raw_deflate_bytes...]`.
pub const CODEC_SOA_TRANSPOSE_DEFLATE: u32 = 2;

/// Codec ID for stride-aware SoA byte-plane transposition + per-column wrapping delta + Deflate.
/// Payload layout: `[stride: u8 (2..=64)][raw_deflate_bytes...]`.
pub const CODEC_SOA_DELTA_DEFLATE: u32 = 3;

const MIN_SOA_STRIDE: usize = 2;
const MAX_SOA_STRIDE: usize = 64;

/// Default maximum uncompressed chunk size (64 KiB) per section entry.
pub const DEFAULT_CHUNK_SIZE: usize = 64 * 1024;

/// Fixed `BPACKZ` header size in bytes.
const BPACKZ_HEADER_BYTES: usize = 64;

/// Fixed compressed section table entry size in bytes.
const ENTRY_BYTES: usize = 40;

/// Maximum permitted decompressed `.bpack` size (512 MiB) for zip-bomb protection.
pub const MAX_DECOMPRESSED_BPACK_BYTES: usize = 512 * 1024 * 1024;

/// Maximum permitted compressed `BPACKZ` wire container size (528 MiB: 512 MiB + 16 MiB overhead).
pub const MAX_COMPRESSED_BPACK_BYTES: usize = MAX_DECOMPRESSED_BPACK_BYTES + 16 * 1024 * 1024;

/// Errors produced during `.bpack` compression, decompression, or auto-opening.
#[derive(Debug)]
pub enum BpackCompressError {
    /// Input does not start with a recognized `BPACK` v1/v2 or `BPACKZ` magic header.
    InvalidMagic,
    /// Unsupported `BPACKZ` wire container version.
    UnsupportedVersion(u8),
    /// Malformed or inconsistent `BPACKZ` header field.
    InvalidHeader(&'static str),
    /// Malformed, out-of-bounds, or corrupted compressed section table.
    InvalidSectionTable(&'static str),
    /// Unknown or unsupported section compression codec ID.
    UnsupportedCodec(u32),
    /// Underlying RFC 1951 Deflate decompression failed.
    DecompressFailed(DeflateError),
    /// Decompressed section byte count did not match the declared `raw_len`.
    LengthMismatch {
        tag: u32,
        expected: usize,
        actual: usize,
    },
    /// Per-section CRC-32 verification failed (fail-closed corruption detection).
    CrcMismatch {
        tag: u32,
        expected: u32,
        actual: u32,
    },
    /// Full-file CRC-32 or FNV-1a verification failed after section assembly.
    FullChecksumMismatch {
        expected_crc32: u32,
        actual_crc32: u32,
        expected_fnv1a: u64,
        actual_fnv1a: u64,
    },
    /// Declared decompressed size exceeds the configured safety limit.
    OutputLimitExceeded { requested: usize, max: usize },
    /// Underlying `.bpack` validation or open error.
    InvalidBpack(String),
    /// Filesystem I/O error.
    Io(io::Error),
}

impl fmt::Display for BpackCompressError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => write!(f, "invalid .bpack / BPACKZ magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported BPACKZ version: {v}"),
            Self::InvalidHeader(msg) => write!(f, "invalid BPACKZ header: {msg}"),
            Self::InvalidSectionTable(msg) => write!(f, "invalid BPACKZ section table: {msg}"),
            Self::UnsupportedCodec(c) => write!(f, "unsupported BPACKZ codec: {c}"),
            Self::DecompressFailed(err) => write!(f, "deflate decompression failed: {err}"),
            Self::LengthMismatch {
                tag,
                expected,
                actual,
            } => write!(
                f,
                "section {tag} length mismatch: expected {expected} bytes, got {actual}"
            ),
            Self::CrcMismatch {
                tag,
                expected,
                actual,
            } => write!(
                f,
                "section {tag} CRC-32 mismatch: expected {expected:#010x}, got {actual:#010x}"
            ),
            Self::FullChecksumMismatch {
                expected_crc32,
                actual_crc32,
                expected_fnv1a,
                actual_fnv1a,
            } => write!(
                f,
                "full .bpack checksum mismatch: crc32 expected {expected_crc32:#010x} got {actual_crc32:#010x}, fnv1a expected {expected_fnv1a:#018x} got {actual_fnv1a:#018x}"
            ),
            Self::OutputLimitExceeded { requested, max } => {
                write!(
                    f,
                    "declared decompressed size {requested} exceeds safety limit of {max} bytes"
                )
            }
            Self::InvalidBpack(msg) => write!(f, "invalid .bpack payload: {msg}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl Error for BpackCompressError {}

impl From<io::Error> for BpackCompressError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<DeflateError> for BpackCompressError {
    fn from(err: DeflateError) -> Self {
        Self::DecompressFailed(err)
    }
}

/// Per-section compression statistics in a [`BpackCompressionReport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectionCompressionStat {
    /// Original `.bpack` section tag (`0` for header+directory prefix).
    pub tag: u32,
    /// Human-readable section name.
    pub name: &'static str,
    /// Uncompressed section byte length.
    pub raw_bytes: usize,
    /// Compressed payload byte length across all chunks of this section.
    pub compressed_bytes: usize,
    /// Number of compressed table entries (chunks) covering this section.
    pub chunk_count: usize,
    /// Number of chunks stored with `CODEC_DEFLATE_FIXED`.
    pub deflate_chunks: usize,
    /// Number of chunks stored with `CODEC_RAW`.
    pub raw_chunks: usize,
}

impl SectionCompressionStat {
    /// Returns `compressed_bytes / raw_bytes` (or `1.0` if `raw_bytes == 0`).
    #[must_use]
    pub fn ratio(&self) -> f64 {
        if self.raw_bytes == 0 {
            1.0
        } else {
            self.compressed_bytes as f64 / self.raw_bytes as f64
        }
    }

    /// Returns space savings percentage `(1.0 - ratio) * 100.0`.
    #[must_use]
    pub fn savings_pct(&self) -> f64 {
        (1.0 - self.ratio()) * 100.0
    }
}

/// Summary compression report with per-section raw/compressed byte breakdown and overall ratio.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BpackCompressionReport {
    /// Total uncompressed `.bpack` file length in bytes.
    pub raw_total_bytes: usize,
    /// Total compressed `BPACKZ` wire container length in bytes (header + table + payloads).
    pub compressed_total_bytes: usize,
    /// Header + compressed section table overhead in bytes.
    pub container_overhead_bytes: usize,
    /// Per-section raw vs. compressed byte breakdown, ordered by section tag.
    pub sections: Vec<SectionCompressionStat>,
}

impl BpackCompressionReport {
    /// Returns `compressed_total_bytes / raw_total_bytes` (or `1.0` if `raw_total_bytes == 0`).
    #[must_use]
    pub fn overall_ratio(&self) -> f64 {
        if self.raw_total_bytes == 0 {
            1.0
        } else {
            self.compressed_total_bytes as f64 / self.raw_total_bytes as f64
        }
    }

    /// Returns overall space savings percentage `(1.0 - overall_ratio) * 100.0`.
    #[must_use]
    pub fn space_savings_pct(&self) -> f64 {
        (1.0 - self.overall_ratio()) * 100.0
    }

    /// Returns `true` if `tag` is present in this `BPACKZ` report's section table.
    #[must_use]
    pub fn has_section_tag(&self, tag: u32) -> bool {
        self.sections.iter().any(|s| s.tag == tag)
    }

    /// Returns per-section statistics for all Phase 21 Infinite Context extension tags (`21..=24`)
    /// present in this `BPACKZ` container, ordered by ascending tag.
    #[must_use]
    pub fn infinite_section_stats(&self) -> Vec<&SectionCompressionStat> {
        self.sections
            .iter()
            .filter(|s| is_infinite_section_tag(s.tag))
            .collect()
    }
}

/// Human-readable label for a `.bpack` section tag.
#[must_use]
pub fn section_tag_name(tag: u32) -> &'static str {
    match tag {
        TAG_HEADER_AND_DIR => "HEADER_DIR",
        1 => "FACT_META",
        2 => "TOKEN_ARENA",
        3 => "TOKEN_DICT",
        4 => "TOKEN_POSTINGS",
        5 => "WORD_DICT",
        6 => "WORD_POSTINGS",
        7 => "ENTITY_DICT",
        8 => "ENTITY_POSTINGS",
        9 => "ALIAS_CSR",
        10 => "RELATION_CSR",
        11 => "STRING_POOL",
        12 => "FACET_TABLE",
        13 => "PHONETIC_INDEX",
        14 => "SHARD_BLOOM",
        15 => "SPAN_SCOPE",
        16 => "PPMI_CSR",
        17 => "CONCEPT_CSR",
        18 => "CONSTRAINT_ATOMS",
        19 => "EXT_SPAN_LEN",
        TAG_COMPRESSED_SECTION_TABLE => "COMPRESSED_SECTION_TABLE",
        TAG_SUMMARY_DAG => "SUMMARY_DAG",
        TAG_BITEMPORAL_EPOCH => "BITEMPORAL_EPOCH",
        TAG_POLAR_QJL_INDEX => "POLAR_QJL_INDEX",
        TAG_SUFFIX_AUTOMATON => "SUFFIX_AUTOMATON",
        TAG_GAP_RAW => "NONZERO_GAP",
        _ => "UNKNOWN_SECTION",
    }
}

/// Returns `true` if `bytes` begins with the `BPACKZ\x00\x01\x00` wire envelope magic.
#[must_use]
pub fn is_compressed_bpack(bytes: &[u8]) -> bool {
    bytes.len() >= BPACKZ_MAGIC.len() && bytes[..BPACKZ_MAGIC.len()] == BPACKZ_MAGIC
}

#[derive(Debug, Clone, Copy)]
struct CompressedEntry {
    tag: u32,
    codec: u32,
    raw_offset: u64,
    raw_len: u64,
    comp_offset: u64,
    comp_len: u32,
    raw_crc32: u32,
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

/// Computes the header + entry-table CRC-32 (excluding header bytes `44..48`).
fn compute_header_table_crc32(buf: &[u8], table_end: usize) -> Result<u32, BpackCompressError> {
    let needed = table_end.saturating_sub(4);
    let mut combined = Vec::new();
    combined.try_reserve_exact(needed).map_err(|_| {
        BpackCompressError::OutputLimitExceeded {
            requested: needed,
            max: MAX_COMPRESSED_BPACK_BYTES,
        }
    })?;
    combined.extend_from_slice(&buf[0..44]);
    combined.extend_from_slice(&buf[48..table_end]);
    Ok(crc32(&combined))
}

#[inline]
fn validate_raw_bpack_size(len: usize) -> Result<(), BpackCompressError> {
    if len > MAX_DECOMPRESSED_BPACK_BYTES {
        return Err(BpackCompressError::OutputLimitExceeded {
            requested: len,
            max: MAX_DECOMPRESSED_BPACK_BYTES,
        });
    }
    Ok(())
}

/// Compresses raw `.bpack` v1/v2 bytes into the deterministic `BPACKZ\x00\x01\x00` wire format.
///
/// The input is first validated as a well-formed `.bpack` image. Each section (and the
/// header+directory prefix) is split into deterministic 64 KiB chunks and compressed using
/// RFC 1951 Fixed-Huffman LZ77 (falling back to raw storage if a chunk does not shrink).
pub fn compress_bpack_bytes(raw_bpack: &[u8]) -> Result<Vec<u8>, BpackCompressError> {
    validate_raw_bpack_size(raw_bpack.len())?;
    let (bytes, _report) = compress_bpack_bytes_with_report(raw_bpack)?;
    Ok(bytes)
}

/// Alias for [`compress_bpack_bytes`]: deterministically compresses `.bpack` v1/v2 bytes
/// (including Phase 21 Infinite Context extension sections `Tag 21..=24`) into `BPACKZ`.
#[inline]
pub fn compress_bpack(raw_bpack: &[u8]) -> Result<Vec<u8>, BpackCompressError> {
    compress_bpack_bytes(raw_bpack)
}

/// Compresses raw `.bpack` v1/v2 bytes and returns both the `BPACKZ` wire bytes and a
/// detailed per-section [`BpackCompressionReport`].
pub fn compress_bpack_bytes_with_report(
    raw_bpack: &[u8],
) -> Result<(Vec<u8>, BpackCompressionReport), BpackCompressError> {
    // Enforce the exact same decompressed size limit before cloning or validating raw_bpack.
    validate_raw_bpack_size(raw_bpack.len())?;

    // Validate input .bpack fail-closed using the canonical reader plus full Tag 21..=24 CRC-32 checks.
    let parsed = Bpack::from_bytes(raw_bpack.to_vec())
        .and_then(|pack| {
            pack.verify_infinite_sections()?;
            Ok(pack)
        })
        .map_err(|e| BpackCompressError::InvalidBpack(e.to_string()))?;

    let num_sections = parsed.header().num_sections as usize;
    let dir_end = 64usize
        .checked_add(
            num_sections
                .checked_mul(24)
                .ok_or(BpackCompressError::InvalidSectionTable(
                    "source section directory overflow",
                ))?,
        )
        .ok_or(BpackCompressError::InvalidSectionTable(
            "source section directory overflow",
        ))?;
    if dir_end > raw_bpack.len() {
        return Err(BpackCompressError::InvalidSectionTable(
            "source section directory exceeds input length",
        ));
    }

    // Extract section spans from the raw .bpack directory in deterministic offset order.
    let mut spans: Vec<(u32, usize, usize)> = Vec::with_capacity(num_sections + 1);
    spans.push((TAG_HEADER_AND_DIR, 0, dir_end));

    let mut dir_spans: Vec<(u32, usize, usize)> = Vec::with_capacity(num_sections);
    for i in 0..num_sections {
        let base = 64 + i * 24;
        let tag = read_u32_le(raw_bpack, base);
        let off = usize::try_from(read_u64_le(raw_bpack, base + 8))
            .map_err(|_| BpackCompressError::InvalidSectionTable("section offset overflow"))?;
        let len = usize::try_from(read_u64_le(raw_bpack, base + 16))
            .map_err(|_| BpackCompressError::InvalidSectionTable("section length overflow"))?;
        if off.checked_add(len).is_none_or(|end| end > raw_bpack.len()) {
            return Err(BpackCompressError::InvalidSectionTable(
                "section exceeds input bounds",
            ));
        }
        dir_spans.push((tag, off, len));
    }
    dir_spans.sort_unstable_by_key(|&(tag, off, len)| (off, len, tag));
    let mut covered = dir_end;
    for &(_, off, len) in dir_spans.iter().filter(|&&(_, _, len)| len > 0) {
        if off < covered {
            return Err(BpackCompressError::InvalidSectionTable("sections overlap"));
        }
        covered = off + len;
    }

    // Cover any non-zero inter-section or trailing bytes so decompression is always bit-exact.
    let mut cursor = dir_end;
    for &(tag, off, len) in &dir_spans {
        if off > cursor && raw_bpack[cursor..off].iter().any(|&b| b != 0) {
            spans.push((TAG_GAP_RAW, cursor, off - cursor));
        }
        if len > 0 {
            spans.push((tag, off, len));
        }
        cursor = cursor.max(off + len);
    }
    if cursor < raw_bpack.len() && raw_bpack[cursor..].iter().any(|&b| b != 0) {
        spans.push((TAG_GAP_RAW, cursor, raw_bpack.len() - cursor));
    }

    // Compress each span in deterministic 64 KiB chunks.
    let mut entries: Vec<CompressedEntry> = Vec::new();
    let mut payloads: Vec<Vec<u8>> = Vec::new();
    let mut stat_map: BTreeMap<u32, SectionCompressionStat> = BTreeMap::new();

    for (tag, span_off, span_len) in spans {
        let mut local_off = 0usize;
        while local_off < span_len {
            let chunk_len = (span_len - local_off).min(DEFAULT_CHUNK_SIZE);
            let raw_offset = span_off + local_off;
            let chunk = &raw_bpack[raw_offset..raw_offset + chunk_len];
            let chunk_crc = crc32(chunk);

            let (codec, payload) = compress_chunk_best(tag, chunk);

            let comp_len = u32::try_from(payload.len()).map_err(|_| {
                BpackCompressError::InvalidSectionTable("compressed chunk exceeds u32")
            })?;

            let stat = stat_map.entry(tag).or_insert_with(|| SectionCompressionStat {
                tag,
                name: section_tag_name(tag),
                raw_bytes: 0,
                compressed_bytes: 0,
                chunk_count: 0,
                deflate_chunks: 0,
                raw_chunks: 0,
            });
            stat.raw_bytes += chunk_len;
            stat.compressed_bytes += payload.len();
            stat.chunk_count += 1;
            if codec == CODEC_RAW {
                stat.raw_chunks += 1;
            } else {
                stat.deflate_chunks += 1;
            }

            entries.push(CompressedEntry {
                tag,
                codec,
                raw_offset: raw_offset as u64,
                raw_len: chunk_len as u64,
                comp_offset: 0, // filled once table size is finalized
                comp_len,
                raw_crc32: chunk_crc,
            });
            payloads.push(payload);
            local_off += chunk_len;
        }
    }

    let entry_count = u32::try_from(entries.len())
        .map_err(|_| BpackCompressError::InvalidSectionTable("too many compressed entries"))?;
    let table_len = entries
        .len()
        .checked_mul(ENTRY_BYTES)
        .ok_or(BpackCompressError::InvalidSectionTable(
            "section table size overflow",
        ))?;
    let table_end = BPACKZ_HEADER_BYTES
        .checked_add(table_len)
        .ok_or(BpackCompressError::InvalidSectionTable(
            "section table end overflow",
        ))?;

    let mut payload_offset = table_end as u64;
    for (entry, payload) in entries.iter_mut().zip(payloads.iter()) {
        entry.comp_offset = payload_offset;
        payload_offset = payload_offset
            .checked_add(payload.len() as u64)
            .ok_or(BpackCompressError::InvalidSectionTable(
                "payload offset overflow",
            ))?;
    }

    let total_comp_len = usize::try_from(payload_offset)
        .map_err(|_| BpackCompressError::InvalidSectionTable("output size overflow"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(total_comp_len).map_err(|_| {
        BpackCompressError::OutputLimitExceeded {
            requested: total_comp_len,
            max: MAX_COMPRESSED_BPACK_BYTES,
        }
    })?;

    // Reserve header + entry table.
    out.resize(table_end, 0u8);

    // Populate header (with header_table_crc32 = 0 initially).
    out[0..9].copy_from_slice(&BPACKZ_MAGIC);
    out[9] = BPACKZ_VERSION;
    out[10..12].copy_from_slice(&0u16.to_le_bytes());
    out[12..16].copy_from_slice(&BPACK_FLAG_COMPRESSED_SECTIONS.to_le_bytes());
    out[16..24].copy_from_slice(&(raw_bpack.len() as u64).to_le_bytes());
    out[24..28].copy_from_slice(&entry_count.to_le_bytes());
    out[28..32].copy_from_slice(&TAG_COMPRESSED_SECTION_TABLE.to_le_bytes());
    out[32..40].copy_from_slice(&(BPACKZ_HEADER_BYTES as u64).to_le_bytes());
    out[40..44].copy_from_slice(&crc32(raw_bpack).to_le_bytes());
    out[44..48].copy_from_slice(&0u32.to_le_bytes());
    out[48..56].copy_from_slice(&fnv1a(raw_bpack).to_le_bytes());
    out[56..64].copy_from_slice(&0u64.to_le_bytes());

    // Populate compressed section table.
    for (i, e) in entries.iter().enumerate() {
        let base = BPACKZ_HEADER_BYTES + i * ENTRY_BYTES;
        out[base..base + 4].copy_from_slice(&e.tag.to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&e.codec.to_le_bytes());
        out[base + 8..base + 16].copy_from_slice(&e.raw_offset.to_le_bytes());
        out[base + 16..base + 24].copy_from_slice(&e.raw_len.to_le_bytes());
        out[base + 24..base + 32].copy_from_slice(&e.comp_offset.to_le_bytes());
        out[base + 32..base + 36].copy_from_slice(&e.comp_len.to_le_bytes());
        out[base + 36..base + 40].copy_from_slice(&e.raw_crc32.to_le_bytes());
    }

    // Append compressed payloads.
    for payload in payloads {
        out.extend_from_slice(&payload);
    }

    // Write compressed payload CRC-32 and header+table CRC-32.
    let payload_crc = crc32(&out[table_end..]);
    out[56..60].copy_from_slice(&payload_crc.to_le_bytes());
    out[60..64].copy_from_slice(&0u32.to_le_bytes());
    let hdr_tbl_crc = compute_header_table_crc32(&out, table_end)?;
    out[44..48].copy_from_slice(&hdr_tbl_crc.to_le_bytes());

    let report = BpackCompressionReport {
        raw_total_bytes: raw_bpack.len(),
        compressed_total_bytes: out.len(),
        container_overhead_bytes: table_end,
        sections: stat_map.into_values().collect(),
    };
    Ok((out, report))
}

/// Parses and validates a `BPACKZ` header and compressed section table.
struct ParsedBpackzHeader {
    total_raw_len: usize,
    table_end: usize,
    full_raw_crc32: u32,
    full_raw_fnv1a: u64,
    payload_crc32: u32,
    entries: Vec<CompressedEntry>,
}

fn parse_bpackz_header_and_table(
    input: &[u8],
) -> Result<ParsedBpackzHeader, BpackCompressError> {
    if input.len() > MAX_COMPRESSED_BPACK_BYTES {
        return Err(BpackCompressError::OutputLimitExceeded {
            requested: input.len(),
            max: MAX_COMPRESSED_BPACK_BYTES,
        });
    }
    if input.len() < BPACKZ_HEADER_BYTES {
        return Err(BpackCompressError::InvalidHeader(
            "input smaller than 64-byte BPACKZ header",
        ));
    }
    if input[0..9] != BPACKZ_MAGIC {
        return Err(BpackCompressError::InvalidMagic);
    }
    let version = input[9];
    if version != BPACKZ_VERSION {
        return Err(BpackCompressError::UnsupportedVersion(version));
    }
    if read_u16_le(input, 10) != 0 || read_u32_le(input, 60) != 0 {
        return Err(BpackCompressError::InvalidHeader(
            "non-zero reserved header bytes",
        ));
    }
    let flags = read_u32_le(input, 12);
    if flags != BPACK_FLAG_COMPRESSED_SECTIONS {
        return Err(BpackCompressError::InvalidHeader(
            "unexpected BPACKZ header flags",
        ));
    }
    let total_raw_len = usize::try_from(read_u64_le(input, 16))
        .map_err(|_| BpackCompressError::InvalidHeader("total_raw_len overflow"))?;
    if total_raw_len < 64 {
        return Err(BpackCompressError::InvalidHeader(
            "total_raw_len smaller than 64-byte .bpack header",
        ));
    }
    if total_raw_len > MAX_DECOMPRESSED_BPACK_BYTES {
        return Err(BpackCompressError::OutputLimitExceeded {
            requested: total_raw_len,
            max: MAX_DECOMPRESSED_BPACK_BYTES,
        });
    }

    let entry_count = read_u32_le(input, 24) as usize;
    let table_tag = read_u32_le(input, 28);
    if table_tag != TAG_COMPRESSED_SECTION_TABLE {
        return Err(BpackCompressError::InvalidHeader(
            "unexpected compressed section table tag",
        ));
    }
    let table_offset = usize::try_from(read_u64_le(input, 32))
        .map_err(|_| BpackCompressError::InvalidHeader("table_offset overflow"))?;
    if table_offset != BPACKZ_HEADER_BYTES {
        return Err(BpackCompressError::InvalidHeader(
            "table_offset must equal 64",
        ));
    }

    let table_len = entry_count
        .checked_mul(ENTRY_BYTES)
        .ok_or(BpackCompressError::InvalidSectionTable(
            "entry table size overflow",
        ))?;
    let table_end = table_offset
        .checked_add(table_len)
        .ok_or(BpackCompressError::InvalidSectionTable(
            "entry table end overflow",
        ))?;
    if table_end > input.len() {
        return Err(BpackCompressError::InvalidSectionTable(
            "truncated compressed section table",
        ));
    }

    let expected_hdr_tbl_crc = read_u32_le(input, 44);
    let actual_hdr_tbl_crc = compute_header_table_crc32(input, table_end)?;
    if expected_hdr_tbl_crc != actual_hdr_tbl_crc {
        return Err(BpackCompressError::CrcMismatch {
            tag: TAG_COMPRESSED_SECTION_TABLE,
            expected: expected_hdr_tbl_crc,
            actual: actual_hdr_tbl_crc,
        });
    }

    let full_raw_crc32 = read_u32_le(input, 40);
    let full_raw_fnv1a = read_u64_le(input, 48);
    let payload_crc32 = read_u32_le(input, 56);

    let mut entries = Vec::new();
    entries.try_reserve_exact(entry_count).map_err(|_| {
        BpackCompressError::OutputLimitExceeded {
            requested: entry_count.saturating_mul(std::mem::size_of::<CompressedEntry>()),
            max: MAX_COMPRESSED_BPACK_BYTES,
        }
    })?;
    let mut raw_spans: Vec<(u64, u64)> = Vec::new();
    raw_spans.try_reserve_exact(entry_count).map_err(|_| {
        BpackCompressError::OutputLimitExceeded {
            requested: entry_count.saturating_mul(std::mem::size_of::<(u64, u64)>()),
            max: MAX_COMPRESSED_BPACK_BYTES,
        }
    })?;

    let mut expected_comp_off = table_end as u64;
    let mut total_decompressed_bytes = 0u64;
    for i in 0..entry_count {
        let base = table_offset + i * ENTRY_BYTES;
        let entry = CompressedEntry {
            tag: read_u32_le(input, base),
            codec: read_u32_le(input, base + 4),
            raw_offset: read_u64_le(input, base + 8),
            raw_len: read_u64_le(input, base + 16),
            comp_offset: read_u64_le(input, base + 24),
            comp_len: read_u32_le(input, base + 32),
            raw_crc32: read_u32_le(input, base + 36),
        };
        if !matches!(
            entry.codec,
            CODEC_RAW
                | CODEC_DEFLATE_FIXED
                | CODEC_SOA_TRANSPOSE_DEFLATE
                | CODEC_SOA_DELTA_DEFLATE
        ) {
            return Err(BpackCompressError::UnsupportedCodec(entry.codec));
        }
        if entry.raw_len == 0 {
            return Err(BpackCompressError::InvalidSectionTable(
                "zero-length raw section entry",
            ));
        }
        if entry.comp_offset != expected_comp_off {
            return Err(BpackCompressError::InvalidSectionTable(
                "non-contiguous compressed payload offset",
            ));
        }
        let comp_end = entry
            .comp_offset
            .checked_add(u64::from(entry.comp_len))
            .ok_or(BpackCompressError::InvalidSectionTable(
                "compressed payload end overflow",
            ))?;
        if comp_end > input.len() as u64 {
            return Err(BpackCompressError::InvalidSectionTable(
                "compressed payload exceeds input bounds",
            ));
        }
        let raw_end = entry
            .raw_offset
            .checked_add(entry.raw_len)
            .ok_or(BpackCompressError::InvalidSectionTable(
                "raw section end overflow",
            ))?;
        if raw_end > total_raw_len as u64 {
            return Err(BpackCompressError::InvalidSectionTable(
                "raw section exceeds declared total_raw_len",
            ));
        }
        total_decompressed_bytes = total_decompressed_bytes
            .checked_add(entry.raw_len)
            .ok_or(BpackCompressError::InvalidSectionTable(
                "cumulative decompressed size overflow",
            ))?;
        if total_decompressed_bytes > MAX_DECOMPRESSED_BPACK_BYTES as u64 {
            return Err(BpackCompressError::OutputLimitExceeded {
                requested: usize::try_from(total_decompressed_bytes).unwrap_or(usize::MAX),
                max: MAX_DECOMPRESSED_BPACK_BYTES,
            });
        }
        raw_spans.push((entry.raw_offset, raw_end));
        expected_comp_off = comp_end;
        entries.push(entry);
    }

    if expected_comp_off != input.len() as u64 {
        return Err(BpackCompressError::InvalidSectionTable(
            "unexpected trailing bytes after compressed payload",
        ));
    }

    // Fail-closed: all destination ranges [raw_offset, raw_offset + raw_len) must be strictly
    // non-overlapping to prevent cumulative CPU/inflation DoS across overlapping spans.
    raw_spans.sort_unstable_by_key(|&(start, end)| (start, end));
    for pair in raw_spans.windows(2) {
        let (_prev_start, prev_end) = pair[0];
        let (cur_start, _cur_end) = pair[1];
        if prev_end > cur_start {
            return Err(BpackCompressError::InvalidSectionTable(
                "overlapping raw section destination ranges",
            ));
        }
    }
    if total_decompressed_bytes > total_raw_len as u64 {
        return Err(BpackCompressError::OutputLimitExceeded {
            requested: usize::try_from(total_decompressed_bytes).unwrap_or(usize::MAX),
            max: total_raw_len,
        });
    }

    Ok(ParsedBpackzHeader {
        total_raw_len,
        table_end,
        full_raw_crc32,
        full_raw_fnv1a,
        payload_crc32,
        entries,
    })
}

/// Inspects a `BPACKZ` wire container and returns its [`BpackCompressionReport`]
/// without decompressing the section payloads.
pub fn inspect_bpackz_report(input: &[u8]) -> Result<BpackCompressionReport, BpackCompressError> {
    let parsed = parse_bpackz_header_and_table(input)?;
    let mut stat_map: BTreeMap<u32, SectionCompressionStat> = BTreeMap::new();
    for e in &parsed.entries {
        let stat = stat_map.entry(e.tag).or_insert_with(|| SectionCompressionStat {
            tag: e.tag,
            name: section_tag_name(e.tag),
            raw_bytes: 0,
            compressed_bytes: 0,
            chunk_count: 0,
            deflate_chunks: 0,
            raw_chunks: 0,
        });
        stat.raw_bytes += e.raw_len as usize;
        stat.compressed_bytes += e.comp_len as usize;
        stat.chunk_count += 1;
        if e.codec == CODEC_RAW {
            stat.raw_chunks += 1;
        } else {
            stat.deflate_chunks += 1;
        }
    }
    Ok(BpackCompressionReport {
        raw_total_bytes: parsed.total_raw_len,
        compressed_total_bytes: input.len(),
        container_overhead_bytes: parsed.table_end,
        sections: stat_map.into_values().collect(),
    })
}

/// Inspects a `BPACKZ` wire container without inflating payloads and returns the sorted unique
/// Phase 21 Infinite Context extension tags (`21..=24`) present in its section table.
pub fn inspect_bpackz_infinite_tags(input: &[u8]) -> Result<Vec<u32>, BpackCompressError> {
    let parsed = parse_bpackz_header_and_table(input)?;
    let mut tags: Vec<u32> = parsed
        .entries
        .iter()
        .map(|e| e.tag)
        .filter(|&t| is_infinite_section_tag(t))
        .collect();
    tags.sort_unstable();
    tags.dedup();
    Ok(tags)
}

fn decompress_bpack_to_validated_pack(input: &[u8]) -> Result<Bpack, BpackCompressError> {
    if input.len() >= 8 && (input[0..8] == BPACK_MAGIC || input[0..8] == BPACK_MAGIC_V1) {
        validate_raw_bpack_size(input.len())?;
        // Backward-compatible validated pass-through for uncompressed .bpack v1/v2.
        let mut copy = Vec::new();
        copy.try_reserve_exact(input.len()).map_err(|_| {
            BpackCompressError::OutputLimitExceeded {
                requested: input.len(),
                max: MAX_DECOMPRESSED_BPACK_BYTES,
            }
        })?;
        copy.extend_from_slice(input);
        let pack = Bpack::from_bytes(copy)
            .map_err(|e| BpackCompressError::InvalidBpack(e.to_string()))?;
        pack.verify_infinite_sections()
            .map_err(|e| BpackCompressError::InvalidBpack(e.to_string()))?;
        return Ok(pack);
    }

    if !is_compressed_bpack(input) {
        return Err(BpackCompressError::InvalidMagic);
    }

    let parsed = parse_bpackz_header_and_table(input)?;
    let actual_payload_crc = crc32(&input[parsed.table_end..]);
    if actual_payload_crc != parsed.payload_crc32 {
        return Err(BpackCompressError::CrcMismatch {
            tag: TAG_COMPRESSED_SECTION_TABLE,
            expected: parsed.payload_crc32,
            actual: actual_payload_crc,
        });
    }
    let mut out = Vec::new();
    out.try_reserve_exact(parsed.total_raw_len).map_err(|_| {
        BpackCompressError::OutputLimitExceeded {
            requested: parsed.total_raw_len,
            max: MAX_DECOMPRESSED_BPACK_BYTES,
        }
    })?;
    out.resize(parsed.total_raw_len, 0u8);

    for entry in &parsed.entries {
        let comp_start = entry.comp_offset as usize;
        let comp_end = comp_start + entry.comp_len as usize;
        let comp_slice = &input[comp_start..comp_end];
        let raw_start = entry.raw_offset as usize;
        let raw_len = entry.raw_len as usize;

        match entry.codec {
            CODEC_RAW => {
                if comp_slice.len() != raw_len {
                    return Err(BpackCompressError::LengthMismatch {
                        tag: entry.tag,
                        expected: raw_len,
                        actual: comp_slice.len(),
                    });
                }
                let actual_crc = crc32(comp_slice);
                if actual_crc != entry.raw_crc32 {
                    return Err(BpackCompressError::CrcMismatch {
                        tag: entry.tag,
                        expected: entry.raw_crc32,
                        actual: actual_crc,
                    });
                }
                out[raw_start..raw_start + raw_len].copy_from_slice(comp_slice);
            }
            CODEC_DEFLATE_FIXED => {
                let decoded = inflate_raw(comp_slice, raw_len)?;
                if decoded.len() != raw_len {
                    return Err(BpackCompressError::LengthMismatch {
                        tag: entry.tag,
                        expected: raw_len,
                        actual: decoded.len(),
                    });
                }
                let actual_crc = crc32(&decoded);
                if actual_crc != entry.raw_crc32 {
                    return Err(BpackCompressError::CrcMismatch {
                        tag: entry.tag,
                        expected: entry.raw_crc32,
                        actual: actual_crc,
                    });
                }
                out[raw_start..raw_start + raw_len].copy_from_slice(&decoded);
            }
            CODEC_SOA_TRANSPOSE_DEFLATE | CODEC_SOA_DELTA_DEFLATE => {
                if comp_slice.is_empty() {
                    return Err(BpackCompressError::InvalidSectionTable(
                        "empty SoA compressed section payload",
                    ));
                }
                let stride = usize::from(comp_slice[0]);
                if !(MIN_SOA_STRIDE..=MAX_SOA_STRIDE).contains(&stride) {
                    return Err(BpackCompressError::InvalidSectionTable(
                        "invalid SoA transpose stride (must be 2..=64)",
                    ));
                }
                let transposed = inflate_raw(&comp_slice[1..], raw_len)?;
                if transposed.len() != raw_len {
                    return Err(BpackCompressError::LengthMismatch {
                        tag: entry.tag,
                        expected: raw_len,
                        actual: transposed.len(),
                    });
                }
                let restored = if entry.codec == CODEC_SOA_TRANSPOSE_DEFLATE {
                    soa_untranspose(&transposed, stride)?
                } else {
                    soa_untranspose_delta(&transposed, stride)?
                };
                let actual_crc = crc32(&restored);
                if actual_crc != entry.raw_crc32 {
                    return Err(BpackCompressError::CrcMismatch {
                        tag: entry.tag,
                        expected: entry.raw_crc32,
                        actual: actual_crc,
                    });
                }
                out[raw_start..raw_start + raw_len].copy_from_slice(&restored);
            }
            other => return Err(BpackCompressError::UnsupportedCodec(other)),
        }
    }

    let actual_full_crc = crc32(&out);
    let actual_full_fnv = fnv1a(&out);
    if actual_full_crc != parsed.full_raw_crc32 || actual_full_fnv != parsed.full_raw_fnv1a {
        return Err(BpackCompressError::FullChecksumMismatch {
            expected_crc32: parsed.full_raw_crc32,
            actual_crc32: actual_full_crc,
            expected_fnv1a: parsed.full_raw_fnv1a,
            actual_fnv1a: actual_full_fnv,
        });
    }

    // Fail-closed validation of the reassembled `.bpack` directory, checksums, and full
    // Phase 21 `Tag 21..=24` `InfiniteSectionHeader` + payload CRC-32 envelopes.
    let pack = Bpack::from_bytes(out)
        .map_err(|e| BpackCompressError::InvalidBpack(e.to_string()))?;
    pack.verify_infinite_sections()
        .map_err(|e| BpackCompressError::InvalidBpack(e.to_string()))?;
    Ok(pack)
}

/// Decompresses a `BPACKZ\x00\x01\x00` container back into exact original `.bpack` bytes,
/// or validates and returns a pass-through copy for legacy `BPACK\0\x01\0` / `BPACK\0\x02\0`.
///
/// Fails closed on any header, table, codec, length, per-section CRC-32, full-file checksum,
/// or `Tag 21..=24` section envelope mismatch.
pub fn decompress_bpack_bytes(input: &[u8]) -> Result<Vec<u8>, BpackCompressError> {
    Ok(decompress_bpack_to_validated_pack(input)?.into_owned_bytes())
}

/// Alias for [`decompress_bpack_bytes`]: decompresses and validates a `BPACKZ` container
/// (or validates an uncompressed `.bpack` v1/v2 pass-through) bit-for-bit.
#[inline]
pub fn decompress_bpack(input: &[u8]) -> Result<Vec<u8>, BpackCompressError> {
    decompress_bpack_bytes(input)
}

/// Transparently opens either an uncompressed `.bpack` (v1/v2) or a compressed `BPACKZ`
/// file from disk into a ready-to-query [`Bpack`].
///
/// Uncompressed `.bpack` files continue to use zero-copy `mmap` via [`Bpack::open`];
/// compressed `BPACKZ` files are verified, decompressed in memory, and validated via
/// [`Bpack::from_bytes`].
/// Reads up to `buf.len()` bytes from `reader`, retrying on `EINTR` until filled or EOF.
fn read_up_to<R: Read>(reader: &mut R, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

pub fn open_bpack_auto(path: &Path) -> Result<Bpack, BpackCompressError> {
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();

    // Read ONLY the first 8 bytes before reading the rest of the file.
    let mut magic8 = [0u8; 8];
    if read_up_to(&mut file, &mut magic8)? < 8 {
        return Err(BpackCompressError::InvalidMagic);
    }

    // Legacy uncompressed BPACK v1/v2: delegate directly to Bpack::open without double-buffering.
    if magic8 == BPACK_MAGIC || magic8 == BPACK_MAGIC_V1 {
        return Bpack::open(path).map_err(|e| BpackCompressError::InvalidBpack(e.to_string()));
    }

    // Check 9-byte BPACKZ magic prefix; fail immediately on any unknown magic.
    if magic8 != BPACKZ_MAGIC[..8] {
        return Err(BpackCompressError::InvalidMagic);
    }
    let mut magic9 = [0u8; 1];
    if read_up_to(&mut file, &mut magic9)? != 1 || magic9[0] != BPACKZ_MAGIC[8] {
        return Err(BpackCompressError::InvalidMagic);
    }

    // Fail-closed BEFORE reading or allocating if file size exceeds MAX_COMPRESSED_BPACK_BYTES.
    if file_len > MAX_COMPRESSED_BPACK_BYTES as u64 {
        return Err(BpackCompressError::OutputLimitExceeded {
            requested: usize::try_from(file_len).unwrap_or(usize::MAX),
            max: MAX_COMPRESSED_BPACK_BYTES,
        });
    }

    let initial_cap = usize::try_from(file_len)
        .unwrap_or(MAX_COMPRESSED_BPACK_BYTES)
        .clamp(BPACKZ_MAGIC.len(), MAX_COMPRESSED_BPACK_BYTES);
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(initial_cap).map_err(|_| {
        BpackCompressError::OutputLimitExceeded {
            requested: initial_cap,
            max: MAX_COMPRESSED_BPACK_BYTES,
        }
    })?;
    bytes.extend_from_slice(&BPACKZ_MAGIC);

    // Bounded read (+1 sentinel byte) guards against files growing past the limit after metadata().
    let max_remaining = (MAX_COMPRESSED_BPACK_BYTES - BPACKZ_MAGIC.len()) as u64 + 1;
    file.take(max_remaining).read_to_end(&mut bytes)?;
    if bytes.len() > MAX_COMPRESSED_BPACK_BYTES {
        return Err(BpackCompressError::OutputLimitExceeded {
            requested: bytes.len(),
            max: MAX_COMPRESSED_BPACK_BYTES,
        });
    }

    decompress_bpack_to_validated_pack(&bytes)
}

/// Transparently loads either uncompressed `.bpack` (v1/v2) or compressed `BPACKZ`
/// from owned in-memory bytes into a [`Bpack`].
pub fn open_bpack_auto_bytes(bytes: Vec<u8>) -> Result<Bpack, BpackCompressError> {
    if is_compressed_bpack(&bytes) {
        return decompress_bpack_to_validated_pack(&bytes);
    }
    if bytes.len() >= 8 && (bytes[0..8] == BPACK_MAGIC || bytes[0..8] == BPACK_MAGIC_V1) {
        return Bpack::from_bytes(bytes)
            .map_err(|e| BpackCompressError::InvalidBpack(e.to_string()));
    }
    Err(BpackCompressError::InvalidMagic)
}

// ============================================================================
// Self-Contained Deterministic LZ77 + RFC 1951 Fixed-Huffman Deflate Encoder
// ============================================================================

/// Base lengths for RFC 1951 length symbols 257..=285.
const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

/// Extra bits for RFC 1951 length symbols 257..=285.
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

/// Base distances for RFC 1951 distance symbols 0..=29.
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

/// Extra bits for RFC 1951 distance symbols 0..=29.
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

const LZ77_WINDOW: usize = 32_768;
const LZ77_MIN_MATCH: usize = 3;
const LZ77_MAX_MATCH: usize = 258;
const LZ77_HASH_BITS: u32 = 15;
const LZ77_HASH_SIZE: usize = 1 << LZ77_HASH_BITS;
const LZ77_MAX_CHAIN: usize = 64;
const LZ77_NONE: u32 = u32::MAX;

/// LSB-first bitstream writer for RFC 1951 Deflate.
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

    /// Writes `count` bits from `value` LSB-first.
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

    /// Writes `count` bits of a canonical Huffman `code` MSB-first into the LSB-first stream.
    #[inline]
    fn write_bits_msb(&mut self, code: u16, count: u8) {
        let mut rev = 0u32;
        for i in 0..count {
            if ((code >> (count - 1 - i)) & 1) != 0 {
                rev |= 1u32 << i;
            }
        }
        self.write_bits_lsb(rev, count);
    }

    /// Emits a fixed-Huffman literal/length symbol (`0..=285`) per RFC 1951 §3.2.6.
    #[inline]
    fn write_fixed_litlen(&mut self, sym: u16) {
        match sym {
            0..=143 => self.write_bits_msb(0x0030 + sym, 8),
            144..=255 => self.write_bits_msb(0x0190 + (sym - 144), 9),
            256..=279 => self.write_bits_msb(sym - 256, 7),
            280..=287 => self.write_bits_msb(0x00C0 + (sym - 280), 8),
            _ => unreachable!("litlen symbol out of RFC 1951 range"),
        }
    }

    /// Emits a fixed-Huffman match `(length, distance)` pair.
    #[inline]
    fn write_fixed_match(&mut self, length: usize, distance: usize) {
        let (len_sym, len_extra_bits, len_extra_val) = encode_length(length);
        self.write_fixed_litlen(len_sym);
        self.write_bits_lsb(len_extra_val, len_extra_bits);

        let (dist_sym, dist_extra_bits, dist_extra_val) = encode_distance(distance);
        self.write_bits_msb(dist_sym, 5);
        self.write_bits_lsb(dist_extra_val, dist_extra_bits);
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push((self.buf & 0xFF) as u8);
        }
        self.out
    }
}

#[inline]
fn encode_length(length: usize) -> (u16, u8, u32) {
    debug_assert!((LZ77_MIN_MATCH..=LZ77_MAX_MATCH).contains(&length));
    let len_u16 = length as u16;
    if len_u16 == 258 {
        return (285, 0, 0);
    }
    // Binary/linear search over the 28 length buckets (257..=284).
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
    let sym = 257 + lo as u16;
    let extra_bits = LEN_EXTRA[lo];
    let extra_val = u32::from(len_u16 - LEN_BASE[lo]);
    (sym, extra_bits, extra_val)
}

#[inline]
fn encode_distance(distance: usize) -> (u16, u8, u32) {
    debug_assert!((1..=LZ77_WINDOW).contains(&distance));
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
    let sym = lo as u16;
    let extra_bits = DIST_EXTRA[lo];
    let extra_val = u32::from(dist_u16 - DIST_BASE[lo]);
    (sym, extra_bits, extra_val)
}

#[inline]
fn hash3(input: &[u8], pos: usize) -> usize {
    let v = (u32::from(input[pos]) << 16)
        | (u32::from(input[pos + 1]) << 8)
        | u32::from(input[pos + 2]);
    (v.wrapping_mul(0x1E35_A7BD) >> (32 - LZ77_HASH_BITS)) as usize
}

#[inline]
fn find_best_match(
    input: &[u8],
    pos: usize,
    head_entry: u32,
    prev: &[u32],
) -> (usize, usize) {
    let remaining = input.len() - pos;
    if remaining < LZ77_MIN_MATCH {
        return (0, 0);
    }
    let max_len = remaining.min(LZ77_MAX_MATCH);
    let min_pos = pos.saturating_sub(LZ77_WINDOW);

    let mut best_len = LZ77_MIN_MATCH - 1;
    let mut best_dist = 0usize;
    let mut cur = head_entry;
    let mut steps = 0usize;

    while cur != LZ77_NONE && steps < LZ77_MAX_CHAIN {
        let cand = cur as usize;
        if cand < min_pos || cand >= pos {
            break;
        }
        // Quick rejection on the byte at `best_len` and first byte.
        if input[cand + best_len] == input[pos + best_len] && input[cand] == input[pos] {
            let mut mlen = 1usize;
            while mlen < max_len && input[cand + mlen] == input[pos + mlen] {
                mlen += 1;
            }
            if mlen > best_len {
                best_len = mlen;
                best_dist = pos - cand;
                if best_len == max_len {
                    break;
                }
            }
        }
        cur = prev[cand];
        steps += 1;
    }

    if best_len >= LZ77_MIN_MATCH {
        (best_len, best_dist)
    } else {
        (0, 0)
    }
}

/// Deterministic, zero-dependency RFC 1951 raw Deflate encoder (Fixed Huffman + lazy LZ77).
///
/// The output is guaranteed to be 100% deterministic (byte-for-byte identical across runs
/// and platforms) and decodable by [`crate::ingest::media_deflate::inflate_raw`].
fn candidate_strides_for_tag(tag: u32) -> &'static [usize] {
    match tag {
        1 => &[64, 8],     // TAG_FACT_META (64B FactMetaV2)
        2 => &[3, 4],      // TAG_TOKEN_ARENA (u24 packed / u32)
        3 | 5 | 7 => &[16, 8, 4], // *_DICT
        4 | 6 | 8 => &[4, 8],     // *_POSTINGS
        9 | 10 => &[24, 8, 4],    // ALIAS_CSR / RELATION_CSR
        13 => &[4, 8],            // PHONETIC_INDEX
        15 => &[24, 16],          // SPAN_SCOPE
        19 => &[12, 4],           // EXT_SPAN_LEN
        _ => &[4, 8],
    }
}

/// Lossless byte-plane transposition (AoS -> SoA) for fixed-stride records.
/// Any trailing `src.len() % stride` bytes are appended verbatim.
pub fn soa_transpose(src: &[u8], stride: usize) -> Vec<u8> {
    if stride == 0 || src.is_empty() {
        return src.to_vec();
    }
    let rows = src.len() / stride;
    let full = rows * stride;
    let mut out = vec![0u8; src.len()];
    for col in 0..stride {
        let base = col * rows;
        for row in 0..rows {
            out[base + row] = src[row * stride + col];
        }
    }
    if full < src.len() {
        out[full..].copy_from_slice(&src[full..]);
    }
    out
}

/// Exact inverse of [`soa_transpose`].
pub fn soa_untranspose(src: &[u8], stride: usize) -> Result<Vec<u8>, BpackCompressError> {
    if !(MIN_SOA_STRIDE..=MAX_SOA_STRIDE).contains(&stride) {
        return Err(BpackCompressError::InvalidSectionTable(
            "invalid SoA transpose stride",
        ));
    }
    let rows = src.len() / stride;
    let full = rows * stride;
    let mut out = Vec::new();
    out.try_reserve_exact(src.len()).map_err(|_| {
        BpackCompressError::OutputLimitExceeded {
            requested: src.len(),
            max: MAX_DECOMPRESSED_BPACK_BYTES,
        }
    })?;
    out.resize(src.len(), 0u8);
    for col in 0..stride {
        let base = col * rows;
        for row in 0..rows {
            out[row * stride + col] = src[base + row];
        }
    }
    if full < src.len() {
        out[full..].copy_from_slice(&src[full..]);
    }
    Ok(out)
}

/// Lossless byte-plane transposition followed by per-column wrapping byte delta.
pub fn soa_transpose_delta(src: &[u8], stride: usize) -> Vec<u8> {
    if stride == 0 || src.is_empty() {
        return src.to_vec();
    }
    let rows = src.len() / stride;
    let full = rows * stride;
    let mut out = vec![0u8; src.len()];
    for col in 0..stride {
        let base = col * rows;
        let mut prev = 0u8;
        for row in 0..rows {
            let v = src[row * stride + col];
            out[base + row] = v.wrapping_sub(prev);
            prev = v;
        }
    }
    if full < src.len() {
        out[full..].copy_from_slice(&src[full..]);
    }
    out
}

/// Exact inverse of [`soa_transpose_delta`].
pub fn soa_untranspose_delta(src: &[u8], stride: usize) -> Result<Vec<u8>, BpackCompressError> {
    if !(MIN_SOA_STRIDE..=MAX_SOA_STRIDE).contains(&stride) {
        return Err(BpackCompressError::InvalidSectionTable(
            "invalid SoA transpose stride",
        ));
    }
    let rows = src.len() / stride;
    let full = rows * stride;
    let mut out = Vec::new();
    out.try_reserve_exact(src.len()).map_err(|_| {
        BpackCompressError::OutputLimitExceeded {
            requested: src.len(),
            max: MAX_DECOMPRESSED_BPACK_BYTES,
        }
    })?;
    out.resize(src.len(), 0u8);
    for col in 0..stride {
        let base = col * rows;
        let mut acc = 0u8;
        for row in 0..rows {
            acc = acc.wrapping_add(src[base + row]);
            out[row * stride + col] = acc;
        }
    }
    if full < src.len() {
        out[full..].copy_from_slice(&src[full..]);
    }
    Ok(out)
}

fn compress_chunk_best(tag: u32, chunk: &[u8]) -> (u32, Vec<u8>) {
    let mut best_codec = CODEC_RAW;
    let mut best_payload = chunk.to_vec();

    let plain = crate::ingest::media_deflate_enc::deflate_raw(chunk);
    if plain.len() < best_payload.len() {
        best_codec = CODEC_DEFLATE_FIXED;
        best_payload = plain;
    }

    for &stride in candidate_strides_for_tag(tag) {
        if chunk.len() < stride * 2 {
            continue;
        }
        let transposed = soa_transpose(chunk, stride);
        let t_def = crate::ingest::media_deflate_enc::deflate_raw(&transposed);
        if 1 + t_def.len() < best_payload.len() {
            let mut framed = Vec::with_capacity(1 + t_def.len());
            framed.push(stride as u8);
            framed.extend_from_slice(&t_def);
            best_codec = CODEC_SOA_TRANSPOSE_DEFLATE;
            best_payload = framed;
        }

        let delta = soa_transpose_delta(chunk, stride);
        let d_def = crate::ingest::media_deflate_enc::deflate_raw(&delta);
        if 1 + d_def.len() < best_payload.len() {
            let mut framed = Vec::with_capacity(1 + d_def.len());
            framed.push(stride as u8);
            framed.extend_from_slice(&d_def);
            best_codec = CODEC_SOA_DELTA_DEFLATE;
            best_payload = framed;
        }
    }

    (best_codec, best_payload)
}

#[must_use]
pub fn deflate_fixed_deterministic(input: &[u8]) -> Vec<u8> {
    let mut bw = BitWriter::with_capacity(input.len() / 2 + 16);

    // BFINAL = 1 (1 bit), BTYPE = 01 (2 bits, Fixed Huffman).
    bw.write_bits_lsb(1, 1);
    bw.write_bits_lsb(1, 2);

    if input.len() < LZ77_MIN_MATCH {
        for &b in input {
            bw.write_fixed_litlen(u16::from(b));
        }
        bw.write_fixed_litlen(256);
        return bw.finish();
    }

    let mut head = vec![LZ77_NONE; LZ77_HASH_SIZE];
    let mut prev = vec![LZ77_NONE; input.len()];

    let insert = |pos: usize, head: &mut [u32], prev: &mut [u32]| {
        if pos + 2 < input.len() {
            let h = hash3(input, pos);
            prev[pos] = head[h];
            head[h] = pos as u32;
        }
    };

    let mut pos = 0usize;
    while pos < input.len() {
        if pos + 2 >= input.len() {
            bw.write_fixed_litlen(u16::from(input[pos]));
            pos += 1;
            continue;
        }

        let h = hash3(input, pos);
        let head_entry = head[h];
        prev[pos] = head_entry;
        head[h] = pos as u32;

        let (mut best_len, mut best_dist) = find_best_match(input, pos, head_entry, &prev);

        if best_len >= LZ77_MIN_MATCH {
            // Lazy 1-byte lookahead: if pos + 1 yields a strictly better match, emit literal at pos.
            if best_len < LZ77_MAX_MATCH && pos + 3 < input.len() {
                let next_pos = pos + 1;
                let nh = hash3(input, next_pos);
                let next_head = head[nh];
                let (next_len, next_dist) = find_best_match(input, next_pos, next_head, &prev);
                if next_len > best_len + 1 {
                    bw.write_fixed_litlen(u16::from(input[pos]));
                    pos += 1;
                    prev[pos] = head[nh];
                    head[nh] = pos as u32;
                    best_len = next_len;
                    best_dist = next_dist;
                }
            }

            bw.write_fixed_match(best_len, best_dist);
            for step in 1..best_len {
                insert(pos + step, &mut head, &mut prev);
            }
            pos += best_len;
        } else {
            bw.write_fixed_litlen(u16::from(input[pos]));
            pos += 1;
        }
    }

    // End-of-block symbol (256).
    bw.write_fixed_litlen(256);
    bw.finish()
}
