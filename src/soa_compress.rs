//! Zero-external-dependency, deterministic Columnar (SoA) + Auto-Bitpacked Fact
//! Metadata & Compressed CSR Multi-Graph DAG Codec.
//!
//! Designed for Phase 18 (`.bres` / `.bpack` lossless compression):
//! - [`BitPackedU32`] / [`BitPackedU64`]: Frame-of-Reference (FoR) + minimal
//!   bit-width (`w = 0..=32` / `0..=64`) tight little-endian packing with O(1)
//!   random access.
//! - [`DeltaBitPackedU32`] / [`DeltaBitPackedU64`]: Blocked delta + bitpack
//!   codec (block size 32) for monotone columns with O(1) random access and
//!   automatic fallback to direct FoR bitpacking for non-monotone inputs.
//! - [`SoaFactMetaTable`]: Structure-of-Arrays columnar store for
//!   [`FactMetaRecord`] with O(1) random access and CRC32-verified deterministic
//!   serialization.
//! - [`CompressedCsrDag`]: Compressed CSR multi-graph / premise DAG combining
//!   delta-bitpacked row offsets, per-row zigzag-delta varint targets, and
//!   bitpacked edge flags with O(1) row lookup (`neighbors(node_id)`).

use std::fmt;

const MAGIC_BP32: &[u8; 4] = b"BP32";
const MAGIC_BP64: &[u8; 4] = b"BP64";
const MAGIC_DB32: &[u8; 4] = b"DB32";
const MAGIC_DB64: &[u8; 4] = b"DB64";
const MAGIC_BSOA: &[u8; 4] = b"BSOA";
const MAGIC_BCSR: &[u8; 4] = b"BCSR";
const FORMAT_VERSION: u8 = 1;

/// Fixed block size for [`DeltaBitPackedU32`] and [`DeltaBitPackedU64`].
/// Every block stores one base value and up to `DELTA_BLOCK_SIZE - 1` deltas,
/// bounding random-access work to at most 31 additions (O(1)).
pub const DELTA_BLOCK_SIZE: usize = 32;

/// Errors returned when decoding or constructing compressed SoA / CSR payloads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SoaError {
    InvalidMagic,
    UnsupportedVersion(u8),
    TruncatedInput { expected: usize, actual: usize },
    TrailingBytes(usize),
    ChecksumMismatch { expected: u32, actual: u32 },
    InvalidBitWidth { width: u8, max: u8 },
    InvalidMode(u8),
    InvalidVarint,
    LengthMismatch { expected: usize, actual: usize },
    ValueOutOfRange(&'static str),
    CorruptData(&'static str),
}

impl fmt::Display for SoaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => write!(f, "invalid magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported format version: {v}"),
            Self::TruncatedInput { expected, actual } => {
                write!(f, "truncated input: expected {expected} bytes, got {actual}")
            }
            Self::TrailingBytes(n) => write!(f, "unexpected {n} trailing bytes"),
            Self::ChecksumMismatch { expected, actual } => {
                write!(
                    f,
                    "CRC32 checksum mismatch: expected 0x{expected:08x}, got 0x{actual:08x}"
                )
            }
            Self::InvalidBitWidth { width, max } => {
                write!(f, "invalid bit width {width} (max {max})")
            }
            Self::InvalidMode(m) => write!(f, "invalid encoding mode: {m}"),
            Self::InvalidVarint => write!(f, "invalid or truncated varint"),
            Self::LengthMismatch { expected, actual } => {
                write!(f, "column length mismatch: expected {expected}, got {actual}")
            }
            Self::ValueOutOfRange(field) => write!(f, "value out of range for {field}"),
            Self::CorruptData(msg) => write!(f, "corrupt data: {msg}"),
        }
    }
}

impl std::error::Error for SoaError {}

/// Standard IEEE 802.3 CRC32 (`0xEDB88320` reflected polynomial), zero deps.
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Read cursor over a byte slice that fails closed on truncation.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], SoaError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(SoaError::CorruptData("cursor offset overflow"))?;
        if end > self.data.len() {
            return Err(SoaError::TruncatedInput {
                expected: n,
                actual: self.remaining(),
            });
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, SoaError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u32_le(&mut self) -> Result<u32, SoaError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64_le(&mut self) -> Result<u64, SoaError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_varint_u64(&mut self) -> Result<u64, SoaError> {
        let mut out: u64 = 0;
        let mut shift: u32 = 0;
        for _ in 0..10 {
            let b = self.read_u8().map_err(|_| SoaError::InvalidVarint)?;
            if shift == 63 && b > 1 {
                return Err(SoaError::InvalidVarint);
            }
            out |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 {
                return Ok(out);
            }
            shift += 7;
        }
        Err(SoaError::InvalidVarint)
    }

    fn ensure_eof(&self) -> Result<(), SoaError> {
        if self.pos != self.data.len() {
            return Err(SoaError::TrailingBytes(self.data.len() - self.pos));
        }
        Ok(())
    }
}

#[inline]
fn write_varint_u64(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

#[inline]
fn zigzag_encode_i64(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline]
fn zigzag_decode_i64(u: u64) -> i64 {
    ((u >> 1) as i64) ^ -((u & 1) as i64)
}

#[inline]
fn i32_to_ordered_u32(v: i32) -> u32 {
    (v as u32) ^ 0x8000_0000
}

#[inline]
fn ordered_u32_to_i32(u: u32) -> i32 {
    (u ^ 0x8000_0000) as i32
}

/// Verify magic, version, and trailing IEEE CRC32; returns a cursor positioned
/// right after the 5-byte header over the payload slice (excluding trailing CRC32).
fn verify_envelope<'a>(bytes: &'a [u8], magic: &[u8; 4]) -> Result<Cursor<'a>, SoaError> {
    // Minimum frame: 4B magic + 1B version + 4B CRC32 = 9 bytes.
    if bytes.len() < 9 {
        return Err(SoaError::TruncatedInput {
            expected: 9,
            actual: bytes.len(),
        });
    }
    if &bytes[0..4] != magic {
        return Err(SoaError::InvalidMagic);
    }
    let version = bytes[4];
    if version != FORMAT_VERSION {
        return Err(SoaError::UnsupportedVersion(version));
    }
    let payload_end = bytes.len() - 4;
    let expected_crc = u32::from_le_bytes([
        bytes[payload_end],
        bytes[payload_end + 1],
        bytes[payload_end + 2],
        bytes[payload_end + 3],
    ]);
    let actual_crc = crc32_ieee(&bytes[..payload_end]);
    if actual_crc != expected_crc {
        return Err(SoaError::ChecksumMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }
    Ok(Cursor::new(&bytes[5..payload_end]))
}

fn finalize_envelope(buf: &mut Vec<u8>) {
    let crc = crc32_ieee(buf);
    buf.extend_from_slice(&crc.to_le_bytes());
}

/// Compute exact packed byte count `ceil(len * bit_width / 8)` with overflow check.
fn packed_byte_len(len: usize, bit_width: u8) -> Result<usize, SoaError> {
    let total_bits = (len as u128)
        .checked_mul(bit_width as u128)
        .ok_or(SoaError::CorruptData("bit count overflow"))?;
    let bytes_u128 = total_bits.div_ceil(8);
    usize::try_from(bytes_u128).map_err(|_| SoaError::CorruptData("byte length overflow"))
}

/// Compute exact 64-bit word count `ceil(len * bit_width / 64)` using 128-bit
/// bit-count arithmetic so 32-bit `usize` targets (e.g. `wasm32`) never overflow
/// when total bit count exceeds `2^32` bits (> 512 MiB).
#[inline]
pub fn packed_word_count(len: u64, bit_width: u8) -> Result<usize, SoaError> {
    if len == 0 || bit_width == 0 {
        return Ok(0);
    }
    let total_bits = (len as u128)
        .checked_mul(bit_width as u128)
        .ok_or(SoaError::CorruptData("bit count overflow"))?;
    let words_u128 = total_bits.div_ceil(64);
    usize::try_from(words_u128).map_err(|_| SoaError::CorruptData("word count overflow"))
}

/// Compute `(word_idx, bit_offset)` for element `idx` of `bit_width` bits using
/// 128-bit bit-position arithmetic so bit offsets above `2^32` never overflow
/// 32-bit `usize` (e.g. `wasm32`).
#[inline]
pub fn bit_word_index_and_offset(idx: u64, bit_width: u8) -> Result<(usize, u32), SoaError> {
    let bit_pos = (idx as u128)
        .checked_mul(bit_width as u128)
        .ok_or(SoaError::CorruptData("bit offset overflow"))?;
    let word_idx = usize::try_from(bit_pos / 64)
        .map_err(|_| SoaError::CorruptData("word index overflow"))?;
    let bit_off = (bit_pos % 64) as u32;
    Ok((word_idx, bit_off))
}

/// Compute `(len * bit_width) % 8` without multiplying total bits in `usize`.
#[inline]
pub fn trailing_used_bits_in_last_byte(len: u64, bit_width: u8) -> u8 {
    (((len % 8) * ((bit_width as u64) % 8)) % 8) as u8
}

/// Pack `deltas` (each `< 2^bit_width` when `bit_width < 64`) tightly into
/// little-endian 64-bit words.
fn pack_u64_words(deltas: &[u64], bit_width: u8) -> Vec<u64> {
    if deltas.is_empty() || bit_width == 0 {
        return Vec::new();
    }
    let num_words = packed_word_count(deltas.len() as u64, bit_width)
        .expect("in-memory slice word count fits in usize");
    let mut words = vec![0u64; num_words];
    let w = bit_width as u32;
    let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };

    let mut bit_pos: u128 = 0;
    for &val in deltas {
        let v = val & mask;
        let word_idx = (bit_pos / 64) as usize;
        let bit_off = (bit_pos % 64) as u32;
        words[word_idx] |= v << bit_off;
        if bit_off + w > 64 {
            words[word_idx + 1] |= v >> (64 - bit_off);
        }
        bit_pos += w as u128;
    }
    words
}

/// Extract the `idx`-th `bit_width`-bit unsigned value from little-endian 64-bit words.
#[inline]
fn unpack_u64_word(words: &[u64], idx: usize, bit_width: u8) -> u64 {
    if bit_width == 0 {
        return 0;
    }
    let w = bit_width as u32;
    let bit_pos = (idx as u128) * (w as u128);
    let word_idx = (bit_pos / 64) as usize;
    let bit_off = (bit_pos % 64) as u32;
    let lo = words[word_idx] >> bit_off;
    if w == 64 {
        if bit_off == 0 {
            lo
        } else {
            lo | (words[word_idx + 1] << (64 - bit_off))
        }
    } else {
        let mask = (1u64 << w) - 1;
        if bit_off + w <= 64 {
            lo & mask
        } else {
            let hi = words[word_idx + 1] << (64 - bit_off);
            (lo | hi) & mask
        }
    }
}

fn write_packed_words(words: &[u64], byte_len: usize, out: &mut Vec<u8>) {
    let full_words = byte_len / 8;
    let rem_bytes = byte_len % 8;
    for &w in &words[..full_words] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    if rem_bytes > 0 {
        let last = words[full_words].to_le_bytes();
        out.extend_from_slice(&last[..rem_bytes]);
    }
}

fn read_packed_words(
    cur: &mut Cursor<'_>,
    len: usize,
    bit_width: u8,
) -> Result<Vec<u64>, SoaError> {
    let byte_len = packed_byte_len(len, bit_width)?;
    let raw = cur.read_bytes(byte_len)?;
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    // Reject non-zero padding bits in the final byte for canonical determinism.
    let used_bits_in_last_byte = trailing_used_bits_in_last_byte(len as u64, bit_width);
    if used_bits_in_last_byte != 0 {
        let pad_mask = !((1u8 << used_bits_in_last_byte) - 1);
        if (raw[byte_len - 1] & pad_mask) != 0 {
            return Err(SoaError::CorruptData("non-zero trailing padding bits"));
        }
    }
    let num_words = packed_word_count(len as u64, bit_width)?;
    let mut words = Vec::new();
    words
        .try_reserve_exact(num_words)
        .map_err(|_| SoaError::CorruptData("packed words allocation failed"))?;
    words.resize(num_words, 0u64);
    let full_words = byte_len / 8;
    for (i, slot) in words.iter_mut().enumerate().take(full_words) {
        let base = i * 8;
        *slot = u64::from_le_bytes([
            raw[base],
            raw[base + 1],
            raw[base + 2],
            raw[base + 3],
            raw[base + 4],
            raw[base + 5],
            raw[base + 6],
            raw[base + 7],
        ]);
    }
    let rem = byte_len % 8;
    if rem > 0 {
        let mut buf = [0u8; 8];
        buf[..rem].copy_from_slice(&raw[full_words * 8..]);
        words[full_words] = u64::from_le_bytes(buf);
    }
    Ok(words)
}

// ---------------------------------------------------------------------------
// 1. Bit-Width Auto-Fitted Packed Arrays: BitPackedU32 / BitPackedU64
// ---------------------------------------------------------------------------

/// Frame-of-Reference + auto-fitted bit-width packed `u32` array (`w = 0..=32`)
/// supporting O(1) random access without full decompression.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitPackedU32 {
    len: usize,
    min_val: u32,
    bit_width: u8,
    words: Vec<u64>,
}

impl BitPackedU32 {
    /// Pack a slice of `u32` values using Frame-of-Reference (`val - min_val`)
    /// and the minimal bit width `w = 0..=32`.
    pub fn from_slice(values: &[u32]) -> Self {
        if values.is_empty() {
            return Self {
                len: 0,
                min_val: 0,
                bit_width: 0,
                words: Vec::new(),
            };
        }
        let mut min_val = u32::MAX;
        let mut max_val = 0u32;
        for &v in values {
            if v < min_val {
                min_val = v;
            }
            if v > max_val {
                max_val = v;
            }
        }
        let max_delta = max_val - min_val;
        let bit_width = if max_delta == 0 {
            0
        } else {
            (32 - max_delta.leading_zeros()) as u8
        };
        let words = if bit_width == 0 {
            Vec::new()
        } else {
            let deltas: Vec<u64> = values.iter().map(|&v| (v - min_val) as u64).collect();
            pack_u64_words(&deltas, bit_width)
        };
        Self {
            len: values.len(),
            min_val,
            bit_width,
            words,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn bit_width(&self) -> u8 {
        self.bit_width
    }

    #[inline]
    pub fn min_val(&self) -> u32 {
        self.min_val
    }

    /// O(1) random access without decompressing other elements.
    #[inline]
    pub fn get(&self, idx: usize) -> Option<u32> {
        if idx >= self.len {
            return None;
        }
        if self.bit_width == 0 {
            return Some(self.min_val);
        }
        let delta = unpack_u64_word(&self.words, idx, self.bit_width) as u32;
        self.min_val.checked_add(delta)
    }

    pub fn to_vec(&self) -> Vec<u32> {
        (0..self.len).map(|i| self.get(i).unwrap()).collect()
    }

    /// Exact number of packed payload bytes (excluding headers/metadata).
    pub fn payload_byte_len(&self) -> usize {
        packed_byte_len(self.len, self.bit_width).unwrap_or(0)
    }

    fn write_raw(&self, out: &mut Vec<u8>) {
        write_varint_u64(self.len as u64, out);
        out.extend_from_slice(&self.min_val.to_le_bytes());
        out.push(self.bit_width);
        let byte_len = self.payload_byte_len();
        write_packed_words(&self.words, byte_len, out);
    }

    fn read_raw(cur: &mut Cursor<'_>) -> Result<Self, SoaError> {
        let len_u64 = cur.read_varint_u64()?;
        let len = usize::try_from(len_u64).map_err(|_| SoaError::CorruptData("length overflow"))?;
        let min_val = cur.read_u32_le()?;
        let bit_width = cur.read_u8()?;
        if bit_width > 32 {
            return Err(SoaError::InvalidBitWidth {
                width: bit_width,
                max: 32,
            });
        }
        let words = read_packed_words(cur, len, bit_width)?;
        if len > 0 && bit_width > 0 {
            let max_allowed_delta = u32::MAX - min_val;
            let max_possible_delta = (1u128 << bit_width) - 1;
            if max_possible_delta > max_allowed_delta as u128 {
                for i in 0..len {
                    let delta = unpack_u64_word(&words, i, bit_width) as u32;
                    if delta > max_allowed_delta {
                        return Err(SoaError::CorruptData(
                            "BitPackedU32 min_val + delta overflow",
                        ));
                    }
                }
            }
        }
        Ok(Self {
            len,
            min_val,
            bit_width,
            words,
        })
    }

    /// Deterministic serialization with magic header and trailing CRC32.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + self.payload_byte_len());
        out.extend_from_slice(MAGIC_BP32);
        out.push(FORMAT_VERSION);
        self.write_raw(&mut out);
        finalize_envelope(&mut out);
        out
    }

    /// Fail-closed deserialization with magic, version, CRC32, and bounds checks.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SoaError> {
        let mut cur = verify_envelope(bytes, MAGIC_BP32)?;
        let arr = Self::read_raw(&mut cur)?;
        cur.ensure_eof()?;
        Ok(arr)
    }
}

/// Frame-of-Reference + auto-fitted bit-width packed `u64` array (`w = 0..=64`)
/// supporting O(1) random access without full decompression.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitPackedU64 {
    len: usize,
    min_val: u64,
    bit_width: u8,
    words: Vec<u64>,
}

impl BitPackedU64 {
    /// Pack a slice of `u64` values using Frame-of-Reference (`val - min_val`)
    /// and the minimal bit width `w = 0..=64`.
    pub fn from_slice(values: &[u64]) -> Self {
        if values.is_empty() {
            return Self {
                len: 0,
                min_val: 0,
                bit_width: 0,
                words: Vec::new(),
            };
        }
        let mut min_val = u64::MAX;
        let mut max_val = 0u64;
        for &v in values {
            if v < min_val {
                min_val = v;
            }
            if v > max_val {
                max_val = v;
            }
        }
        let max_delta = max_val - min_val;
        let bit_width = if max_delta == 0 {
            0
        } else {
            (64 - max_delta.leading_zeros()) as u8
        };
        let words = if bit_width == 0 {
            Vec::new()
        } else {
            let deltas: Vec<u64> = values.iter().map(|&v| v - min_val).collect();
            pack_u64_words(&deltas, bit_width)
        };
        Self {
            len: values.len(),
            min_val,
            bit_width,
            words,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn bit_width(&self) -> u8 {
        self.bit_width
    }

    #[inline]
    pub fn min_val(&self) -> u64 {
        self.min_val
    }

    /// O(1) random access without decompressing other elements.
    #[inline]
    pub fn get(&self, idx: usize) -> Option<u64> {
        if idx >= self.len {
            return None;
        }
        if self.bit_width == 0 {
            return Some(self.min_val);
        }
        let delta = unpack_u64_word(&self.words, idx, self.bit_width);
        self.min_val.checked_add(delta)
    }

    pub fn to_vec(&self) -> Vec<u64> {
        (0..self.len).map(|i| self.get(i).unwrap()).collect()
    }

    pub fn payload_byte_len(&self) -> usize {
        packed_byte_len(self.len, self.bit_width).unwrap_or(0)
    }

    fn write_raw(&self, out: &mut Vec<u8>) {
        write_varint_u64(self.len as u64, out);
        out.extend_from_slice(&self.min_val.to_le_bytes());
        out.push(self.bit_width);
        let byte_len = self.payload_byte_len();
        write_packed_words(&self.words, byte_len, out);
    }

    fn read_raw(cur: &mut Cursor<'_>) -> Result<Self, SoaError> {
        let len_u64 = cur.read_varint_u64()?;
        let len = usize::try_from(len_u64).map_err(|_| SoaError::CorruptData("length overflow"))?;
        let min_val = cur.read_u64_le()?;
        let bit_width = cur.read_u8()?;
        if bit_width > 64 {
            return Err(SoaError::InvalidBitWidth {
                width: bit_width,
                max: 64,
            });
        }
        let words = read_packed_words(cur, len, bit_width)?;
        if len > 0 && bit_width > 0 {
            let max_allowed_delta = u64::MAX - min_val;
            let max_possible_delta = (1u128 << bit_width) - 1;
            if max_possible_delta > max_allowed_delta as u128 {
                for i in 0..len {
                    let delta = unpack_u64_word(&words, i, bit_width);
                    if delta > max_allowed_delta {
                        return Err(SoaError::CorruptData(
                            "BitPackedU64 min_val + delta overflow",
                        ));
                    }
                }
            }
        }
        Ok(Self {
            len,
            min_val,
            bit_width,
            words,
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(20 + self.payload_byte_len());
        out.extend_from_slice(MAGIC_BP64);
        out.push(FORMAT_VERSION);
        self.write_raw(&mut out);
        finalize_envelope(&mut out);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SoaError> {
        let mut cur = verify_envelope(bytes, MAGIC_BP64)?;
        let arr = Self::read_raw(&mut cur)?;
        cur.ensure_eof()?;
        Ok(arr)
    }
}

fn validate_u32_column_max(
    col: &BitPackedU32,
    max_val: u32,
    field: &'static str,
) -> Result<(), SoaError> {
    if col.is_empty() {
        return Ok(());
    }
    if col.min_val() > max_val {
        return Err(SoaError::ValueOutOfRange(field));
    }
    if col.bit_width() == 0 {
        return Ok(());
    }
    let max_possible = (col.min_val() as u64) + ((1u64 << col.bit_width()) - 1);
    if max_possible <= max_val as u64 {
        return Ok(());
    }
    for i in 0..col.len() {
        if col.get(i).unwrap_or(u32::MAX) > max_val {
            return Err(SoaError::ValueOutOfRange(field));
        }
    }
    Ok(())
}

fn validate_monotone_delta_u32(
    len: usize,
    block_bases: &BitPackedU32,
    deltas: &BitPackedU32,
) -> Result<(), SoaError> {
    let expected_blocks = len.div_ceil(DELTA_BLOCK_SIZE);
    let expected_deltas = len.saturating_sub(expected_blocks);
    if block_bases.len() != expected_blocks {
        return Err(SoaError::LengthMismatch {
            expected: expected_blocks,
            actual: block_bases.len(),
        });
    }
    if deltas.len() != expected_deltas {
        return Err(SoaError::LengthMismatch {
            expected: expected_deltas,
            actual: deltas.len(),
        });
    }
    if expected_blocks == 0 {
        return Ok(());
    }
    if block_bases.bit_width() == 0 && deltas.bit_width() == 0 {
        let base = block_bases.min_val();
        let d = deltas.min_val();
        if expected_blocks == 1 {
            let num_deltas = (len - 1) as u32;
            let total_delta = d
                .checked_mul(num_deltas)
                .ok_or(SoaError::CorruptData("DeltaBitPackedU32 intra-block overflow"))?;
            base.checked_add(total_delta)
                .ok_or(SoaError::CorruptData("DeltaBitPackedU32 intra-block overflow"))?;
            return Ok(());
        }
        if d != 0 {
            let total_delta = d
                .checked_mul((DELTA_BLOCK_SIZE - 1) as u32)
                .ok_or(SoaError::CorruptData("DeltaBitPackedU32 intra-block overflow"))?;
            base.checked_add(total_delta)
                .ok_or(SoaError::CorruptData("DeltaBitPackedU32 intra-block overflow"))?;
            return Err(SoaError::CorruptData(
                "DeltaBitPackedU32 non-monotone block boundary",
            ));
        }
        return Ok(());
    }

    let mut prev_block_end: u32 = 0;
    for b in 0..expected_blocks {
        let base = block_bases
            .get(b)
            .ok_or(SoaError::CorruptData("missing block base"))?;
        if b > 0 && base < prev_block_end {
            return Err(SoaError::CorruptData(
                "DeltaBitPackedU32 non-monotone block boundary",
            ));
        }
        let block_start = b * DELTA_BLOCK_SIZE;
        let block_deltas = (len - block_start).min(DELTA_BLOCK_SIZE) - 1;
        let acc = if deltas.bit_width() == 0 {
            let d = deltas.min_val();
            let total_delta = d
                .checked_mul(block_deltas as u32)
                .ok_or(SoaError::CorruptData("DeltaBitPackedU32 intra-block overflow"))?;
            base.checked_add(total_delta)
                .ok_or(SoaError::CorruptData("DeltaBitPackedU32 intra-block overflow"))?
        } else {
            let mut acc = base;
            let delta_base = b * (DELTA_BLOCK_SIZE - 1);
            for k in 0..block_deltas {
                let d = deltas
                    .get(delta_base + k)
                    .ok_or(SoaError::CorruptData("missing block delta"))?;
                acc = acc
                    .checked_add(d)
                    .ok_or(SoaError::CorruptData("DeltaBitPackedU32 intra-block overflow"))?;
            }
            acc
        };
        prev_block_end = acc;
    }
    Ok(())
}

fn validate_monotone_delta_u64(
    len: usize,
    block_bases: &BitPackedU64,
    deltas: &BitPackedU64,
) -> Result<(), SoaError> {
    let expected_blocks = len.div_ceil(DELTA_BLOCK_SIZE);
    let expected_deltas = len.saturating_sub(expected_blocks);
    if block_bases.len() != expected_blocks {
        return Err(SoaError::LengthMismatch {
            expected: expected_blocks,
            actual: block_bases.len(),
        });
    }
    if deltas.len() != expected_deltas {
        return Err(SoaError::LengthMismatch {
            expected: expected_deltas,
            actual: deltas.len(),
        });
    }
    if expected_blocks == 0 {
        return Ok(());
    }
    if block_bases.bit_width() == 0 && deltas.bit_width() == 0 {
        let base = block_bases.min_val();
        let d = deltas.min_val();
        if expected_blocks == 1 {
            let num_deltas = (len - 1) as u64;
            let total_delta = d
                .checked_mul(num_deltas)
                .ok_or(SoaError::CorruptData("DeltaBitPackedU64 intra-block overflow"))?;
            base.checked_add(total_delta)
                .ok_or(SoaError::CorruptData("DeltaBitPackedU64 intra-block overflow"))?;
            return Ok(());
        }
        if d != 0 {
            let total_delta = d
                .checked_mul((DELTA_BLOCK_SIZE - 1) as u64)
                .ok_or(SoaError::CorruptData("DeltaBitPackedU64 intra-block overflow"))?;
            base.checked_add(total_delta)
                .ok_or(SoaError::CorruptData("DeltaBitPackedU64 intra-block overflow"))?;
            return Err(SoaError::CorruptData(
                "DeltaBitPackedU64 non-monotone block boundary",
            ));
        }
        return Ok(());
    }

    let mut prev_block_end: u64 = 0;
    for b in 0..expected_blocks {
        let base = block_bases
            .get(b)
            .ok_or(SoaError::CorruptData("missing block base"))?;
        if b > 0 && base < prev_block_end {
            return Err(SoaError::CorruptData(
                "DeltaBitPackedU64 non-monotone block boundary",
            ));
        }
        let block_start = b * DELTA_BLOCK_SIZE;
        let block_deltas = (len - block_start).min(DELTA_BLOCK_SIZE) - 1;
        let acc = if deltas.bit_width() == 0 {
            let d = deltas.min_val();
            let total_delta = d
                .checked_mul(block_deltas as u64)
                .ok_or(SoaError::CorruptData("DeltaBitPackedU64 intra-block overflow"))?;
            base.checked_add(total_delta)
                .ok_or(SoaError::CorruptData("DeltaBitPackedU64 intra-block overflow"))?
        } else {
            let mut acc = base;
            let delta_base = b * (DELTA_BLOCK_SIZE - 1);
            for k in 0..block_deltas {
                let d = deltas
                    .get(delta_base + k)
                    .ok_or(SoaError::CorruptData("missing block delta"))?;
                acc = acc
                    .checked_add(d)
                    .ok_or(SoaError::CorruptData("DeltaBitPackedU64 intra-block overflow"))?;
            }
            acc
        };
        prev_block_end = acc;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. Blocked Delta + Bitpack Columns (O(1) Random Access)
// ---------------------------------------------------------------------------

/// Blocked delta + bitpack codec for `u32` columns.
///
/// When the input is monotonically non-decreasing (`values[i] >= values[i-1]`),
/// stores one base per [`DELTA_BLOCK_SIZE`] elements and packs only the
/// intra-block deltas (`values[i] - values[i-1]`), giving O(1) random access
/// (at most 31 additions). Falls back automatically to direct [`BitPackedU32`]
/// when the input is non-monotone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeltaBitPackedU32 {
    MonotoneDelta {
        len: usize,
        block_bases: BitPackedU32,
        deltas: BitPackedU32,
    },
    Direct(BitPackedU32),
}

impl DeltaBitPackedU32 {
    pub fn from_slice(values: &[u32]) -> Self {
        if values.len() < 2 {
            return Self::Direct(BitPackedU32::from_slice(values));
        }
        let is_monotone = values.windows(2).all(|w| w[1] >= w[0]);
        if !is_monotone {
            return Self::Direct(BitPackedU32::from_slice(values));
        }
        let num_blocks = values.len().div_ceil(DELTA_BLOCK_SIZE);
        let mut bases = Vec::with_capacity(num_blocks);
        let mut deltas = Vec::with_capacity(values.len() - num_blocks);
        for chunk in values.chunks(DELTA_BLOCK_SIZE) {
            bases.push(chunk[0]);
            for w in chunk.windows(2) {
                deltas.push(w[1] - w[0]);
            }
        }
        Self::MonotoneDelta {
            len: values.len(),
            block_bases: BitPackedU32::from_slice(&bases),
            deltas: BitPackedU32::from_slice(&deltas),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::MonotoneDelta { len, .. } => *len,
            Self::Direct(bp) => bp.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn is_delta_encoded(&self) -> bool {
        matches!(self, Self::MonotoneDelta { .. })
    }

    #[inline]
    pub fn bit_width(&self) -> u8 {
        match self {
            Self::MonotoneDelta { deltas, .. } => deltas.bit_width(),
            Self::Direct(bp) => bp.bit_width(),
        }
    }

    /// O(1) random access (at most `DELTA_BLOCK_SIZE - 1` additions).
    #[inline]
    pub fn get(&self, idx: usize) -> Option<u32> {
        match self {
            Self::Direct(bp) => bp.get(idx),
            Self::MonotoneDelta {
                len,
                block_bases,
                deltas,
            } => {
                if idx >= *len {
                    return None;
                }
                let block_idx = idx / DELTA_BLOCK_SIZE;
                let offset = idx % DELTA_BLOCK_SIZE;
                let mut acc = block_bases.get(block_idx)?;
                let delta_base = block_idx * (DELTA_BLOCK_SIZE - 1);
                for k in 0..offset {
                    acc = acc.checked_add(deltas.get(delta_base + k)?)?;
                }
                Some(acc)
            }
        }
    }

    pub fn to_vec(&self) -> Vec<u32> {
        (0..self.len()).map(|i| self.get(i).unwrap()).collect()
    }

    fn write_raw(&self, out: &mut Vec<u8>) {
        match self {
            Self::Direct(bp) => {
                out.push(0);
                bp.write_raw(out);
            }
            Self::MonotoneDelta {
                len,
                block_bases,
                deltas,
            } => {
                out.push(1);
                write_varint_u64(*len as u64, out);
                block_bases.write_raw(out);
                deltas.write_raw(out);
            }
        }
    }

    fn read_raw(cur: &mut Cursor<'_>) -> Result<Self, SoaError> {
        let mode = cur.read_u8()?;
        match mode {
            0 => Ok(Self::Direct(BitPackedU32::read_raw(cur)?)),
            1 => {
                let len_u64 = cur.read_varint_u64()?;
                let len = usize::try_from(len_u64)
                    .map_err(|_| SoaError::CorruptData("length overflow"))?;
                let block_bases = BitPackedU32::read_raw(cur)?;
                let deltas = BitPackedU32::read_raw(cur)?;
                validate_monotone_delta_u32(len, &block_bases, &deltas)?;
                Ok(Self::MonotoneDelta {
                    len,
                    block_bases,
                    deltas,
                })
            }
            other => Err(SoaError::InvalidMode(other)),
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC_DB32);
        out.push(FORMAT_VERSION);
        self.write_raw(&mut out);
        finalize_envelope(&mut out);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SoaError> {
        let mut cur = verify_envelope(bytes, MAGIC_DB32)?;
        let col = Self::read_raw(&mut cur)?;
        cur.ensure_eof()?;
        Ok(col)
    }
}

/// Blocked delta + bitpack codec for `u64` columns with O(1) random access.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeltaBitPackedU64 {
    MonotoneDelta {
        len: usize,
        block_bases: BitPackedU64,
        deltas: BitPackedU64,
    },
    Direct(BitPackedU64),
}

impl DeltaBitPackedU64 {
    pub fn from_slice(values: &[u64]) -> Self {
        if values.len() < 2 {
            return Self::Direct(BitPackedU64::from_slice(values));
        }
        let is_monotone = values.windows(2).all(|w| w[1] >= w[0]);
        if !is_monotone {
            return Self::Direct(BitPackedU64::from_slice(values));
        }
        let num_blocks = values.len().div_ceil(DELTA_BLOCK_SIZE);
        let mut bases = Vec::with_capacity(num_blocks);
        let mut deltas = Vec::with_capacity(values.len() - num_blocks);
        for chunk in values.chunks(DELTA_BLOCK_SIZE) {
            bases.push(chunk[0]);
            for w in chunk.windows(2) {
                deltas.push(w[1] - w[0]);
            }
        }
        Self::MonotoneDelta {
            len: values.len(),
            block_bases: BitPackedU64::from_slice(&bases),
            deltas: BitPackedU64::from_slice(&deltas),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::MonotoneDelta { len, .. } => *len,
            Self::Direct(bp) => bp.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn is_delta_encoded(&self) -> bool {
        matches!(self, Self::MonotoneDelta { .. })
    }

    #[inline]
    pub fn bit_width(&self) -> u8 {
        match self {
            Self::MonotoneDelta { deltas, .. } => deltas.bit_width(),
            Self::Direct(bp) => bp.bit_width(),
        }
    }

    #[inline]
    pub fn get(&self, idx: usize) -> Option<u64> {
        match self {
            Self::Direct(bp) => bp.get(idx),
            Self::MonotoneDelta {
                len,
                block_bases,
                deltas,
            } => {
                if idx >= *len {
                    return None;
                }
                let block_idx = idx / DELTA_BLOCK_SIZE;
                let offset = idx % DELTA_BLOCK_SIZE;
                let mut acc = block_bases.get(block_idx)?;
                let delta_base = block_idx * (DELTA_BLOCK_SIZE - 1);
                for k in 0..offset {
                    acc = acc.checked_add(deltas.get(delta_base + k)?)?;
                }
                Some(acc)
            }
        }
    }

    pub fn to_vec(&self) -> Vec<u64> {
        (0..self.len()).map(|i| self.get(i).unwrap()).collect()
    }

    fn write_raw(&self, out: &mut Vec<u8>) {
        match self {
            Self::Direct(bp) => {
                out.push(0);
                bp.write_raw(out);
            }
            Self::MonotoneDelta {
                len,
                block_bases,
                deltas,
            } => {
                out.push(1);
                write_varint_u64(*len as u64, out);
                block_bases.write_raw(out);
                deltas.write_raw(out);
            }
        }
    }

    fn read_raw(cur: &mut Cursor<'_>) -> Result<Self, SoaError> {
        let mode = cur.read_u8()?;
        match mode {
            0 => Ok(Self::Direct(BitPackedU64::read_raw(cur)?)),
            1 => {
                let len_u64 = cur.read_varint_u64()?;
                let len = usize::try_from(len_u64)
                    .map_err(|_| SoaError::CorruptData("length overflow"))?;
                let block_bases = BitPackedU64::read_raw(cur)?;
                let deltas = BitPackedU64::read_raw(cur)?;
                validate_monotone_delta_u64(len, &block_bases, &deltas)?;
                Ok(Self::MonotoneDelta {
                    len,
                    block_bases,
                    deltas,
                })
            }
            other => Err(SoaError::InvalidMode(other)),
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC_DB64);
        out.push(FORMAT_VERSION);
        self.write_raw(&mut out);
        finalize_envelope(&mut out);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SoaError> {
        let mut cur = verify_envelope(bytes, MAGIC_DB64)?;
        let col = Self::read_raw(&mut cur)?;
        cur.ensure_eof()?;
        Ok(col)
    }
}

// ---------------------------------------------------------------------------
// 3. Columnar Fact Metadata Store: FactMetaRecord & SoaFactMetaTable
// ---------------------------------------------------------------------------

/// AoS fact/occurrence metadata record stored in columnar form by
/// [`SoaFactMetaTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FactMetaRecord {
    pub fact_id: u64,
    pub token_offset: u32,
    pub token_len: u16,
    pub bsrc_offset: u64,
    pub bsrc_len: u32,
    pub kind_flags: u16,
    pub taint_flags: u8,
    pub role: u8,
    pub source_pack_id: u32,
    pub valid_from_day: i32,
    pub valid_until_day: i32,
}

/// Diagnostic summary of auto-fitted bit widths across all 11 columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SoaColumnBitWidths {
    pub fact_id: u8,
    pub token_offset: u8,
    pub token_len: u8,
    pub bsrc_offset: u8,
    pub bsrc_len: u8,
    pub kind_flags: u8,
    pub taint_flags: u8,
    pub role: u8,
    pub source_pack_id: u8,
    pub valid_from_day: u8,
    pub valid_until_day: u8,
}

/// Columnar (Structure-of-Arrays) compressed store for [`FactMetaRecord`]s.
///
/// Uses blocked delta+bitpack for monotone offset/ID columns (`fact_id`,
/// `token_offset`, `bsrc_offset`) and FoR auto-bitpack for bounded fields,
/// supporting O(1) random access and CRC32-verified deterministic serialization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SoaFactMetaTable {
    len: usize,
    fact_id: DeltaBitPackedU64,
    token_offset: DeltaBitPackedU32,
    token_len: BitPackedU32,
    bsrc_offset: DeltaBitPackedU64,
    bsrc_len: BitPackedU32,
    kind_flags: BitPackedU32,
    taint_flags: BitPackedU32,
    role: BitPackedU32,
    source_pack_id: BitPackedU32,
    valid_from_day: BitPackedU32,
    valid_until_day: BitPackedU32,
}

impl SoaFactMetaTable {
    /// Convert a slice of AoS [`FactMetaRecord`]s into a compressed columnar table.
    pub fn from_records(records: &[FactMetaRecord]) -> Self {
        let n = records.len();
        let mut fact_id = Vec::with_capacity(n);
        let mut token_offset = Vec::with_capacity(n);
        let mut token_len = Vec::with_capacity(n);
        let mut bsrc_offset = Vec::with_capacity(n);
        let mut bsrc_len = Vec::with_capacity(n);
        let mut kind_flags = Vec::with_capacity(n);
        let mut taint_flags = Vec::with_capacity(n);
        let mut role = Vec::with_capacity(n);
        let mut source_pack_id = Vec::with_capacity(n);
        let mut valid_from_day = Vec::with_capacity(n);
        let mut valid_until_day = Vec::with_capacity(n);

        for r in records {
            fact_id.push(r.fact_id);
            token_offset.push(r.token_offset);
            token_len.push(r.token_len as u32);
            bsrc_offset.push(r.bsrc_offset);
            bsrc_len.push(r.bsrc_len);
            kind_flags.push(r.kind_flags as u32);
            taint_flags.push(r.taint_flags as u32);
            role.push(r.role as u32);
            source_pack_id.push(r.source_pack_id);
            valid_from_day.push(i32_to_ordered_u32(r.valid_from_day));
            valid_until_day.push(i32_to_ordered_u32(r.valid_until_day));
        }

        Self {
            len: n,
            fact_id: DeltaBitPackedU64::from_slice(&fact_id),
            token_offset: DeltaBitPackedU32::from_slice(&token_offset),
            token_len: BitPackedU32::from_slice(&token_len),
            bsrc_offset: DeltaBitPackedU64::from_slice(&bsrc_offset),
            bsrc_len: BitPackedU32::from_slice(&bsrc_len),
            kind_flags: BitPackedU32::from_slice(&kind_flags),
            taint_flags: BitPackedU32::from_slice(&taint_flags),
            role: BitPackedU32::from_slice(&role),
            source_pack_id: BitPackedU32::from_slice(&source_pack_id),
            valid_from_day: BitPackedU32::from_slice(&valid_from_day),
            valid_until_day: BitPackedU32::from_slice(&valid_until_day),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// O(1) random access to record `idx` without decompressing the table.
    #[inline]
    pub fn get(&self, idx: usize) -> Option<FactMetaRecord> {
        if idx >= self.len {
            return None;
        }
        Some(FactMetaRecord {
            fact_id: self.fact_id.get(idx)?,
            token_offset: self.token_offset.get(idx)?,
            token_len: self.token_len.get(idx)? as u16,
            bsrc_offset: self.bsrc_offset.get(idx)?,
            bsrc_len: self.bsrc_len.get(idx)?,
            kind_flags: self.kind_flags.get(idx)? as u16,
            taint_flags: self.taint_flags.get(idx)? as u8,
            role: self.role.get(idx)? as u8,
            source_pack_id: self.source_pack_id.get(idx)?,
            valid_from_day: ordered_u32_to_i32(self.valid_from_day.get(idx)?),
            valid_until_day: ordered_u32_to_i32(self.valid_until_day.get(idx)?),
        })
    }

    pub fn to_vec(&self) -> Vec<FactMetaRecord> {
        (0..self.len).map(|i| self.get(i).unwrap()).collect()
    }

    pub fn column_bit_widths(&self) -> SoaColumnBitWidths {
        SoaColumnBitWidths {
            fact_id: self.fact_id.bit_width(),
            token_offset: self.token_offset.bit_width(),
            token_len: self.token_len.bit_width(),
            bsrc_offset: self.bsrc_offset.bit_width(),
            bsrc_len: self.bsrc_len.bit_width(),
            kind_flags: self.kind_flags.bit_width(),
            taint_flags: self.taint_flags.bit_width(),
            role: self.role.bit_width(),
            source_pack_id: self.source_pack_id.bit_width(),
            valid_from_day: self.valid_from_day.bit_width(),
            valid_until_day: self.valid_until_day.bit_width(),
        }
    }

    /// Deterministic binary encoding with magic header and trailing CRC32.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC_BSOA);
        out.push(FORMAT_VERSION);
        write_varint_u64(self.len as u64, &mut out);
        self.fact_id.write_raw(&mut out);
        self.token_offset.write_raw(&mut out);
        self.token_len.write_raw(&mut out);
        self.bsrc_offset.write_raw(&mut out);
        self.bsrc_len.write_raw(&mut out);
        self.kind_flags.write_raw(&mut out);
        self.taint_flags.write_raw(&mut out);
        self.role.write_raw(&mut out);
        self.source_pack_id.write_raw(&mut out);
        self.valid_from_day.write_raw(&mut out);
        self.valid_until_day.write_raw(&mut out);
        finalize_envelope(&mut out);
        out
    }

    /// Fail-closed deserialization with CRC32, column-length, and narrow-type
    /// range validation.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SoaError> {
        let mut cur = verify_envelope(bytes, MAGIC_BSOA)?;
        let len_u64 = cur.read_varint_u64()?;
        let len = usize::try_from(len_u64).map_err(|_| SoaError::CorruptData("length overflow"))?;

        let fact_id = DeltaBitPackedU64::read_raw(&mut cur)?;
        let token_offset = DeltaBitPackedU32::read_raw(&mut cur)?;
        let token_len = BitPackedU32::read_raw(&mut cur)?;
        let bsrc_offset = DeltaBitPackedU64::read_raw(&mut cur)?;
        let bsrc_len = BitPackedU32::read_raw(&mut cur)?;
        let kind_flags = BitPackedU32::read_raw(&mut cur)?;
        let taint_flags = BitPackedU32::read_raw(&mut cur)?;
        let role = BitPackedU32::read_raw(&mut cur)?;
        let source_pack_id = BitPackedU32::read_raw(&mut cur)?;
        let valid_from_day = BitPackedU32::read_raw(&mut cur)?;
        let valid_until_day = BitPackedU32::read_raw(&mut cur)?;
        cur.ensure_eof()?;

        let col_lens = [
            fact_id.len(),
            token_offset.len(),
            token_len.len(),
            bsrc_offset.len(),
            bsrc_len.len(),
            kind_flags.len(),
            taint_flags.len(),
            role.len(),
            source_pack_id.len(),
            valid_from_day.len(),
            valid_until_day.len(),
        ];
        for actual in col_lens {
            if actual != len {
                return Err(SoaError::LengthMismatch {
                    expected: len,
                    actual,
                });
            }
        }

        // Validate narrow column bounds fail-closed (O(1) when bounded or bit_width == 0).
        if !token_len.is_empty() && token_len.bit_width() > 16 {
            return Err(SoaError::ValueOutOfRange("token_len"));
        }
        if !kind_flags.is_empty() && kind_flags.bit_width() > 16 {
            return Err(SoaError::ValueOutOfRange("kind_flags"));
        }
        if !taint_flags.is_empty() && taint_flags.bit_width() > 8 {
            return Err(SoaError::ValueOutOfRange("taint_flags"));
        }
        if !role.is_empty() && role.bit_width() > 8 {
            return Err(SoaError::ValueOutOfRange("role"));
        }
        validate_u32_column_max(&token_len, u16::MAX as u32, "token_len")?;
        validate_u32_column_max(&kind_flags, u16::MAX as u32, "kind_flags")?;
        validate_u32_column_max(&taint_flags, u8::MAX as u32, "taint_flags")?;
        validate_u32_column_max(&role, u8::MAX as u32, "role")?;

        Ok(Self {
            len,
            fact_id,
            token_offset,
            token_len,
            bsrc_offset,
            bsrc_len,
            kind_flags,
            taint_flags,
            role,
            source_pack_id,
            valid_from_day,
            valid_until_day,
        })
    }
}

// ---------------------------------------------------------------------------
// 4. Compressed CSR Multi-Graph / Premise DAG: CsrEdge & CompressedCsrDag
// ---------------------------------------------------------------------------

/// A directed edge in [`CompressedCsrDag`] with target node ID and kind/flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CsrEdge {
    pub target: u32,
    pub kind_flags: u16,
}

/// Compressed CSR Multi-Graph / Premise DAG.
///
/// - `row_edge_offsets` & `row_byte_offsets`: delta-bitpacked monotone arrays
///   of length `num_nodes + 1` providing O(1) row boundaries.
/// - `target_bytes`: per-row zigzag-delta varint encoded target node IDs
///   (relative to `node_id` for the first edge, then previous target), so each
///   row decodes independently without touching unrelated rows.
/// - `edge_kind_flags`: auto-bitpacked `BitPackedU32` over all edges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompressedCsrDag {
    num_nodes: usize,
    num_edges: usize,
    row_edge_offsets: DeltaBitPackedU32,
    row_byte_offsets: DeltaBitPackedU32,
    target_bytes: Vec<u8>,
    edge_kind_flags: BitPackedU32,
}

impl CompressedCsrDag {
    /// Build a compressed CSR multi-graph from adjacency lists indexed by
    /// `node_id = 0..adj.len()`. Preserves exact per-row edge ordering and
    /// supports parallel multi-edges.
    pub fn from_adjacency(adj: &[Vec<CsrEdge>]) -> Self {
        let num_nodes = adj.len();
        let num_edges: usize = adj.iter().map(Vec::len).sum();

        let mut edge_offsets = Vec::with_capacity(num_nodes + 1);
        let mut byte_offsets = Vec::with_capacity(num_nodes + 1);
        let mut target_bytes = Vec::with_capacity(num_edges.saturating_mul(2));
        let mut kind_flags = Vec::with_capacity(num_edges);

        edge_offsets.push(0u32);
        byte_offsets.push(0u32);

        for (node_idx, edges) in adj.iter().enumerate() {
            let mut prev = node_idx as i64;
            for edge in edges {
                let target_i64 = edge.target as i64;
                let delta = target_i64 - prev;
                write_varint_u64(zigzag_encode_i64(delta), &mut target_bytes);
                prev = target_i64;
                kind_flags.push(edge.kind_flags as u32);
            }
            edge_offsets.push(kind_flags.len() as u32);
            byte_offsets.push(target_bytes.len() as u32);
        }

        Self {
            num_nodes,
            num_edges,
            row_edge_offsets: DeltaBitPackedU32::from_slice(&edge_offsets),
            row_byte_offsets: DeltaBitPackedU32::from_slice(&byte_offsets),
            target_bytes,
            edge_kind_flags: BitPackedU32::from_slice(&kind_flags),
        }
    }

    /// Build a compressed CSR multi-graph from a list of `(src, target, kind_flags)`
    /// tuples with `num_nodes` total nodes. Returns an error if any `src >= num_nodes`.
    pub fn from_edges(num_nodes: usize, edges: &[(u32, u32, u16)]) -> Result<Self, SoaError> {
        let mut adj: Vec<Vec<CsrEdge>> = Vec::new();
        adj.try_reserve_exact(num_nodes)
            .map_err(|_| SoaError::CorruptData("num_nodes allocation failed"))?;
        adj.resize_with(num_nodes, Vec::new);
        for &(src, target, kind_flags) in edges {
            let s = src as usize;
            if s >= num_nodes {
                return Err(SoaError::ValueOutOfRange("edge source node_id"));
            }
            adj[s].push(CsrEdge { target, kind_flags });
        }
        Ok(Self::from_adjacency(&adj))
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    #[inline]
    pub fn num_edges(&self) -> usize {
        self.num_edges
    }

    /// O(1) out-degree lookup for `node_id` without decoding target varints.
    #[inline]
    pub fn out_degree(&self, node_id: u32) -> Option<usize> {
        let u = node_id as usize;
        if u >= self.num_nodes {
            return None;
        }
        let start = self.row_edge_offsets.get(u)? as usize;
        let end = self.row_edge_offsets.get(u + 1)? as usize;
        Some(end.saturating_sub(start))
    }

    /// O(1) row lookup returning the outgoing edges of `node_id` without
    /// decompressing any unrelated rows.
    pub fn neighbors(&self, node_id: u32) -> Option<Vec<CsrEdge>> {
        let u = node_id as usize;
        if u >= self.num_nodes {
            return None;
        }
        let edge_start = self.row_edge_offsets.get(u)? as usize;
        let edge_end = self.row_edge_offsets.get(u + 1)? as usize;
        let degree = edge_end.checked_sub(edge_start)?;
        if degree == 0 {
            return Some(Vec::new());
        }
        let byte_start = self.row_byte_offsets.get(u)? as usize;
        let byte_end = self.row_byte_offsets.get(u + 1)? as usize;
        let slice = self.target_bytes.get(byte_start..byte_end)?;

        let mut cur = Cursor::new(slice);
        let mut out = Vec::new();
        out.try_reserve_exact(degree).ok()?;
        let mut prev = node_id as i64;
        for k in 0..degree {
            let zz = cur.read_varint_u64().ok()?;
            let delta = zigzag_decode_i64(zz);
            let target_i64 = prev.checked_add(delta)?;
            let target = u32::try_from(target_i64).ok()?;
            prev = target_i64;
            let kind_flags = self.edge_kind_flags.get(edge_start + k)? as u16;
            out.push(CsrEdge { target, kind_flags });
        }
        Some(out)
    }

    /// Deterministic binary encoding with magic header and trailing CRC32.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(32 + self.target_bytes.len());
        out.extend_from_slice(MAGIC_BCSR);
        out.push(FORMAT_VERSION);
        write_varint_u64(self.num_nodes as u64, &mut out);
        write_varint_u64(self.num_edges as u64, &mut out);
        self.row_edge_offsets.write_raw(&mut out);
        self.row_byte_offsets.write_raw(&mut out);
        write_varint_u64(self.target_bytes.len() as u64, &mut out);
        out.extend_from_slice(&self.target_bytes);
        self.edge_kind_flags.write_raw(&mut out);
        finalize_envelope(&mut out);
        out
    }

    /// Fail-closed deserialization verifying magic, version, CRC32, offset
    /// monotonicity/bounds, and every row's varint stream integrity.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SoaError> {
        let mut cur = verify_envelope(bytes, MAGIC_BCSR)?;
        let num_nodes = usize::try_from(cur.read_varint_u64()?)
            .map_err(|_| SoaError::CorruptData("num_nodes overflow"))?;
        let num_edges = usize::try_from(cur.read_varint_u64()?)
            .map_err(|_| SoaError::CorruptData("num_edges overflow"))?;

        let row_edge_offsets = DeltaBitPackedU32::read_raw(&mut cur)?;
        let row_byte_offsets = DeltaBitPackedU32::read_raw(&mut cur)?;
        let target_len = usize::try_from(cur.read_varint_u64()?)
            .map_err(|_| SoaError::CorruptData("target_bytes length overflow"))?;
        let target_slice = cur.read_bytes(target_len)?;
        let mut target_bytes = Vec::new();
        target_bytes
            .try_reserve_exact(target_len)
            .map_err(|_| SoaError::CorruptData("target_bytes allocation failed"))?;
        target_bytes.extend_from_slice(target_slice);
        let edge_kind_flags = BitPackedU32::read_raw(&mut cur)?;
        cur.ensure_eof()?;

        let expected_offsets = num_nodes
            .checked_add(1)
            .ok_or(SoaError::CorruptData("num_nodes + 1 overflow"))?;
        if row_edge_offsets.len() != expected_offsets {
            return Err(SoaError::LengthMismatch {
                expected: expected_offsets,
                actual: row_edge_offsets.len(),
            });
        }
        if row_byte_offsets.len() != expected_offsets {
            return Err(SoaError::LengthMismatch {
                expected: expected_offsets,
                actual: row_byte_offsets.len(),
            });
        }
        if edge_kind_flags.len() != num_edges {
            return Err(SoaError::LengthMismatch {
                expected: num_edges,
                actual: edge_kind_flags.len(),
            });
        }
        if !edge_kind_flags.is_empty() && edge_kind_flags.bit_width() > 16 {
            return Err(SoaError::ValueOutOfRange("edge_kind_flags"));
        }
        validate_u32_column_max(&edge_kind_flags, u16::MAX as u32, "edge_kind_flags")?;

        let num_edges_u32 = u32::try_from(num_edges)
            .map_err(|_| SoaError::CorruptData("num_edges exceeds u32"))?;
        let target_len_u32 = u32::try_from(target_bytes.len())
            .map_err(|_| SoaError::CorruptData("target_bytes exceeds u32"))?;

        // Verify offset monotonicity, boundary invariants, and per-row varint streams.
        if row_edge_offsets.get(0) != Some(0) {
            return Err(SoaError::CorruptData("row_edge_offsets[0] != 0"));
        }
        if row_byte_offsets.get(0) != Some(0) {
            return Err(SoaError::CorruptData("row_byte_offsets[0] != 0"));
        }
        if row_edge_offsets.get(num_nodes) != Some(num_edges_u32) {
            return Err(SoaError::CorruptData(
                "row_edge_offsets sentinel != num_edges",
            ));
        }
        if row_byte_offsets.get(num_nodes) != Some(target_len_u32) {
            return Err(SoaError::CorruptData(
                "row_byte_offsets sentinel != target_bytes.len()",
            ));
        }
        if num_edges == 0 && !target_bytes.is_empty() {
            return Err(SoaError::CorruptData(
                "non-empty target_bytes with zero edges",
            ));
        }

        // O(1) fast path for empty-edge graphs whose offset arrays are already proven
        // monotone (MonotoneDelta) or all-zero (Direct with bit_width == 0, min == 0).
        let edge_offsets_proven_zero = num_edges == 0
            && (row_edge_offsets.is_delta_encoded() || row_edge_offsets.bit_width() == 0);
        let byte_offsets_proven_zero = target_bytes.is_empty()
            && (row_byte_offsets.is_delta_encoded() || row_byte_offsets.bit_width() == 0);
        if edge_offsets_proven_zero && byte_offsets_proven_zero {
            return Ok(Self {
                num_nodes,
                num_edges,
                row_edge_offsets,
                row_byte_offsets,
                target_bytes,
                edge_kind_flags,
            });
        }

        let mut prev_e = 0usize;
        let mut prev_b = 0usize;
        for u in 0..num_nodes {
            let next_e = row_edge_offsets
                .get(u + 1)
                .ok_or(SoaError::CorruptData("missing row_edge_offset"))?
                as usize;
            let next_b = row_byte_offsets
                .get(u + 1)
                .ok_or(SoaError::CorruptData("missing row_byte_offset"))?
                as usize;
            if next_e < prev_e || next_b < prev_b || next_e > num_edges || next_b > target_bytes.len()
            {
                return Err(SoaError::CorruptData("non-monotone or out-of-bounds row offsets"));
            }
            let degree = next_e - prev_e;
            let row_slice = &target_bytes[prev_b..next_b];
            let mut rcur = Cursor::new(row_slice);
            let mut prev_target = u as i64;
            for _ in 0..degree {
                let zz = rcur.read_varint_u64()?;
                let delta = zigzag_decode_i64(zz);
                let next_target = prev_target
                    .checked_add(delta)
                    .ok_or(SoaError::CorruptData("target delta overflow"))?;
                if u32::try_from(next_target).is_err() {
                    return Err(SoaError::ValueOutOfRange("csr target"));
                }
                prev_target = next_target;
            }
            rcur.ensure_eof()?;
            prev_e = next_e;
            prev_b = next_b;
        }

        Ok(Self {
            num_nodes,
            num_edges,
            row_edge_offsets,
            row_byte_offsets,
            target_bytes,
            edge_kind_flags,
        })
    }
}
