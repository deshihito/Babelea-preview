//! Pure-Rust, zero-dependency CRC-32 (IEEE 802.3), Adler-32 (RFC 1950),
//! raw Deflate (RFC 1951), and Zlib (RFC 1950) decompression with strict
//! output-size bomb protection.
//!
//! Designed for `no_std + alloc` / `wasm32-unknown-unknown` portability with
//! zero external crates and zero `unsafe` code.

use core::error::Error;
use core::fmt;

/// Maximum Huffman code bit length permitted by RFC 1951.
const MAX_BITS: usize = 15;

/// Maximum number of literal/length symbols (0..=285 plus 286..=287 for fixed table).
const MAX_LITLEN_SYMS: usize = 288;

/// Maximum number of distance symbols (0..=29 plus 30..=31 for fixed table).
const MAX_DIST_SYMS: usize = 32;

/// Number of code-length alphabet symbols in dynamic Huffman headers.
const NUM_CL_SYMS: usize = 19;

/// Order of code-length alphabet symbols in RFC 1951 §3.2.7.
const CL_ORDER: [usize; NUM_CL_SYMS] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Base lengths for literal/length symbols 257..=285 (RFC 1951 §3.2.5).
const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

/// Extra bits for literal/length symbols 257..=285 (RFC 1951 §3.2.5).
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

/// Base distances for distance symbols 0..=29 (RFC 1951 §3.2.5).
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

/// Extra bits for distance symbols 0..=29 (RFC 1951 §3.2.5).
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Compile-time IEEE 802.3 CRC-32 lookup table (reflected polynomial `0xEDB8_8320`).
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (c & 1) != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            bit += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

/// Adler-32 prime modulus (`65521`, largest prime smaller than `2^16`).
const ADLER32_MOD: u32 = 65521;

/// Safe chunk size for deferred Adler-32 modulo reduction without `u32` overflow.
const ADLER32_NMAX: usize = 4096;

/// Errors returned by raw Deflate and Zlib decompression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeflateError {
    /// Input ended unexpectedly while reading a header, block, Huffman code, or trailer.
    UnexpectedEof,
    /// Reserved Deflate block type (`BTYPE = 3`) encountered.
    InvalidBlockType(u8),
    /// Stored block `LEN` and one's-complement `NLEN` did not match.
    InvalidStoredLength {
        /// Declared stored block length.
        len: u16,
        /// Declared one's-complement length.
        nlen: u16,
    },
    /// Malformed canonical Huffman tree or dynamic header metadata.
    InvalidHuffmanTree(&'static str),
    /// Bit sequence did not decode to any symbol in the active Huffman table.
    InvalidHuffmanCode,
    /// Reserved literal/length (`286`/`287`) or distance (`30`/`31`) symbol encountered.
    InvalidSymbol(u16),
    /// LZ77 back-reference distance was zero, exceeded the active sliding window, or exceeded the current output length.
    InvalidDistance {
        /// Decoded back-reference distance.
        distance: usize,
        /// Number of bytes already emitted to the output buffer.
        output_len: usize,
    },
    /// Decompressed output would exceed the caller-supplied `max_output_bytes` limit.
    OutputLimitExceeded {
        /// Configured maximum output size in bytes.
        max_output_bytes: usize,
    },
    /// Malformed RFC 1950 Zlib header (`CMF`/`FLG` method, window size, or check bits).
    InvalidZlibHeader(&'static str),
    /// RFC 1950 Zlib `FDICT` preset dictionary flag is set (unsupported).
    PresetDictionaryUnsupported,
    /// Trailing big-endian Adler-32 checksum did not match the decompressed payload.
    ChecksumMismatch {
        /// Checksum stored in the Zlib trailer.
        expected: u32,
        /// Checksum computed over the decompressed bytes.
        actual: u32,
    },
}

impl fmt::Display for DeflateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => write!(f, "unexpected end of deflate/zlib stream"),
            Self::InvalidBlockType(btype) => write!(f, "invalid deflate block type: {btype}"),
            Self::InvalidStoredLength { len, nlen } => {
                write!(f, "invalid stored block length: len={len:#06x}, nlen={nlen:#06x}")
            }
            Self::InvalidHuffmanTree(reason) => write!(f, "invalid Huffman tree: {reason}"),
            Self::InvalidHuffmanCode => write!(f, "invalid Huffman code in bitstream"),
            Self::InvalidSymbol(sym) => write!(f, "invalid reserved deflate symbol: {sym}"),
            Self::InvalidDistance {
                distance,
                output_len,
            } => write!(
                f,
                "invalid LZ77 back-reference distance {distance} (output length is {output_len})"
            ),
            Self::OutputLimitExceeded { max_output_bytes } => {
                write!(f, "decompressed output exceeded limit of {max_output_bytes} bytes")
            }
            Self::InvalidZlibHeader(reason) => write!(f, "invalid zlib header: {reason}"),
            Self::PresetDictionaryUnsupported => {
                write!(f, "zlib preset dictionary (FDICT) is not supported")
            }
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                "zlib Adler-32 checksum mismatch: expected {expected:#010x}, got {actual:#010x}"
            ),
        }
    }
}

impl Error for DeflateError {}

/// Computes the standard IEEE 802.3 / PNG / ZIP CRC-32 checksum over `data`.
#[must_use]
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = CRC32_TABLE[idx] ^ (crc >> 8);
    }
    !crc
}

/// Computes the RFC 1950 Adler-32 checksum over `data`.
#[must_use]
pub fn adler32(data: &[u8]) -> u32 {
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for chunk in data.chunks(ADLER32_NMAX) {
        for &b in chunk {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= ADLER32_MOD;
        s2 %= ADLER32_MOD;
    }
    (s2 << 16) | s1
}

/// LSB-first bitstream reader for RFC 1951 Deflate streams.
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn fill(&mut self, needed: u32) {
        while self.bits < needed && self.pos < self.data.len() {
            self.buf |= u64::from(self.data[self.pos]) << self.bits;
            self.bits += 8;
            self.pos += 1;
        }
    }

    #[inline]
    fn read_bits(&mut self, count: u8) -> Result<u16, DeflateError> {
        if count == 0 {
            return Ok(0);
        }
        let n = u32::from(count);
        self.fill(n);
        if self.bits < n {
            return Err(DeflateError::UnexpectedEof);
        }
        let mask = (1u64 << n) - 1;
        let value = (self.buf & mask) as u16;
        self.buf >>= n;
        self.bits -= n;
        Ok(value)
    }

    /// Discards any remaining bits in the current byte and rewinds any unread
    /// whole bytes still buffered.
    fn align_to_byte(&mut self) {
        let discard = self.bits % 8;
        self.buf >>= discard;
        self.bits -= discard;
        let unread_bytes = (self.bits / 8) as usize;
        self.pos -= unread_bytes;
        self.buf = 0;
        self.bits = 0;
    }

    /// Reads `count` byte-aligned bytes directly from the underlying slice.
    fn read_aligned_bytes(&mut self, count: usize) -> Result<&'a [u8], DeflateError> {
        self.align_to_byte();
        let end = self
            .pos
            .checked_add(count)
            .ok_or(DeflateError::UnexpectedEof)?;
        if end > self.data.len() {
            return Err(DeflateError::UnexpectedEof);
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    /// Returns the exact number of input bytes consumed once byte-aligned.
    fn consumed_bytes(&mut self) -> usize {
        self.align_to_byte();
        self.pos
    }
}

/// Canonical Huffman table supporting up to `MAX_BITS` (15) code lengths.
struct HuffmanTable {
    counts: [u16; MAX_BITS + 1],
    symbols: Vec<u16>,
}

impl HuffmanTable {
    /// Builds and validates a canonical Huffman table from symbol code lengths.
    fn from_lengths(
        lengths: &[u8],
        allow_empty: bool,
        allow_single_code: bool,
    ) -> Result<Self, DeflateError> {
        let mut counts = [0u16; MAX_BITS + 1];
        let mut total_nonzero: u16 = 0;

        for &len in lengths {
            let len_usize = usize::from(len);
            if len_usize > MAX_BITS {
                return Err(DeflateError::InvalidHuffmanTree(
                    "code length exceeds 15 bits",
                ));
            }
            if len_usize > 0 {
                counts[len_usize] += 1;
                total_nonzero += 1;
            }
        }

        if total_nonzero == 0 {
            if allow_empty {
                return Ok(Self {
                    counts,
                    symbols: Vec::new(),
                });
            }
            return Err(DeflateError::InvalidHuffmanTree("empty Huffman tree"));
        }

        // Validate Kraft inequality: check for over-subscribed or incomplete trees.
        let mut left: i32 = 1;
        for &count in counts.iter().skip(1) {
            left <<= 1;
            left -= i32::from(count);
            if left < 0 {
                return Err(DeflateError::InvalidHuffmanTree(
                    "over-subscribed Huffman tree",
                ));
            }
        }

        if left > 0 {
            let is_single_len1 = total_nonzero == 1 && counts[1] == 1;
            if !(allow_single_code && is_single_len1) {
                return Err(DeflateError::InvalidHuffmanTree("incomplete Huffman tree"));
            }
        }

        // Compute starting offsets per code length.
        let mut offsets = [0usize; MAX_BITS + 1];
        for len in 1..MAX_BITS {
            offsets[len + 1] = offsets[len] + usize::from(counts[len]);
        }

        let mut symbols = vec![0u16; usize::from(total_nonzero)];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offsets[usize::from(len)];
                symbols[idx] = sym as u16;
                offsets[usize::from(len)] += 1;
            }
        }

        Ok(Self { counts, symbols })
    }

    /// Decodes a single canonical Huffman symbol from `reader`.
    #[inline]
    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16, DeflateError> {
        let mut code: u32 = 0;
        let mut first: u32 = 0;
        let mut index: usize = 0;

        for len in 1..=MAX_BITS {
            code |= u32::from(reader.read_bits(1)?);
            let count = u32::from(self.counts[len]);
            if code < first + count {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }

        Err(DeflateError::InvalidHuffmanCode)
    }
}

/// Builds the RFC 1951 §3.2.6 fixed literal/length and distance Huffman tables.
fn fixed_huffman_tables() -> Result<(HuffmanTable, HuffmanTable), DeflateError> {
    let mut litlen_lengths = [0u8; MAX_LITLEN_SYMS];
    for len in &mut litlen_lengths[0..=143] {
        *len = 8;
    }
    for len in &mut litlen_lengths[144..=255] {
        *len = 9;
    }
    for len in &mut litlen_lengths[256..=279] {
        *len = 7;
    }
    for len in &mut litlen_lengths[280..=287] {
        *len = 8;
    }

    let dist_lengths = [5u8; MAX_DIST_SYMS];
    let litlen = HuffmanTable::from_lengths(&litlen_lengths, false, false)?;
    let dist = HuffmanTable::from_lengths(&dist_lengths, false, false)?;
    Ok((litlen, dist))
}

/// Decodes RFC 1951 §3.2.7 dynamic Huffman tables from `reader`.
fn decode_dynamic_tables(
    reader: &mut BitReader<'_>,
) -> Result<(HuffmanTable, HuffmanTable), DeflateError> {
    let hlit = usize::from(reader.read_bits(5)?) + 257;
    let hdist = usize::from(reader.read_bits(5)?) + 1;
    let hclen = usize::from(reader.read_bits(4)?) + 4;

    if hlit > 286 {
        return Err(DeflateError::InvalidHuffmanTree("HLIT exceeds 286"));
    }
    if hdist > 32 {
        return Err(DeflateError::InvalidHuffmanTree("HDIST exceeds 32"));
    }

    let mut cl_lengths = [0u8; NUM_CL_SYMS];
    for &slot in CL_ORDER.iter().take(hclen) {
        cl_lengths[slot] = reader.read_bits(3)? as u8;
    }

    let cl_table = HuffmanTable::from_lengths(&cl_lengths, false, true)?;

    let total_codes = hlit + hdist;
    let mut lengths = Vec::with_capacity(total_codes);

    while lengths.len() < total_codes {
        let sym = cl_table.decode(reader)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let prev = *lengths.last().ok_or(DeflateError::InvalidHuffmanTree(
                    "RLE code 16 with no previous code length",
                ))?;
                let repeat = usize::from(reader.read_bits(2)?) + 3;
                if lengths.len() + repeat > total_codes {
                    return Err(DeflateError::InvalidHuffmanTree(
                        "code-length RLE code 16 overflow",
                    ));
                }
                lengths.resize(lengths.len() + repeat, prev);
            }
            17 => {
                let repeat = usize::from(reader.read_bits(3)?) + 3;
                if lengths.len() + repeat > total_codes {
                    return Err(DeflateError::InvalidHuffmanTree(
                        "code-length RLE code 17 overflow",
                    ));
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            18 => {
                let repeat = usize::from(reader.read_bits(7)?) + 11;
                if lengths.len() + repeat > total_codes {
                    return Err(DeflateError::InvalidHuffmanTree(
                        "code-length RLE code 18 overflow",
                    ));
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            _ => return Err(DeflateError::InvalidSymbol(sym)),
        }
    }

    if lengths[256] == 0 {
        return Err(DeflateError::InvalidHuffmanTree(
            "missing end-of-block symbol 256",
        ));
    }

    let litlen = HuffmanTable::from_lengths(&lengths[..hlit], false, true)?;
    let dist = HuffmanTable::from_lengths(&lengths[hlit..], true, true)?;
    Ok((litlen, dist))
}

/// Decodes a single Huffman-compressed block (BTYPE 01 or 10) into `output`.
fn decode_huffman_block(
    reader: &mut BitReader<'_>,
    litlen: &HuffmanTable,
    dist: &HuffmanTable,
    output: &mut Vec<u8>,
    max_output_bytes: usize,
    max_window: usize,
) -> Result<(), DeflateError> {
    loop {
        let sym = litlen.decode(reader)?;
        if sym < 256 {
            if output.len() >= max_output_bytes {
                return Err(DeflateError::OutputLimitExceeded { max_output_bytes });
            }
            output.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else if sym <= 285 {
            let len_idx = usize::from(sym - 257);
            let length = usize::from(LEN_BASE[len_idx])
                + usize::from(reader.read_bits(LEN_EXTRA[len_idx])?);

            let dist_sym = dist.decode(reader)?;
            if dist_sym > 29 {
                return Err(DeflateError::InvalidSymbol(dist_sym));
            }
            let dist_idx = usize::from(dist_sym);
            let distance = usize::from(DIST_BASE[dist_idx])
                + usize::from(reader.read_bits(DIST_EXTRA[dist_idx])?);

            if distance == 0 || distance > max_window || distance > output.len() {
                return Err(DeflateError::InvalidDistance {
                    distance,
                    output_len: output.len(),
                });
            }

            let new_len = output
                .len()
                .checked_add(length)
                .ok_or(DeflateError::OutputLimitExceeded { max_output_bytes })?;
            if new_len > max_output_bytes {
                return Err(DeflateError::OutputLimitExceeded { max_output_bytes });
            }

            // Byte-by-byte copy handles overlapping LZ77 runs (distance < length).
            for _ in 0..length {
                let b = output[output.len() - distance];
                output.push(b);
            }
        } else {
            return Err(DeflateError::InvalidSymbol(sym));
        }
    }
}

/// Internal raw Deflate decompressor that also reports the exact number of
/// byte-aligned input bytes consumed.
fn inflate_raw_inner(
    input: &[u8],
    max_output_bytes: usize,
    max_window: usize,
) -> Result<(Vec<u8>, usize), DeflateError> {
    let mut reader = BitReader::new(input);
    let initial_cap = input.len().min(max_output_bytes).min(65_536);
    let mut output = Vec::with_capacity(initial_cap);

    loop {
        let bfinal = reader.read_bits(1)?;
        let btype = reader.read_bits(2)? as u8;

        match btype {
            0 => {
                // BTYPE 00: uncompressed stored block.
                let header = reader.read_aligned_bytes(4)?;
                let len = u16::from_le_bytes([header[0], header[1]]);
                let nlen = u16::from_le_bytes([header[2], header[3]]);
                if len != !nlen {
                    return Err(DeflateError::InvalidStoredLength { len, nlen });
                }
                let len_usize = usize::from(len);
                let new_len = output
                    .len()
                    .checked_add(len_usize)
                    .ok_or(DeflateError::OutputLimitExceeded { max_output_bytes })?;
                if new_len > max_output_bytes {
                    return Err(DeflateError::OutputLimitExceeded { max_output_bytes });
                }
                let raw = reader.read_aligned_bytes(len_usize)?;
                output.extend_from_slice(raw);
            }
            1 => {
                // BTYPE 01: fixed Huffman codes.
                let (litlen, dist) = fixed_huffman_tables()?;
                decode_huffman_block(
                    &mut reader,
                    &litlen,
                    &dist,
                    &mut output,
                    max_output_bytes,
                    max_window,
                )?;
            }
            2 => {
                // BTYPE 10: dynamic Huffman codes.
                let (litlen, dist) = decode_dynamic_tables(&mut reader)?;
                decode_huffman_block(
                    &mut reader,
                    &litlen,
                    &dist,
                    &mut output,
                    max_output_bytes,
                    max_window,
                )?;
            }
            other => return Err(DeflateError::InvalidBlockType(other)),
        }

        if bfinal != 0 {
            break;
        }
    }

    let consumed = reader.consumed_bytes();
    Ok((output, consumed))
}

/// Decompresses a raw RFC 1951 Deflate stream with a strict `max_output_bytes` cap.
///
/// Supports all three RFC 1951 block types (stored, fixed Huffman, dynamic Huffman)
/// and rejects any stream whose decompressed size would exceed `max_output_bytes`.
pub fn inflate_raw(input: &[u8], max_output_bytes: usize) -> Result<Vec<u8>, DeflateError> {
    let (output, _) = inflate_raw_inner(input, max_output_bytes, 32_768)?;
    Ok(output)
}

/// Decompresses an RFC 1950 Zlib stream with a strict `max_output_bytes` cap.
///
/// Validates the `CMF`/`FLG` header (compression method 8, `CINFO <= 7`, modulo-31
/// check bits), rejects preset dictionaries (`FDICT`), inflates the embedded RFC 1951
/// Deflate stream, and verifies the trailing big-endian Adler-32 checksum.
pub fn inflate_zlib(input: &[u8], max_output_bytes: usize) -> Result<Vec<u8>, DeflateError> {
    if input.len() < 6 {
        return Err(DeflateError::UnexpectedEof);
    }

    let cmf = input[0];
    let flg = input[1];

    let cm = cmf & 0x0F;
    if cm != 8 {
        return Err(DeflateError::InvalidZlibHeader(
            "unsupported compression method (expected 8)",
        ));
    }

    let cinfo = cmf >> 4;
    if cinfo > 7 {
        return Err(DeflateError::InvalidZlibHeader(
            "window size CINFO exceeds 7",
        ));
    }

    if ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
        return Err(DeflateError::InvalidZlibHeader(
            "CMF/FLG check bits failed",
        ));
    }

    if (flg & 0x20) != 0 {
        return Err(DeflateError::PresetDictionaryUnsupported);
    }

    let max_window = 1usize << (usize::from(cinfo) + 8);
    let (output, consumed) = inflate_raw_inner(&input[2..], max_output_bytes, max_window)?;

    let trailer_start = 2 + consumed;
    let trailer_end = trailer_start
        .checked_add(4)
        .ok_or(DeflateError::UnexpectedEof)?;
    if trailer_end > input.len() {
        return Err(DeflateError::UnexpectedEof);
    }

    let expected = u32::from_be_bytes([
        input[trailer_start],
        input[trailer_start + 1],
        input[trailer_start + 2],
        input[trailer_start + 3],
    ]);
    let actual = adler32(&output);
    if actual != expected {
        return Err(DeflateError::ChecksumMismatch { expected, actual });
    }

    Ok(output)
}

/// Encodes `data` into a deterministic RFC 1950 Zlib stream using RFC 1951
/// uncompressed stored blocks (`BTYPE = 00`).
///
/// Useful for deterministic round-trip testing and zero-dependency Zlib framing.
#[must_use]
pub fn deflate_stored_zlib(data: &[u8]) -> Vec<u8> {
    let max_chunk = usize::from(u16::MAX);
    let num_blocks = if data.is_empty() {
        1
    } else {
        data.len().div_ceil(max_chunk)
    };
    let mut out = Vec::with_capacity(2 + data.len() + num_blocks * 5 + 4);

    // Zlib header: CMF = 0x78 (CM=8, CINFO=7), FLG = 0x01 (FCHECK=1, 0x7801 % 31 == 0).
    out.push(0x78);
    out.push(0x01);

    if data.is_empty() {
        out.push(0x01); // BFINAL = 1, BTYPE = 00
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(!0u16).to_le_bytes());
    } else {
        for (idx, chunk) in data.chunks(max_chunk).enumerate() {
            let is_final = idx + 1 == num_blocks;
            out.push(if is_final { 0x01 } else { 0x00 });
            let len = chunk.len() as u16;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(chunk);
        }
    }

    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}
