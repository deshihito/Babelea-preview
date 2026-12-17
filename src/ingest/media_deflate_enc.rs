//! Pure-Rust, zero-dependency, 100% deterministic RFC 1951 Deflate and
//! RFC 1950 Zlib compressing encoder.
//!
//! Combines a deterministic LZ77 hash-chain matcher (with lazy matching) and
//! RFC 1951 §3.2.6 Fixed Huffman coding, with automatic per-block fallback to
//! uncompressed Stored blocks (`BTYPE = 00`) whenever a block is incompressible.
//!
//! Designed for `no_std + alloc` / `wasm32-unknown-unknown` portability with
//! zero external crates, zero `unsafe` code, and no randomized hash maps so
//! output is guaranteed byte-for-byte identical across runs and platforms.

pub use crate::ingest::media_deflate::{
    adler32, crc32, inflate_raw, inflate_zlib, DeflateError,
};

/// RFC 1951 maximum sliding-window distance (32 KiB).
const WINDOW_SIZE: usize = 32_768;

/// Bitmask for indexing into the circular `prev` chain table (`WINDOW_SIZE - 1`).
const WINDOW_MASK: usize = WINDOW_SIZE - 1;

/// Number of bits in the 3-byte LZ77 hash table index (`32_768` buckets).
const HASH_BITS: u32 = 15;

/// Number of buckets in the deterministic LZ77 hash table.
const HASH_SIZE: usize = 1 << HASH_BITS;

/// Sentinel indicating the end of a hash chain.
const NO_POS: usize = usize::MAX;

/// RFC 1951 minimum LZ77 match length.
const MIN_MATCH_LIMIT: usize = 3;

/// RFC 1951 maximum LZ77 match length.
const MAX_MATCH_LIMIT: usize = 258;

/// Maximum uncompressed payload bytes permitted in a single stored block.
const MAX_STORED_BLOCK: usize = u16::MAX as usize;

/// Base lengths for literal/length symbols `257..=285` (RFC 1951 §3.2.5).
const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

/// Extra bit counts for literal/length symbols `257..=285` (RFC 1951 §3.2.5).
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

/// Base distances for distance symbols `0..=29` (RFC 1951 §3.2.5).
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

/// Extra bit counts for distance symbols `0..=29` (RFC 1951 §3.2.5).
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Reverses the lowest `len` bits of `code` so an MSB-first canonical Huffman
/// codeword can be emitted directly into an LSB-first Deflate bitstream.
const fn reverse_bits(mut code: u16, len: u8) -> u16 {
    let mut rev = 0u16;
    let mut i = 0u8;
    while i < len {
        rev = (rev << 1) | (code & 1);
        code >>= 1;
        i += 1;
    }
    rev
}

/// Precomputed bit-reversed Fixed Huffman codes `(rev_code, bit_len)` for
/// literal/length symbols `0..=285` (RFC 1951 §3.2.6).
const FIXED_LITLEN: [(u16, u8); 286] = {
    let mut table = [(0u16, 0u8); 286];
    let mut sym = 0usize;
    while sym <= 143 {
        let code = 0x030u16 + sym as u16;
        table[sym] = (reverse_bits(code, 8), 8);
        sym += 1;
    }
    while sym <= 255 {
        let code = 0x190u16 + (sym as u16 - 144);
        table[sym] = (reverse_bits(code, 9), 9);
        sym += 1;
    }
    while sym <= 279 {
        let code = sym as u16 - 256;
        table[sym] = (reverse_bits(code, 7), 7);
        sym += 1;
    }
    while sym <= 285 {
        let code = 0x0C0u16 + (sym as u16 - 280);
        table[sym] = (reverse_bits(code, 8), 8);
        sym += 1;
    }
    table
};

/// Precomputed bit-reversed 5-bit Fixed Huffman distance codes for symbols `0..=29`.
const FIXED_DIST: [u16; 30] = {
    let mut table = [0u16; 30];
    let mut sym = 0usize;
    while sym < 30 {
        table[sym] = reverse_bits(sym as u16, 5);
        sym += 1;
    }
    table
};

/// Precomputed mapping from match length (`3..=258`) to `(symbol, extra_bits, extra_value)`.
const LEN_ENCODE_TABLE: [(u16, u8, u8); MAX_MATCH_LIMIT + 1] = {
    let mut table = [(0u16, 0u8, 0u8); MAX_MATCH_LIMIT + 1];
    let mut i = 0usize;
    while i < 29 {
        let base = LEN_BASE[i] as usize;
        let extra = LEN_EXTRA[i];
        let next_base = if i + 1 < 29 {
            LEN_BASE[i + 1] as usize
        } else {
            MAX_MATCH_LIMIT + 1
        };
        let mut len = base;
        while len < next_base {
            table[len] = (257 + i as u16, extra, (len - base) as u8);
            len += 1;
        }
        i += 1;
    }
    table
};

/// Maps an LZ77 back-reference distance (`1..=32_768`) to
/// `(dist_symbol, extra_bits, extra_value)`.
#[inline]
fn encode_distance(dist: usize) -> (u8, u8, u16) {
    debug_assert!((1..=WINDOW_SIZE).contains(&dist));
    let d = dist as u16;
    // Binary search over the 30-entry monotonic `DIST_BASE` table.
    let mut lo = 0usize;
    let mut hi = DIST_BASE.len();
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if DIST_BASE[mid] <= d {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo as u8, DIST_EXTRA[lo], d - DIST_BASE[lo])
}

/// Configuration parameters for RFC 1951 Deflate and RFC 1950 Zlib compression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeflateConfig {
    /// Maximum number of hash-chain entries inspected at each input position.
    ///
    /// Higher values improve compression ratio at the cost of CPU time; `0`
    /// disables LZ77 matching (falling back to stored blocks when smaller).
    pub max_chain_len: usize,
    /// Minimum LZ77 match length in bytes (clamped to `3..=258`).
    pub min_match: usize,
    /// Maximum uncompressed bytes per Deflate block (clamped to `1..=65_535`).
    pub max_block_bytes: usize,
}

impl Default for DeflateConfig {
    fn default() -> Self {
        Self {
            max_chain_len: 64,
            min_match: MIN_MATCH_LIMIT,
            max_block_bytes: MAX_STORED_BLOCK,
        }
    }
}

/// Token emitted by the LZ77 tokenizer for a single Deflate block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Token {
    Literal(u8),
    Match { length: u16, distance: u16 },
}

/// LSB-first bitstream writer for RFC 1951 Deflate streams.
struct BitWriter<'a> {
    out: &'a mut Vec<u8>,
    buf: u64,
    bits: u32,
}

impl<'a> BitWriter<'a> {
    fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, value: u32, count: u8) {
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

    #[inline]
    fn align_to_byte(&mut self) {
        if self.bits > 0 {
            self.out.push((self.buf & 0xFF) as u8);
            self.buf = 0;
            self.bits = 0;
        }
    }

    fn write_stored_block(&mut self, block: &[u8], is_final: bool) {
        debug_assert!(block.len() <= MAX_STORED_BLOCK);
        self.write_bits(u32::from(is_final), 1);
        self.write_bits(0b00, 2);
        self.align_to_byte();
        let len = block.len() as u16;
        self.out.extend_from_slice(&len.to_le_bytes());
        self.out.extend_from_slice(&(!len).to_le_bytes());
        self.out.extend_from_slice(block);
    }

    fn write_fixed_block(&mut self, tokens: &[Token], is_final: bool) {
        self.write_bits(u32::from(is_final), 1);
        self.write_bits(0b01, 2);
        for &tok in tokens {
            match tok {
                Token::Literal(b) => {
                    let (rev_code, bit_len) = FIXED_LITLEN[usize::from(b)];
                    self.write_bits(u32::from(rev_code), bit_len);
                }
                Token::Match { length, distance } => {
                    let (len_sym, len_extra_bits, len_extra_val) =
                        LEN_ENCODE_TABLE[usize::from(length)];
                    let (rev_code, bit_len) = FIXED_LITLEN[usize::from(len_sym)];
                    self.write_bits(u32::from(rev_code), bit_len);
                    self.write_bits(u32::from(len_extra_val), len_extra_bits);

                    let (dist_sym, dist_extra_bits, dist_extra_val) =
                        encode_distance(usize::from(distance));
                    self.write_bits(u32::from(FIXED_DIST[usize::from(dist_sym)]), 5);
                    self.write_bits(u32::from(dist_extra_val), dist_extra_bits);
                }
            }
        }
        // End-of-block symbol 256.
        let (eob_code, eob_len) = FIXED_LITLEN[256];
        self.write_bits(u32::from(eob_code), eob_len);
    }

    fn finish(mut self) {
        self.align_to_byte();
    }
}

/// Deterministic multiplicative hash over 3 consecutive bytes.
#[inline]
fn hash3(data: &[u8], pos: usize) -> usize {
    let v = (u32::from(data[pos]) << 16)
        | (u32::from(data[pos + 1]) << 8)
        | u32::from(data[pos + 2]);
    ((v.wrapping_mul(0x1E35_A7BD)) >> (32 - HASH_BITS)) as usize
}

/// Deterministic LZ77 hash-chain matcher backed by fixed-size `Vec` tables.
struct HashChain {
    head: Vec<usize>,
    prev: Vec<usize>,
}

impl HashChain {
    fn new() -> Self {
        Self {
            head: vec![NO_POS; HASH_SIZE],
            prev: vec![NO_POS; WINDOW_SIZE],
        }
    }

    /// Inserts position `pos` into its 3-byte hash chain and returns the
    /// previous head of that chain.
    #[inline]
    fn insert(&mut self, data: &[u8], pos: usize) -> usize {
        if pos + 3 > data.len() {
            return NO_POS;
        }
        let h = hash3(data, pos);
        let prev_head = self.head[h];
        self.prev[pos & WINDOW_MASK] = prev_head;
        self.head[h] = pos;
        prev_head
    }

    /// Searches the hash chain starting at `first_cand` for the longest match
    /// at `pos` within `block_end` and the 32 KiB sliding window.
    ///
    /// Ties are broken deterministically in favor of the nearest (most recent)
    /// match, which minimizes distance extra bits.
    fn find_best_match(
        &self,
        data: &[u8],
        pos: usize,
        block_end: usize,
        first_cand: usize,
        min_match: usize,
        max_chain_len: usize,
    ) -> Option<(usize, usize)> {
        if max_chain_len == 0 || pos + min_match > block_end {
            return None;
        }

        let max_len = (block_end - pos).min(MAX_MATCH_LIMIT);
        let mut best_len = min_match - 1;
        let mut best_dist = 0usize;
        let mut cand = first_cand;
        let mut steps = 0usize;

        while cand != NO_POS && steps < max_chain_len {
            let dist = pos - cand;
            if dist == 0 || dist > WINDOW_SIZE {
                break;
            }
            steps += 1;

            // Quick reject on the byte at `best_len` and the first byte before scanning.
            if data[cand + best_len] == data[pos + best_len] && data[cand] == data[pos] {
                let mut mlen = 1usize;
                while mlen < max_len && data[cand + mlen] == data[pos + mlen] {
                    mlen += 1;
                }
                if mlen > best_len {
                    best_len = mlen;
                    best_dist = dist;
                    if best_len == max_len {
                        break;
                    }
                }
            }

            let next = self.prev[cand & WINDOW_MASK];
            if next >= cand {
                break;
            }
            cand = next;
        }

        if best_len >= min_match {
            Some((best_len, best_dist))
        } else {
            None
        }
    }
}

/// Computes the exact bit length of a Fixed Huffman block (header + tokens + EOB).
fn fixed_block_bits(tokens: &[Token]) -> usize {
    let mut bits = 3usize; // BFINAL (1) + BTYPE=01 (2)
    for &tok in tokens {
        match tok {
            Token::Literal(b) => {
                bits += usize::from(FIXED_LITLEN[usize::from(b)].1);
            }
            Token::Match { length, distance } => {
                let (len_sym, len_extra_bits, _) = LEN_ENCODE_TABLE[usize::from(length)];
                let (_, dist_extra_bits, _) = encode_distance(usize::from(distance));
                bits += usize::from(FIXED_LITLEN[usize::from(len_sym)].1)
                    + usize::from(len_extra_bits)
                    + 5
                    + usize::from(dist_extra_bits);
            }
        }
    }
    bits += usize::from(FIXED_LITLEN[256].1); // EOB symbol 256 (7 bits)
    bits
}

/// Computes the exact bit length of a Stored block given the current bit offset
/// (`0..8`) in the output byte.
fn stored_block_bits(block_len: usize, current_bits: u32) -> usize {
    let after_header = (usize::from(current_bits as u8) + 3) % 8;
    let pad_bits = (8 - after_header) % 8;
    3 + pad_bits + 32 + block_len * 8
}

/// Encodes `data` as a raw RFC 1951 Deflate stream directly into `out`.
fn deflate_raw_into(data: &[u8], cfg: &DeflateConfig, out: &mut Vec<u8>) {
    let min_match = cfg.min_match.clamp(MIN_MATCH_LIMIT, MAX_MATCH_LIMIT);
    let max_block_bytes = cfg.max_block_bytes.clamp(1, MAX_STORED_BLOCK);
    let max_chain_len = cfg.max_chain_len;

    let mut writer = BitWriter::new(out);

    if data.is_empty() {
        // Empty Fixed Huffman block: 3-bit header + 7-bit EOB = 2 bytes total.
        writer.write_fixed_block(&[], true);
        writer.finish();
        return;
    }

    let mut chain = HashChain::new();
    let mut tokens: Vec<Token> = Vec::with_capacity(max_block_bytes.min(4096));

    let mut block_start = 0usize;
    while block_start < data.len() {
        let block_end = (block_start + max_block_bytes).min(data.len());
        let is_final = block_end == data.len();
        tokens.clear();

        let mut pos = block_start;
        while pos < block_end {
            let prev_head = chain.insert(data, pos);
            let best = chain.find_best_match(
                data,
                pos,
                block_end,
                prev_head,
                min_match,
                max_chain_len,
            );

            if let Some((mut mlen, mut mdist)) = best {
                // Lazy matching: check if pos + 1 yields a strictly longer match.
                if mlen < MAX_MATCH_LIMIT && pos + 1 + min_match <= block_end {
                    let next_head = chain.insert(data, pos + 1);
                    if let Some((next_len, next_dist)) = chain.find_best_match(
                        data,
                        pos + 1,
                        block_end,
                        next_head,
                        min_match,
                        max_chain_len / 2,
                    ) {
                        if next_len > mlen {
                            tokens.push(Token::Literal(data[pos]));
                            pos += 1;
                            mlen = next_len;
                            mdist = next_dist;
                        } else {
                            // `pos + 1` was already inserted into the hash chain above.
                            tokens.push(Token::Match {
                                length: mlen as u16,
                                distance: mdist as u16,
                            });
                            for skip in (pos + 2)..(pos + mlen) {
                                chain.insert(data, skip);
                            }
                            pos += mlen;
                            continue;
                        }
                    } else {
                        // `pos + 1` was already inserted into the hash chain above.
                        tokens.push(Token::Match {
                            length: mlen as u16,
                            distance: mdist as u16,
                        });
                        for skip in (pos + 2)..(pos + mlen) {
                            chain.insert(data, skip);
                        }
                        pos += mlen;
                        continue;
                    }
                }

                tokens.push(Token::Match {
                    length: mlen as u16,
                    distance: mdist as u16,
                });
                for skip in (pos + 1)..(pos + mlen) {
                    chain.insert(data, skip);
                }
                pos += mlen;
            } else {
                tokens.push(Token::Literal(data[pos]));
                pos += 1;
            }
        }

        let fixed_bits = fixed_block_bits(&tokens);
        let stored_bits = stored_block_bits(block_end - block_start, writer.bits);
        let use_fixed = if is_final {
            // For the final block, both encodings flush to a byte boundary.
            (usize::from(writer.bits as u8) + fixed_bits).div_ceil(8)
                <= (usize::from(writer.bits as u8) + stored_bits) / 8
        } else {
            fixed_bits <= stored_bits
        };

        if use_fixed {
            writer.write_fixed_block(&tokens, is_final);
        } else {
            writer.write_stored_block(&data[block_start..block_end], is_final);
        }

        block_start = block_end;
    }

    writer.finish();
}

/// Compresses `data` into a deterministic raw RFC 1951 Deflate stream using
/// [`DeflateConfig::default`].
#[must_use]
pub fn deflate_raw(data: &[u8]) -> Vec<u8> {
    deflate_raw_with_config(data, &DeflateConfig::default())
}

/// Compresses `data` into a deterministic raw RFC 1951 Deflate stream using
/// the provided [`DeflateConfig`].
#[must_use]
pub fn deflate_raw_with_config(data: &[u8], cfg: &DeflateConfig) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len().min(65_536) + 16);
    deflate_raw_into(data, cfg, &mut out);
    out
}

/// Compresses `data` into a deterministic RFC 1950 Zlib stream using
/// [`DeflateConfig::default`].
///
/// Emits a standard 2-byte Zlib header (`0x78 0x9C`: Deflate, 32 KiB window,
/// default compression level), the compressed RFC 1951 payload, and the
/// trailing big-endian Adler-32 checksum computed via [`adler32`].
#[must_use]
pub fn deflate_zlib(data: &[u8]) -> Vec<u8> {
    deflate_zlib_with_config(data, &DeflateConfig::default())
}

/// Compresses `data` into a deterministic RFC 1950 Zlib stream using the
/// provided [`DeflateConfig`].
#[must_use]
pub fn deflate_zlib_with_config(data: &[u8], cfg: &DeflateConfig) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len().min(65_536) + 22);
    // RFC 1950 header: CMF = 0x78 (CM=8, CINFO=7), FLG = 0x9C (FLEVEL=2, FCHECK=28).
    // (0x78 << 8 | 0x9C) = 30876 = 996 * 31.
    out.push(0x78);
    out.push(0x9C);
    deflate_raw_into(data, cfg, &mut out);
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distance_encoding_covers_full_32k_window() {
        for dist in 1..=WINDOW_SIZE {
            let (sym, extra_bits, extra_val) = encode_distance(dist);
            let idx = usize::from(sym);
            assert!(idx < DIST_BASE.len());
            assert_eq!(extra_bits, DIST_EXTRA[idx]);
            assert!(u32::from(extra_val) < (1u32 << extra_bits));
            let decoded = usize::from(DIST_BASE[idx]) + usize::from(extra_val);
            assert_eq!(decoded, dist);
        }
    }

    #[test]
    fn length_encoding_covers_full_range() {
        for (len, &(sym, extra_bits, extra_val)) in LEN_ENCODE_TABLE
            .iter()
            .enumerate()
            .skip(MIN_MATCH_LIMIT)
        {
            let idx = usize::from(sym - 257);
            assert!(idx < LEN_BASE.len());
            assert_eq!(extra_bits, LEN_EXTRA[idx]);
            assert!(u32::from(extra_val) < (1u32 << extra_bits));
            let decoded = usize::from(LEN_BASE[idx]) + usize::from(extra_val);
            assert_eq!(decoded, len);
        }
    }

    #[test]
    fn zlib_header_check_bits_are_valid() {
        let z = deflate_zlib(b"hello");
        assert_eq!(z[0], 0x78);
        assert_eq!(z[1], 0x9C);
        assert_eq!(((u16::from(z[0]) << 8) | u16::from(z[1])) % 31, 0);
    }
}
