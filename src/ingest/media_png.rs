//! Self-contained, zero-dependency pure-Rust PNG decoder for Babelea multimodal ingest.
//!
//! Supports 8-bit non-interlaced Grayscale (`color_type = 0`), RGB (`color_type = 2`),
//! and RGBA (`color_type = 6`) PNG images with:
//! - Full 8-byte PNG signature and chunk framing validation
//! - IEEE 802.3 CRC32 verification over every chunk's `type || data`
//! - RFC 1950 Zlib header + Adler-32 checksum verification
//! - RFC 1951 DEFLATE decompression (stored, fixed Huffman, and dynamic Huffman blocks)
//! - Hard pixel (`MAX_PNG_PIXELS`), chunk (`MAX_PNG_CHUNK`), and inflated byte limits
//!   against decompression bombs and integer overflow
//! - All 5 PNG scanline unfilters (`None`, `Sub`, `Up`, `Average`, `Paeth`)
//! - Direct bridge to Phase 16's deterministic 8x8 visual patch tokenizer
//!   ([`encode_rgb_image_patches`]) via [`png_to_visual_tokens`].

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::fact::TokenId;
use crate::ingest::media_deflate::{self, crc32, inflate_zlib, DeflateError};
use crate::tokenizer::multimodal::encode_rgb_image_patches;

/// Standard 8-byte PNG file signature (`\x89PNG\r\n\x1a\n`).
pub const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Maximum permitted pixel count (`4096 * 4096 = 16_777_216`) to prevent OOM.
pub const MAX_PNG_PIXELS: usize = 16_777_216;

/// Maximum permitted length of a single PNG chunk payload (64 MiB).
pub const MAX_PNG_CHUNK: usize = 64 * 1024 * 1024;

/// Maximum permitted total concatenated `IDAT` compressed payload (64 MiB).
pub const MAX_PNG_IDAT_BYTES: usize = 64 * 1024 * 1024;

/// Supported 8-bit PNG color types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PngColorType {
    /// 8-bit grayscale (`color_type = 0`, 1 byte per pixel).
    Grayscale = 0,
    /// 8-bit RGB (`color_type = 2`, 3 bytes per pixel).
    Rgb = 2,
    /// 8-bit RGBA (`color_type = 6`, 4 bytes per pixel).
    Rgba = 6,
}

impl PngColorType {
    /// Returns the number of bytes per pixel for an 8-bit image of this color type.
    #[inline]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Grayscale => 1,
            Self::Rgb => 3,
            Self::Rgba => 4,
        }
    }
}

/// Decoded PNG image normalized to tightly packed RGB24 (`width * height * 3` bytes).
///
/// Grayscale pixels are replicated across `(g, g, g)`. RGBA pixels retain `(r, g, b)`
/// and drop the alpha channel deterministically.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PngImage {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Row-major RGB24 pixel buffer (`rgb24.len() == width as usize * height as usize * 3`).
    pub rgb24: Vec<u8>,
}

/// Errors returned by [`decode_png`] and [`png_to_visual_tokens`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PngDecodeError {
    /// Input does not begin with the 8-byte PNG signature.
    InvalidSignature,
    /// Input ended unexpectedly while reading a chunk header, payload, or CRC.
    TruncatedChunk,
    /// A chunk declared a payload length exceeding [`MAX_PNG_CHUNK`] or `i32::MAX`.
    ChunkTooLarge {
        /// Declared chunk payload length.
        length: usize,
        /// Configured maximum chunk length.
        max: usize,
    },
    /// Chunk CRC32 did not match the computed IEEE 802.3 CRC32 over `type || data`.
    CrcMismatch {
        /// Four-byte ASCII chunk type.
        chunk_type: [u8; 4],
        /// CRC32 stored in the file.
        expected: u32,
        /// CRC32 computed from chunk type and payload.
        actual: u32,
    },
    /// First chunk was not `IHDR`, or no `IHDR` chunk was present.
    MissingIhdr,
    /// More than one `IHDR` chunk appeared in the stream.
    DuplicateIhdr,
    /// `IHDR` payload length was not 13 bytes.
    InvalidIhdrLength(usize),
    /// Image width or height was zero.
    ZeroDimensions,
    /// Image pixel count (`width * height`) exceeded [`MAX_PNG_PIXELS`].
    TooManyPixels {
        /// Declared image width.
        width: u32,
        /// Declared image height.
        height: u32,
        /// Maximum allowed pixels.
        max: usize,
    },
    /// Bit depth was not 8.
    UnsupportedBitDepth(u8),
    /// Color type was not Grayscale (`0`), RGB (`2`), or RGBA (`6`).
    UnsupportedColorType(u8),
    /// `IHDR` compression method was not `0` (DEFLATE).
    UnsupportedCompressionMethod(u8),
    /// `IHDR` filter method was not `0` (adaptive filtering).
    UnsupportedFilterMethod(u8),
    /// `IHDR` interlace method was not `0` (non-interlaced).
    UnsupportedInterlaceMethod(u8),
    /// Stream contained no `IDAT` chunks.
    MissingIdat,
    /// Non-consecutive `IDAT` chunks appeared after another chunk separated them.
    NonConsecutiveIdat,
    /// Stream ended without an `IEND` chunk.
    MissingIend,
    /// `IEND` chunk had a non-zero payload length.
    InvalidIendLength(usize),
    /// Total concatenated `IDAT` payload exceeded [`MAX_PNG_IDAT_BYTES`].
    IdatTooLarge {
        /// Accumulated compressed byte count.
        total: usize,
        /// Configured maximum compressed `IDAT` byte count.
        max: usize,
    },
    /// RFC 1950 Zlib header failed CM/CINFO/FCHECK validation or was truncated.
    InvalidZlibHeader,
    /// RFC 1950 Zlib stream requested a preset dictionary (`FDICT = 1`), which PNG forbids.
    PresetDictionaryUnsupported,
    /// RFC 1951 DEFLATE stream was malformed or truncated.
    InvalidDeflateStream(&'static str),
    /// Decompressed byte count exceeded `height * (1 + width * bpp)` (decompression bomb).
    InflateLimitExceeded {
        /// Hard maximum inflated byte limit for this image.
        limit: usize,
    },
    /// Trailing RFC 1950 Adler-32 checksum did not match the inflated scanline data.
    Adler32Mismatch {
        /// Adler-32 stored in the Zlib trailer.
        expected: u32,
        /// Adler-32 computed over inflated bytes.
        actual: u32,
    },
    /// Inflated byte count did not exactly equal `height * (1 + width * bpp)`.
    UnexpectedInflatedLength {
        /// Exact expected byte length.
        expected: usize,
        /// Actual inflated byte length.
        actual: usize,
    },
    /// A scanline began with a filter byte outside `0..=4`.
    InvalidScanlineFilter(u8),
    /// Unknown or unsupported critical PNG chunk encountered (uppercase first byte).
    UnsupportedCriticalChunk([u8; 4]),
    /// Checked size arithmetic overflowed `usize`.
    ArithmeticOverflow,
}

impl fmt::Display for PngDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSignature => write!(f, "invalid PNG signature"),
            Self::TruncatedChunk => write!(f, "truncated PNG chunk"),
            Self::ChunkTooLarge { length, max } => {
                write!(f, "PNG chunk length {length} exceeds maximum {max}")
            }
            Self::CrcMismatch {
                chunk_type,
                expected,
                actual,
            } => write!(
                f,
                "PNG CRC32 mismatch in chunk {:?}: expected 0x{expected:08x}, got 0x{actual:08x}",
                chunk_type
            ),
            Self::MissingIhdr => write!(f, "missing IHDR chunk"),
            Self::DuplicateIhdr => write!(f, "duplicate IHDR chunk"),
            Self::InvalidIhdrLength(len) => {
                write!(f, "invalid IHDR chunk length {len} (expected 13)")
            }
            Self::ZeroDimensions => write!(f, "PNG width and height must be non-zero"),
            Self::TooManyPixels { width, height, max } => write!(
                f,
                "PNG dimensions {width}x{height} exceed maximum {max} pixels"
            ),
            Self::UnsupportedBitDepth(d) => write!(f, "unsupported PNG bit depth {d} (only 8-bit)"),
            Self::UnsupportedColorType(c) => {
                write!(f, "unsupported PNG color type {c} (only 0, 2, 6)")
            }
            Self::UnsupportedCompressionMethod(m) => {
                write!(f, "unsupported PNG compression method {m}")
            }
            Self::UnsupportedFilterMethod(m) => write!(f, "unsupported PNG filter method {m}"),
            Self::UnsupportedInterlaceMethod(m) => {
                write!(f, "unsupported PNG interlace method {m} (only non-interlaced)")
            }
            Self::MissingIdat => write!(f, "missing IDAT chunk"),
            Self::NonConsecutiveIdat => write!(f, "non-consecutive IDAT chunks"),
            Self::MissingIend => write!(f, "missing IEND chunk"),
            Self::InvalidIendLength(len) => {
                write!(f, "invalid IEND chunk length {len} (expected 0)")
            }
            Self::IdatTooLarge { total, max } => {
                write!(f, "total IDAT size {total} exceeds maximum {max}")
            }
            Self::InvalidZlibHeader => write!(f, "invalid RFC 1950 Zlib header"),
            Self::PresetDictionaryUnsupported => {
                write!(f, "Zlib preset dictionary (FDICT) is not supported")
            }
            Self::InvalidDeflateStream(msg) => write!(f, "invalid DEFLATE stream: {msg}"),
            Self::InflateLimitExceeded { limit } => {
                write!(f, "DEFLATE output exceeded maximum limit of {limit} bytes")
            }
            Self::Adler32Mismatch { expected, actual } => write!(
                f,
                "Zlib Adler-32 mismatch: expected 0x{expected:08x}, got 0x{actual:08x}"
            ),
            Self::UnexpectedInflatedLength { expected, actual } => write!(
                f,
                "unexpected inflated scanline length: expected {expected}, got {actual}"
            ),
            Self::InvalidScanlineFilter(filter) => {
                write!(f, "invalid PNG scanline filter byte {filter}")
            }
            Self::UnsupportedCriticalChunk(chunk_type) => {
                write!(f, "unsupported critical PNG chunk {:?}", chunk_type)
            }
            Self::ArithmeticOverflow => write!(f, "arithmetic overflow while computing PNG bounds"),
        }
    }
}

impl core::error::Error for PngDecodeError {}

/// Compute IEEE 802.3 CRC32 over a single byte slice via [`crate::ingest::media_deflate::crc32`].
#[inline]
pub fn crc32_ieee(data: &[u8]) -> u32 {
    crc32(data)
}

/// Compute RFC 1950 Adler-32 checksum over `data` via [`crate::ingest::media_deflate::adler32`].
#[inline]
pub fn adler32(data: &[u8]) -> u32 {
    media_deflate::adler32(data)
}

/// Decoded `IHDR` metadata.
struct Ihdr {
    width: u32,
    height: u32,
    color_type: PngColorType,
}

fn parse_ihdr(data: &[u8], max_pixels: u64) -> Result<Ihdr, PngDecodeError> {
    if data.len() != 13 {
        return Err(PngDecodeError::InvalidIhdrLength(data.len()));
    }
    let width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
    let height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
    let bit_depth = data[8];
    let color_type_raw = data[9];
    let compression = data[10];
    let filter = data[11];
    let interlace = data[12];

    if width == 0 || height == 0 {
        return Err(PngDecodeError::ZeroDimensions);
    }
    let effective_max_u64 = max_pixels.min(MAX_PNG_PIXELS as u64);
    let effective_max = effective_max_u64 as usize;
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or(PngDecodeError::ArithmeticOverflow)?;
    if pixels > effective_max_u64 {
        return Err(PngDecodeError::TooManyPixels {
            width,
            height,
            max: effective_max,
        });
    }
    if bit_depth != 8 {
        return Err(PngDecodeError::UnsupportedBitDepth(bit_depth));
    }
    let color_type = match color_type_raw {
        0 => PngColorType::Grayscale,
        2 => PngColorType::Rgb,
        6 => PngColorType::Rgba,
        other => return Err(PngDecodeError::UnsupportedColorType(other)),
    };
    if compression != 0 {
        return Err(PngDecodeError::UnsupportedCompressionMethod(compression));
    }
    if filter != 0 {
        return Err(PngDecodeError::UnsupportedFilterMethod(filter));
    }
    if interlace != 0 {
        return Err(PngDecodeError::UnsupportedInterlaceMethod(interlace));
    }

    Ok(Ihdr {
        width,
        height,
        color_type,
    })
}

/// Decode a non-interlaced 8-bit Grayscale, RGB, or RGBA PNG into a [`PngImage`].
pub fn decode_png(bytes: &[u8]) -> Result<PngImage, PngDecodeError> {
    decode_png_with_max_pixels(bytes, MAX_PNG_PIXELS as u64)
}

/// Decode a non-interlaced 8-bit Grayscale, RGB, or RGBA PNG into a [`PngImage`],
/// enforcing `max_pixels` (clamped to [`MAX_PNG_PIXELS`]) on the `IHDR` header
/// before concatenating or inflating `IDAT` payloads or allocating pixel buffers.
pub fn decode_png_with_max_pixels(
    bytes: &[u8],
    max_pixels: u64,
) -> Result<PngImage, PngDecodeError> {
    if bytes.len() < PNG_SIGNATURE.len() || bytes[..8] != PNG_SIGNATURE {
        return Err(PngDecodeError::InvalidSignature);
    }

    let mut pos = 8usize;
    let mut ihdr: Option<Ihdr> = None;
    let mut idat = Vec::new();
    let mut idat_seen = false;
    let mut idat_closed = false;
    let mut iend_seen = false;

    while pos < bytes.len() {
        if bytes.len() - pos < 8 {
            return Err(PngDecodeError::TruncatedChunk);
        }
        let len_u32 = u32::from_be_bytes([
            bytes[pos],
            bytes[pos + 1],
            bytes[pos + 2],
            bytes[pos + 3],
        ]);
        if len_u32 > 0x7FFF_FFFF {
            return Err(PngDecodeError::ChunkTooLarge {
                length: len_u32 as usize,
                max: MAX_PNG_CHUNK,
            });
        }
        let len = len_u32 as usize;
        if len > MAX_PNG_CHUNK {
            return Err(PngDecodeError::ChunkTooLarge {
                length: len,
                max: MAX_PNG_CHUNK,
            });
        }

        let chunk_type: [u8; 4] = [
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or(PngDecodeError::TruncatedChunk)?;
        let crc_end = data_end
            .checked_add(4)
            .ok_or(PngDecodeError::TruncatedChunk)?;
        if crc_end > bytes.len() {
            return Err(PngDecodeError::TruncatedChunk);
        }

        let chunk_data = &bytes[data_start..data_end];
        let expected_crc = u32::from_be_bytes([
            bytes[data_end],
            bytes[data_end + 1],
            bytes[data_end + 2],
            bytes[data_end + 3],
        ]);
        let actual_crc = crc32(&bytes[pos + 4..data_end]);
        if actual_crc != expected_crc {
            return Err(PngDecodeError::CrcMismatch {
                chunk_type,
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        pos = crc_end;

        match &chunk_type {
            b"IHDR" => {
                if ihdr.is_some() {
                    return Err(PngDecodeError::DuplicateIhdr);
                }
                ihdr = Some(parse_ihdr(chunk_data, max_pixels)?);
            }
            b"IDAT" => {
                if ihdr.is_none() {
                    return Err(PngDecodeError::MissingIhdr);
                }
                if idat_closed {
                    return Err(PngDecodeError::NonConsecutiveIdat);
                }
                idat_seen = true;
                let new_total = idat
                    .len()
                    .checked_add(chunk_data.len())
                    .ok_or(PngDecodeError::ArithmeticOverflow)?;
                if new_total > MAX_PNG_IDAT_BYTES {
                    return Err(PngDecodeError::IdatTooLarge {
                        total: new_total,
                        max: MAX_PNG_IDAT_BYTES,
                    });
                }
                idat.extend_from_slice(chunk_data);
            }
            b"IEND" => {
                if ihdr.is_none() {
                    return Err(PngDecodeError::MissingIhdr);
                }
                if !chunk_data.is_empty() {
                    return Err(PngDecodeError::InvalidIendLength(chunk_data.len()));
                }
                iend_seen = true;
                break;
            }
            b"PLTE" => {
                let Some(ref header) = ihdr else {
                    return Err(PngDecodeError::MissingIhdr);
                };
                if matches!(header.color_type, PngColorType::Grayscale) {
                    return Err(PngDecodeError::UnsupportedCriticalChunk(chunk_type));
                }
                if idat_seen {
                    idat_closed = true;
                }
            }
            _ => {
                if ihdr.is_none() {
                    return Err(PngDecodeError::MissingIhdr);
                }
                if (chunk_type[0] & 0x20) == 0 {
                    return Err(PngDecodeError::UnsupportedCriticalChunk(chunk_type));
                }
                if idat_seen {
                    idat_closed = true;
                }
            }
        }
    }

    let ihdr = ihdr.ok_or(PngDecodeError::MissingIhdr)?;
    if !iend_seen {
        return Err(PngDecodeError::MissingIend);
    }
    if !idat_seen || idat.is_empty() {
        return Err(PngDecodeError::MissingIdat);
    }

    let width_usize = usize::try_from(ihdr.width).map_err(|_| PngDecodeError::ArithmeticOverflow)?;
    let height_usize =
        usize::try_from(ihdr.height).map_err(|_| PngDecodeError::ArithmeticOverflow)?;
    let bpp = ihdr.color_type.bytes_per_pixel();
    let row_bytes = width_usize
        .checked_mul(bpp)
        .ok_or(PngDecodeError::ArithmeticOverflow)?;
    let stride = row_bytes
        .checked_add(1)
        .ok_or(PngDecodeError::ArithmeticOverflow)?;
    let expected_inflated = height_usize
        .checked_mul(stride)
        .ok_or(PngDecodeError::ArithmeticOverflow)?;

    let inflated = zlib_decompress(&idat, expected_inflated)?;
    if inflated.len() != expected_inflated {
        return Err(PngDecodeError::UnexpectedInflatedLength {
            expected: expected_inflated,
            actual: inflated.len(),
        });
    }

    let rgb24_len = width_usize
        .checked_mul(height_usize)
        .and_then(|p| p.checked_mul(3))
        .ok_or(PngDecodeError::ArithmeticOverflow)?;
    let mut rgb24 = Vec::with_capacity(rgb24_len);
    let mut prev_row = vec![0u8; row_bytes];
    let mut curr_row = vec![0u8; row_bytes];

    for y in 0..height_usize {
        let row_start = y * stride;
        let filter = inflated[row_start];
        let src = &inflated[row_start + 1..row_start + stride];

        unfilter_scanline(filter, bpp, src, &prev_row, &mut curr_row)?;

        match ihdr.color_type {
            PngColorType::Grayscale => {
                for &g in &curr_row {
                    rgb24.push(g);
                    rgb24.push(g);
                    rgb24.push(g);
                }
            }
            PngColorType::Rgb => {
                rgb24.extend_from_slice(&curr_row);
            }
            PngColorType::Rgba => {
                for px in curr_row.chunks_exact(4) {
                    rgb24.push(px[0]);
                    rgb24.push(px[1]);
                    rgb24.push(px[2]);
                }
            }
        }

        core::mem::swap(&mut prev_row, &mut curr_row);
    }

    Ok(PngImage {
        width: ihdr.width,
        height: ihdr.height,
        rgb24,
    })
}

/// Decode PNG bytes and immediately encode the RGB24 image into Phase 16 `u24` visual
/// patch tokens via [`encode_rgb_image_patches`].
pub fn png_to_visual_tokens(bytes: &[u8]) -> Result<Vec<TokenId>, PngDecodeError> {
    png_to_visual_tokens_with_max_pixels(bytes, MAX_PNG_PIXELS as u64)
}

/// Decode PNG bytes with a pre-decode pixel cap `max_pixels` (clamped to [`MAX_PNG_PIXELS`])
/// and encode the RGB24 image into Phase 16 `u24` visual patch tokens via [`encode_rgb_image_patches`].
pub fn png_to_visual_tokens_with_max_pixels(
    bytes: &[u8],
    max_pixels: u64,
) -> Result<Vec<TokenId>, PngDecodeError> {
    let img = decode_png_with_max_pixels(bytes, max_pixels)?;
    Ok(encode_rgb_image_patches(
        &img.rgb24,
        img.width as usize,
        img.height as usize,
    ))
}

/// Reverse one PNG scanline filter (`0..=4`) into `dst` using wrapping `u8` arithmetic.
fn unfilter_scanline(
    filter: u8,
    bpp: usize,
    src: &[u8],
    prev: &[u8],
    dst: &mut [u8],
) -> Result<(), PngDecodeError> {
    let row_bytes = src.len();
    match filter {
        0 => {
            // None
            dst.copy_from_slice(src);
        }
        1 => {
            // Sub
            for i in 0..row_bytes {
                let a = if i >= bpp { dst[i - bpp] } else { 0 };
                dst[i] = src[i].wrapping_add(a);
            }
        }
        2 => {
            // Up
            for i in 0..row_bytes {
                dst[i] = src[i].wrapping_add(prev[i]);
            }
        }
        3 => {
            // Average
            for i in 0..row_bytes {
                let a = if i >= bpp { u16::from(dst[i - bpp]) } else { 0 };
                let b = u16::from(prev[i]);
                dst[i] = src[i].wrapping_add(((a + b) >> 1) as u8);
            }
        }
        4 => {
            // Paeth
            for i in 0..row_bytes {
                let a = if i >= bpp { dst[i - bpp] } else { 0 };
                let b = prev[i];
                let c = if i >= bpp { prev[i - bpp] } else { 0 };
                dst[i] = src[i].wrapping_add(paeth_predictor(a, b, c));
            }
        }
        other => return Err(PngDecodeError::InvalidScanlineFilter(other)),
    }
    Ok(())
}

/// RFC 2083 §6.6 Paeth predictor.
#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a_i = i32::from(a);
    let b_i = i32::from(b);
    let c_i = i32::from(c);
    let p = a_i + b_i - c_i;
    let pa = (p - a_i).abs();
    let pb = (p - b_i).abs();
    let pc = (p - c_i).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

// ============================================================================
// RFC 1950 Zlib + RFC 1951 DEFLATE Inflate (delegated to `media_deflate`)
// ============================================================================

/// Map a shared [`DeflateError`] into a PNG-specific [`PngDecodeError`].
fn map_deflate_error(err: DeflateError) -> PngDecodeError {
    match err {
        DeflateError::InvalidZlibHeader(_) => PngDecodeError::InvalidZlibHeader,
        DeflateError::PresetDictionaryUnsupported => PngDecodeError::PresetDictionaryUnsupported,
        DeflateError::OutputLimitExceeded { max_output_bytes } => {
            PngDecodeError::InflateLimitExceeded {
                limit: max_output_bytes,
            }
        }
        DeflateError::ChecksumMismatch { expected, actual } => {
            PngDecodeError::Adler32Mismatch { expected, actual }
        }
        DeflateError::UnexpectedEof => {
            PngDecodeError::InvalidDeflateStream("unexpected end of deflate/zlib stream")
        }
        DeflateError::InvalidBlockType(_) => {
            PngDecodeError::InvalidDeflateStream("reserved DEFLATE block type 3")
        }
        DeflateError::InvalidStoredLength { .. } => {
            PngDecodeError::InvalidDeflateStream("stored block LEN/NLEN mismatch")
        }
        DeflateError::InvalidHuffmanTree(reason) => PngDecodeError::InvalidDeflateStream(reason),
        DeflateError::InvalidHuffmanCode => {
            PngDecodeError::InvalidDeflateStream("invalid Huffman code in bitstream")
        }
        DeflateError::InvalidSymbol(_) => {
            PngDecodeError::InvalidDeflateStream("invalid reserved DEFLATE symbol")
        }
        DeflateError::InvalidDistance { .. } => PngDecodeError::InvalidDeflateStream(
            "LZ77 distance exceeds output history or sliding window",
        ),
    }
}

/// Decompress an RFC 1950 Zlib stream with a hard upper bound `max_out` on inflated bytes
/// by delegating to [`crate::ingest::media_deflate::inflate_zlib`].
pub fn zlib_decompress(data: &[u8], max_out: usize) -> Result<Vec<u8>, PngDecodeError> {
    if data.len() < 6 {
        return Err(PngDecodeError::InvalidZlibHeader);
    }
    inflate_zlib(data, max_out).map_err(map_deflate_error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_standard_check_vector() {
        // IEEE 802.3 CRC32 of ASCII "123456789" is 0xCBF43926.
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn adler32_standard_check_vector() {
        // RFC 1950 Adler-32 of ASCII "Wikipedia" is 0x11E60398.
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    }

    #[test]
    fn paeth_predictor_cases() {
        assert_eq!(paeth_predictor(10, 20, 15), 15);
        assert_eq!(paeth_predictor(100, 10, 10), 100);
        assert_eq!(paeth_predictor(10, 100, 10), 100);
        assert_eq!(paeth_predictor(0, 0, 0), 0);
        assert_eq!(paeth_predictor(255, 255, 255), 255);
    }
}
