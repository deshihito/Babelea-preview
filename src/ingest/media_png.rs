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

use core::fmt;

use crate::fact::TokenId;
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

/// Compute IEEE 802.3 CRC32 (reflected polynomial `0xEDB8_8320`) over `slices`.
fn crc32_slices(slices: &[&[u8]]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for slice in slices {
        for &byte in *slice {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
    }
    !crc
}

/// Compute IEEE 802.3 CRC32 over a single byte slice.
pub fn crc32_ieee(data: &[u8]) -> u32 {
    crc32_slices(&[data])
}

/// Compute RFC 1950 Adler-32 checksum over `data`.
pub fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
    }
    (s2 << 16) | s1
}

/// Decoded `IHDR` metadata.
struct Ihdr {
    width: u32,
    height: u32,
    color_type: PngColorType,
}

fn parse_ihdr(data: &[u8]) -> Result<Ihdr, PngDecodeError> {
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
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or(PngDecodeError::ArithmeticOverflow)?;
    if pixels > MAX_PNG_PIXELS as u64 {
        return Err(PngDecodeError::TooManyPixels {
            width,
            height,
            max: MAX_PNG_PIXELS,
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
        let actual_crc = crc32_slices(&[&chunk_type, chunk_data]);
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
                ihdr = Some(parse_ihdr(chunk_data)?);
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
    let img = decode_png(bytes)?;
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
// Self-contained RFC 1950 Zlib + RFC 1951 DEFLATE Inflate
// ============================================================================

/// Decompress an RFC 1950 Zlib stream with a hard upper bound `max_out` on inflated bytes.
pub fn zlib_decompress(data: &[u8], max_out: usize) -> Result<Vec<u8>, PngDecodeError> {
    if data.len() < 6 {
        return Err(PngDecodeError::InvalidZlibHeader);
    }
    let cmf = data[0];
    let flg = data[1];

    // CM must be 8 (DEFLATE), CINFO must be <= 7 (32 KiB max window).
    let cm = cmf & 0x0F;
    let cinfo = cmf >> 4;
    if cm != 8 || cinfo > 7 {
        return Err(PngDecodeError::InvalidZlibHeader);
    }
    let header_u16 = (u16::from(cmf) << 8) | u16::from(flg);
    if header_u16 % 31 != 0 {
        return Err(PngDecodeError::InvalidZlibHeader);
    }
    if (flg & 0x20) != 0 {
        return Err(PngDecodeError::PresetDictionaryUnsupported);
    }

    let max_window = 1usize << (usize::from(cinfo) + 8);
    let deflate_slice = &data[2..];
    let mut reader = BitReader::new(deflate_slice);
    let out = inflate_deflate(&mut reader, max_out, max_window)?;
    reader.align_to_byte();

    let adler_pos = reader.byte_pos;
    if adler_pos
        .checked_add(4)
        .is_none_or(|end| end > deflate_slice.len())
    {
        return Err(PngDecodeError::InvalidDeflateStream(
            "missing Zlib Adler-32 trailer",
        ));
    }
    let expected_adler = u32::from_be_bytes([
        deflate_slice[adler_pos],
        deflate_slice[adler_pos + 1],
        deflate_slice[adler_pos + 2],
        deflate_slice[adler_pos + 3],
    ]);
    let actual_adler = adler32(&out);
    if actual_adler != expected_adler {
        return Err(PngDecodeError::Adler32Mismatch {
            expected: expected_adler,
            actual: actual_adler,
        });
    }

    Ok(out)
}

/// LSB-first bitstream reader for RFC 1951 DEFLATE.
struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_count: u32,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn ensure_bits(&mut self, n: u32) -> Result<(), PngDecodeError> {
        while self.bit_count < n {
            if self.byte_pos >= self.data.len() {
                return Err(PngDecodeError::InvalidDeflateStream(
                    "unexpected end of bitstream",
                ));
            }
            self.bit_buf |= u64::from(self.data[self.byte_pos]) << self.bit_count;
            self.byte_pos += 1;
            self.bit_count += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, PngDecodeError> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure_bits(n)?;
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    #[inline]
    fn align_to_byte(&mut self) {
        let drop = self.bit_count & 7;
        self.bit_buf >>= drop;
        self.bit_count -= drop;
        let whole_bytes = (self.bit_count / 8) as usize;
        self.byte_pos -= whole_bytes;
        self.bit_buf = 0;
        self.bit_count = 0;
    }

    #[inline]
    fn read_u16_le_aligned(&mut self) -> Result<u16, PngDecodeError> {
        if self.byte_pos + 2 > self.data.len() {
            return Err(PngDecodeError::InvalidDeflateStream(
                "truncated stored block header",
            ));
        }
        let val = u16::from_le_bytes([self.data[self.byte_pos], self.data[self.byte_pos + 1]]);
        self.byte_pos += 2;
        Ok(val)
    }
}

/// Compact canonical Huffman decoder (max 15 bits per RFC 1951).
struct HuffmanTable {
    counts: [u16; 16],
    first_code: [u32; 16],
    offsets: [u16; 16],
    symbols: Vec<u16>,
    max_bits: usize,
}

impl HuffmanTable {
    fn from_code_lengths(lengths: &[u8]) -> Result<Self, PngDecodeError> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0usize;
        for &len in lengths {
            if len > 15 {
                return Err(PngDecodeError::InvalidDeflateStream(
                    "Huffman code length exceeds 15",
                ));
            }
            if len > 0 {
                counts[len as usize] += 1;
                if len as usize > max_bits {
                    max_bits = len as usize;
                }
            }
        }

        if max_bits == 0 {
            return Ok(Self {
                counts,
                first_code: [0; 16],
                offsets: [0; 16],
                symbols: Vec::new(),
                max_bits: 0,
            });
        }

        // Check for over-subscribed Huffman tree.
        let mut left: i32 = 1;
        for &count in &counts[1..=max_bits] {
            left <<= 1;
            left -= i32::from(count);
            if left < 0 {
                return Err(PngDecodeError::InvalidDeflateStream(
                    "over-subscribed Huffman tree",
                ));
            }
        }

        let mut first_code = [0u32; 16];
        let mut offsets = [0u16; 16];
        let mut code: u32 = 0;
        let mut total_symbols: u16 = 0;
        for bits in 1..=max_bits {
            code = (code + u32::from(counts[bits - 1])) << 1;
            first_code[bits] = code;
            offsets[bits] = total_symbols;
            total_symbols += counts[bits];
        }

        let mut next_offset = offsets;
        let mut symbols = vec![0u16; total_symbols as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = next_offset[len as usize] as usize;
                symbols[idx] = sym as u16;
                next_offset[len as usize] += 1;
            }
        }

        Ok(Self {
            counts,
            first_code,
            offsets,
            symbols,
            max_bits,
        })
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.max_bits == 0
    }

    #[inline]
    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16, PngDecodeError> {
        if self.max_bits == 0 {
            return Err(PngDecodeError::InvalidDeflateStream(
                "decoded symbol from empty Huffman tree",
            ));
        }
        let mut code: u32 = 0;
        for bits in 1..=self.max_bits {
            code = (code << 1) | reader.read_bits(1)?;
            let count = u32::from(self.counts[bits]);
            if count > 0 && code >= self.first_code[bits] {
                let diff = code - self.first_code[bits];
                if diff < count {
                    let idx = self.offsets[bits] as usize + diff as usize;
                    return Ok(self.symbols[idx]);
                }
            }
        }
        Err(PngDecodeError::InvalidDeflateStream(
            "invalid Huffman code in bitstream",
        ))
    }
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

const LEN_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn build_fixed_huffman() -> Result<(HuffmanTable, HuffmanTable), PngDecodeError> {
    let mut lit_lengths = [0u8; 288];
    for len in &mut lit_lengths[0..=143] {
        *len = 8;
    }
    for len in &mut lit_lengths[144..=255] {
        *len = 9;
    }
    for len in &mut lit_lengths[256..=279] {
        *len = 7;
    }
    for len in &mut lit_lengths[280..=287] {
        *len = 8;
    }
    let dist_lengths = [5u8; 32];
    Ok((
        HuffmanTable::from_code_lengths(&lit_lengths)?,
        HuffmanTable::from_code_lengths(&dist_lengths)?,
    ))
}

fn read_dynamic_huffman(
    reader: &mut BitReader<'_>,
) -> Result<(HuffmanTable, HuffmanTable), PngDecodeError> {
    let hlit = reader.read_bits(5)? as usize + 257;
    let hdist = reader.read_bits(5)? as usize + 1;
    let hclen = reader.read_bits(4)? as usize + 4;

    if hlit > 286 || hdist > 32 {
        return Err(PngDecodeError::InvalidDeflateStream(
            "HLIT/HDIST out of RFC 1951 range",
        ));
    }

    let mut cl_lengths = [0u8; 19];
    for i in 0..hclen {
        cl_lengths[CODE_LENGTH_ORDER[i]] = reader.read_bits(3)? as u8;
    }
    let cl_table = HuffmanTable::from_code_lengths(&cl_lengths)?;

    let total = hlit + hdist;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let sym = cl_table.decode(reader)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let Some(&prev) = lengths.last() else {
                    return Err(PngDecodeError::InvalidDeflateStream(
                        "code length repeat 16 with no previous length",
                    ));
                };
                let repeat = reader.read_bits(2)? as usize + 3;
                if lengths.len() + repeat > total {
                    return Err(PngDecodeError::InvalidDeflateStream(
                        "code length repeat overflows HLIT+HDIST",
                    ));
                }
                lengths.resize(lengths.len() + repeat, prev);
            }
            17 => {
                let repeat = reader.read_bits(3)? as usize + 3;
                if lengths.len() + repeat > total {
                    return Err(PngDecodeError::InvalidDeflateStream(
                        "zero repeat 17 overflows HLIT+HDIST",
                    ));
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            18 => {
                let repeat = reader.read_bits(7)? as usize + 11;
                if lengths.len() + repeat > total {
                    return Err(PngDecodeError::InvalidDeflateStream(
                        "zero repeat 18 overflows HLIT+HDIST",
                    ));
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            _ => {
                return Err(PngDecodeError::InvalidDeflateStream(
                    "invalid code length alphabet symbol",
                ));
            }
        }
    }

    let lit_table = HuffmanTable::from_code_lengths(&lengths[..hlit])?;
    let dist_table = HuffmanTable::from_code_lengths(&lengths[hlit..])?;
    Ok((lit_table, dist_table))
}

fn inflate_deflate(
    reader: &mut BitReader<'_>,
    max_out: usize,
    max_window: usize,
) -> Result<Vec<u8>, PngDecodeError> {
    let mut out = Vec::with_capacity(max_out.min(65_536));

    loop {
        let bfinal = reader.read_bits(1)?;
        let btype = reader.read_bits(2)?;

        match btype {
            0 => {
                // Uncompressed (stored) block.
                reader.align_to_byte();
                let len = reader.read_u16_le_aligned()?;
                let nlen = reader.read_u16_le_aligned()?;
                if len != !nlen {
                    return Err(PngDecodeError::InvalidDeflateStream(
                        "stored block LEN/NLEN mismatch",
                    ));
                }
                let len_usize = usize::from(len);
                if reader.byte_pos + len_usize > reader.data.len() {
                    return Err(PngDecodeError::InvalidDeflateStream(
                        "truncated stored block payload",
                    ));
                }
                if out
                    .len()
                    .checked_add(len_usize)
                    .is_none_or(|n| n > max_out)
                {
                    return Err(PngDecodeError::InflateLimitExceeded { limit: max_out });
                }
                out.extend_from_slice(&reader.data[reader.byte_pos..reader.byte_pos + len_usize]);
                reader.byte_pos += len_usize;
            }
            1 | 2 => {
                let (lit_table, dist_table) = if btype == 1 {
                    build_fixed_huffman()?
                } else {
                    read_dynamic_huffman(reader)?
                };
                inflate_huffman_block(
                    reader,
                    &lit_table,
                    &dist_table,
                    &mut out,
                    max_out,
                    max_window,
                )?;
            }
            _ => {
                return Err(PngDecodeError::InvalidDeflateStream(
                    "reserved DEFLATE block type 3",
                ));
            }
        }

        if bfinal != 0 {
            break;
        }
    }

    Ok(out)
}

fn inflate_huffman_block(
    reader: &mut BitReader<'_>,
    lit_table: &HuffmanTable,
    dist_table: &HuffmanTable,
    out: &mut Vec<u8>,
    max_out: usize,
    max_window: usize,
) -> Result<(), PngDecodeError> {
    loop {
        let sym = lit_table.decode(reader)?;
        match sym {
            0..=255 => {
                if out.len() >= max_out {
                    return Err(PngDecodeError::InflateLimitExceeded { limit: max_out });
                }
                out.push(sym as u8);
            }
            256 => break,
            257..=285 => {
                let idx = (sym - 257) as usize;
                let extra_len = reader.read_bits(LEN_EXTRA[idx])? as usize;
                let match_len = usize::from(LEN_BASE[idx]) + extra_len;

                if dist_table.is_empty() {
                    return Err(PngDecodeError::InvalidDeflateStream(
                        "back-reference with empty distance tree",
                    ));
                }
                let dist_sym = dist_table.decode(reader)? as usize;
                if dist_sym >= DIST_BASE.len() {
                    return Err(PngDecodeError::InvalidDeflateStream(
                        "invalid distance symbol",
                    ));
                }
                let extra_dist = reader.read_bits(DIST_EXTRA[dist_sym])? as usize;
                let dist = usize::from(DIST_BASE[dist_sym]) + extra_dist;

                if dist == 0 || dist > max_window || dist > out.len() {
                    return Err(PngDecodeError::InvalidDeflateStream(
                        "LZ77 distance exceeds output history or sliding window",
                    ));
                }
                if out
                    .len()
                    .checked_add(match_len)
                    .is_none_or(|n| n > max_out)
                {
                    return Err(PngDecodeError::InflateLimitExceeded { limit: max_out });
                }

                for _ in 0..match_len {
                    let b = out[out.len() - dist];
                    out.push(b);
                }
            }
            _ => {
                return Err(PngDecodeError::InvalidDeflateStream(
                    "invalid literal/length symbol",
                ));
            }
        }
    }
    Ok(())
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
