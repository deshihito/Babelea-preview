//! Phase 17 (v0.5.0): Zero-dependency pure-Rust raster image decoder for
//! Netpbm (`P6` PPM / `P5` PGM) and uncompressed Windows BMP (`24`-bit BGR /
//! `32`-bit BGRA), bridging directly into Phase 16's deterministic `u24`
//! visual patch tokenizer ([`encode_rgb_image_patches`]).
//!
//! Strictly `no_std + alloc`-compatible and free of external crates or
//! floating-point math, guaranteeing identical behavior on `x86_64`,
//! `aarch64`, and `wasm32-unknown-unknown`.

extern crate alloc;

use alloc::vec::Vec;
use core::error::Error;
use core::fmt;

use crate::fact::TokenId;
use crate::tokenizer::multimodal::encode_rgb_image_patches;

/// Maximum permitted pixel count (`4096 * 4096 = 16_777_216` pixels) to guard
/// against OOM and integer-overflow attacks on untrusted image headers.
pub const MAX_DECODE_PIXELS: usize = 16_777_216;

/// Uncompressed RGB24 raster image decoded in row-major top-down order.
///
/// `rgb24` always has exact length `width as usize * height as usize * 3`,
/// with channels stored in `[R, G, B]` order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedRgbImage {
    /// Image width in pixels (always `>= 1`).
    pub width: u32,
    /// Image height in pixels (always `>= 1`).
    pub height: u32,
    /// Row-major top-down RGB24 pixel buffer (`width * height * 3` bytes).
    pub rgb24: Vec<u8>,
}

impl DecodedRgbImage {
    /// Convert this decoded RGB24 image directly into Phase 16 `u24` visual
    /// patch tokens framed by `IMG_START`, `IMG_ROW`, and `IMG_END`.
    #[inline]
    pub fn to_visual_tokens(&self) -> Vec<TokenId> {
        encode_rgb_image_patches(&self.rgb24, self.width as usize, self.height as usize)
    }
}

/// Fail-closed error returned when decoding an invalid, unsupported, truncated,
/// or oversized raster image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RasterDecodeError {
    /// Input slice is empty.
    EmptyInput,
    /// Input magic bytes do not match supported PPM (`P6`), PGM (`P5`), or BMP (`BM`).
    UnsupportedMagic,
    /// Header ended prematurely before all required fields were read.
    TruncatedHeader,
    /// ASCII integer token in a PPM/PGM header is malformed or overflows `u32`.
    InvalidHeaderToken,
    /// Image dimensions are zero, negative (invalid width), or `i32::MIN` height.
    InvalidDimensions {
        /// Parsed width (or `0` if invalid/negative).
        width: u32,
        /// Parsed height (or `0` if invalid/`i32::MIN`).
        height: u32,
    },
    /// Pixel count (`width * height`) overflows `usize` or exceeds [`MAX_DECODE_PIXELS`].
    ImageTooLarge {
        /// Parsed width.
        width: u32,
        /// Parsed height.
        height: u32,
        /// Configured pixel limit ([`MAX_DECODE_PIXELS`]).
        max_pixels: usize,
    },
    /// PPM/PGM `maxval` is not `255`.
    UnsupportedMaxVal(u32),
    /// Pixel payload length does not match the expected byte count.
    InvalidDataLength {
        /// Exact or minimum expected payload byte count.
        expected: usize,
        /// Actual remaining byte count in input.
        actual: usize,
    },
    /// BMP DIB header size is unsupported (`< 40` bytes or overflows header bounds).
    UnsupportedDibHeaderSize(u32),
    /// BMP color plane count is not `1`.
    InvalidPlanes(u16),
    /// BMP bits-per-pixel is not `24` or `32`.
    UnsupportedBitsPerPixel(u16),
    /// BMP compression method is not uncompressed `BI_RGB` (`0`).
    UnsupportedCompression(u32),
    /// BMP pixel data offset falls inside the header/color table or past the end of the buffer.
    InvalidPixelOffset {
        /// Declared `bfOffBits` offset.
        offset: usize,
        /// Minimum valid pixel offset (end of BMP file + DIB header + declared color table).
        header_end: usize,
        /// Total input buffer length.
        file_len: usize,
    },
}

impl fmt::Display for RasterDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::EmptyInput => write!(f, "raster input is empty"),
            Self::UnsupportedMagic => {
                write!(f, "unsupported raster magic (expected P6, P5, or BM)")
            }
            Self::TruncatedHeader => write!(f, "raster header is truncated"),
            Self::InvalidHeaderToken => write!(f, "invalid ASCII integer token in Netpbm header"),
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid raster dimensions: {width}x{height}")
            }
            Self::ImageTooLarge {
                width,
                height,
                max_pixels,
            } => write!(
                f,
                "raster image {width}x{height} exceeds maximum allowed pixel count ({max_pixels})"
            ),
            Self::UnsupportedMaxVal(v) => {
                write!(f, "unsupported Netpbm maxval {v} (only 255 is supported)")
            }
            Self::InvalidDataLength { expected, actual } => {
                write!(
                    f,
                    "invalid raster pixel data length: expected {expected} bytes, got {actual}"
                )
            }
            Self::UnsupportedDibHeaderSize(sz) => {
                write!(f, "unsupported BMP DIB header size: {sz}")
            }
            Self::InvalidPlanes(p) => write!(f, "invalid BMP plane count: {p} (expected 1)"),
            Self::UnsupportedBitsPerPixel(bpp) => {
                write!(f, "unsupported BMP bits-per-pixel: {bpp} (expected 24 or 32)")
            }
            Self::UnsupportedCompression(c) => {
                write!(f, "unsupported BMP compression: {c} (expected BI_RGB = 0)")
            }
            Self::InvalidPixelOffset {
                offset,
                header_end,
                file_len,
            } => write!(
                f,
                "invalid BMP pixel offset {offset} (header ends at {header_end}, file len {file_len})"
            ),
        }
    }
}

impl Error for RasterDecodeError {}

/// Validate `width`, `height`, and return `(pixel_count, rgb24_byte_len)` using
/// checked arithmetic bounded by `max_pixels` (clamped to [`MAX_DECODE_PIXELS`]).
#[inline]
fn validate_dimensions(
    width: u32,
    height: u32,
    max_pixels: u64,
) -> Result<(usize, usize), RasterDecodeError> {
    if width == 0 || height == 0 {
        return Err(RasterDecodeError::InvalidDimensions { width, height });
    }
    let effective_max_u64 = max_pixels.min(MAX_DECODE_PIXELS as u64);
    let effective_max = effective_max_u64 as usize;
    let pixels_u64 = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or(RasterDecodeError::ImageTooLarge {
            width,
            height,
            max_pixels: effective_max,
        })?;
    if pixels_u64 > effective_max_u64 {
        return Err(RasterDecodeError::ImageTooLarge {
            width,
            height,
            max_pixels: effective_max,
        });
    }
    let pixels = usize::try_from(pixels_u64).map_err(|_| RasterDecodeError::ImageTooLarge {
        width,
        height,
        max_pixels: effective_max,
    })?;
    let rgb_len = pixels.checked_mul(3).ok_or(RasterDecodeError::ImageTooLarge {
        width,
        height,
        max_pixels: effective_max,
    })?;
    Ok((pixels, rgb_len))
}

// ============================================================================
// Netpbm: PPM (P6) and PGM (P5)
// ============================================================================

#[inline]
const fn is_pnm_whitespace(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0B | 0x0C)
}

/// Advance `pos` past ASCII whitespace and `# ... \n` comment lines.
fn skip_pnm_ws_and_comments(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if is_pnm_whitespace(b) {
            *pos += 1;
        } else if b == b'#' {
            *pos += 1;
            while *pos < bytes.len() && bytes[*pos] != b'\n' && bytes[*pos] != b'\r' {
                *pos += 1;
            }
        } else {
            break;
        }
    }
}

/// Parse an unsigned base-10 `u32` token from a Netpbm header.
fn parse_pnm_u32(bytes: &[u8], pos: &mut usize) -> Result<u32, RasterDecodeError> {
    skip_pnm_ws_and_comments(bytes, pos);
    if *pos >= bytes.len() {
        return Err(RasterDecodeError::TruncatedHeader);
    }
    let start = *pos;
    let mut val: u32 = 0;
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b.is_ascii_digit() {
            let digit = (b - b'0') as u32;
            val = val
                .checked_mul(10)
                .and_then(|v| v.checked_add(digit))
                .ok_or(RasterDecodeError::InvalidHeaderToken)?;
            *pos += 1;
        } else if is_pnm_whitespace(b) || b == b'#' {
            break;
        } else {
            return Err(RasterDecodeError::InvalidHeaderToken);
        }
    }
    if *pos == start {
        return Err(RasterDecodeError::InvalidHeaderToken);
    }
    Ok(val)
}

/// Decode a binary Netpbm image: PPM (`P6`, 3-channel RGB) or PGM (`P5`,
/// 1-channel grayscale expanded to RGB24).
///
/// Handles `#` comment lines, standard Netpbm whitespace delimiters, validates
/// `maxval == 255`, enforces [`MAX_DECODE_PIXELS`], and requires an exact
/// raster byte length.
pub fn decode_ppm_pgm(bytes: &[u8]) -> Result<DecodedRgbImage, RasterDecodeError> {
    decode_ppm_pgm_with_max_pixels(bytes, MAX_DECODE_PIXELS as u64)
}

/// Decode a binary Netpbm image (`P6` PPM / `P5` PGM) enforcing `max_pixels`
/// (clamped to [`MAX_DECODE_PIXELS`]) before allocating pixel buffers.
pub fn decode_ppm_pgm_with_max_pixels(
    bytes: &[u8],
    max_pixels: u64,
) -> Result<DecodedRgbImage, RasterDecodeError> {
    if bytes.is_empty() {
        return Err(RasterDecodeError::EmptyInput);
    }
    if bytes.len() < 3 {
        return Err(RasterDecodeError::TruncatedHeader);
    }

    let is_rgb = match (bytes[0], bytes[1]) {
        (b'P', b'6') => true,
        (b'P', b'5') => false,
        _ => return Err(RasterDecodeError::UnsupportedMagic),
    };

    // Magic must be followed by whitespace or a `#` comment.
    if !is_pnm_whitespace(bytes[2]) && bytes[2] != b'#' {
        return Err(RasterDecodeError::UnsupportedMagic);
    }

    let mut pos = 2usize;
    let width = parse_pnm_u32(bytes, &mut pos)?;
    let height = parse_pnm_u32(bytes, &mut pos)?;
    let maxval = parse_pnm_u32(bytes, &mut pos)?;

    if maxval != 255 {
        return Err(RasterDecodeError::UnsupportedMaxVal(maxval));
    }

    // Netpbm P5/P6 spec: binary raster immediately follows a single whitespace
    // byte after `maxval` (allowing an optional `#` comment whose terminating
    // newline acts as that delimiter).
    if pos >= bytes.len() {
        return Err(RasterDecodeError::TruncatedHeader);
    }
    let delim = bytes[pos];
    if delim == b'#' {
        pos += 1;
        while pos < bytes.len() && bytes[pos] != b'\n' && bytes[pos] != b'\r' {
            pos += 1;
        }
        if pos >= bytes.len() {
            return Err(RasterDecodeError::TruncatedHeader);
        }
        pos += 1;
    } else if is_pnm_whitespace(delim) {
        pos += 1;
    } else {
        return Err(RasterDecodeError::InvalidHeaderToken);
    }

    let (pixels, rgb_len) = validate_dimensions(width, height, max_pixels)?;
    let payload = &bytes[pos..];

    if is_rgb {
        if payload.len() != rgb_len {
            return Err(RasterDecodeError::InvalidDataLength {
                expected: rgb_len,
                actual: payload.len(),
            });
        }
        let mut rgb24 = Vec::with_capacity(rgb_len);
        rgb24.extend_from_slice(payload);
        Ok(DecodedRgbImage {
            width,
            height,
            rgb24,
        })
    } else {
        if payload.len() != pixels {
            return Err(RasterDecodeError::InvalidDataLength {
                expected: pixels,
                actual: payload.len(),
            });
        }
        let mut rgb24 = Vec::with_capacity(rgb_len);
        for &g in payload {
            rgb24.push(g);
            rgb24.push(g);
            rgb24.push(g);
        }
        Ok(DecodedRgbImage {
            width,
            height,
            rgb24,
        })
    }
}

// ============================================================================
// Windows BMP (BITMAPINFOHEADER / BITMAPV4 / BITMAPV5, 24-bit & 32-bit BI_RGB)
// ============================================================================

const BMP_FILE_HEADER_LEN: usize = 14;
const BMP_MIN_DIB_HEADER_LEN: u32 = 40;
const BMP_COMPRESSION_BI_RGB: u32 = 0;

#[inline]
fn read_le_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

#[inline]
fn read_le_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline]
fn read_le_i32(bytes: &[u8], offset: usize) -> i32 {
    i32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

/// Decode an uncompressed Windows BMP (`BM`) image with a `BITMAPINFOHEADER`
/// (40 bytes) or compatible `BITMAPV2`/`V3`/`V4`/`V5` DIB header (`>= 40`
/// bytes).
///
/// Supports `24`-bit BGR and `32`-bit BGRA (`BI_RGB = 0`), both bottom-up
/// (`height > 0`) and top-down (`height < 0`, rejecting `i32::MIN`), 4-byte
/// row stride padding, and converts pixels to top-down RGB24.
pub fn decode_bmp(bytes: &[u8]) -> Result<DecodedRgbImage, RasterDecodeError> {
    decode_bmp_with_max_pixels(bytes, MAX_DECODE_PIXELS as u64)
}

/// Decode an uncompressed Windows BMP (`BM`) image enforcing `max_pixels`
/// (clamped to [`MAX_DECODE_PIXELS`]) before allocating pixel buffers.
pub fn decode_bmp_with_max_pixels(
    bytes: &[u8],
    max_pixels: u64,
) -> Result<DecodedRgbImage, RasterDecodeError> {
    if bytes.is_empty() {
        return Err(RasterDecodeError::EmptyInput);
    }
    if bytes.len() < 2 {
        return Err(RasterDecodeError::TruncatedHeader);
    }
    if bytes[0] != b'B' || bytes[1] != b'M' {
        return Err(RasterDecodeError::UnsupportedMagic);
    }
    if bytes.len() < BMP_FILE_HEADER_LEN + BMP_MIN_DIB_HEADER_LEN as usize {
        return Err(RasterDecodeError::TruncatedHeader);
    }

    let pixel_offset = read_le_u32(bytes, 10) as usize;
    let dib_size = read_le_u32(bytes, 14);
    if dib_size < BMP_MIN_DIB_HEADER_LEN {
        return Err(RasterDecodeError::UnsupportedDibHeaderSize(dib_size));
    }
    let header_end = BMP_FILE_HEADER_LEN
        .checked_add(dib_size as usize)
        .ok_or(RasterDecodeError::UnsupportedDibHeaderSize(dib_size))?;
    if header_end > bytes.len() {
        return Err(RasterDecodeError::TruncatedHeader);
    }

    let raw_width = read_le_i32(bytes, 18);
    let raw_height = read_le_i32(bytes, 22);
    if raw_width <= 0 || raw_height == 0 || raw_height == i32::MIN {
        return Err(RasterDecodeError::InvalidDimensions {
            width: if raw_width > 0 { raw_width as u32 } else { 0 },
            height: 0,
        });
    }

    let width = raw_width as u32;
    let top_down = raw_height < 0;
    let height = raw_height.unsigned_abs();

    let planes = read_le_u16(bytes, 26);
    if planes != 1 {
        return Err(RasterDecodeError::InvalidPlanes(planes));
    }

    let bpp = read_le_u16(bytes, 28);
    let bytes_per_pixel: usize = match bpp {
        24 => 3,
        32 => 4,
        other => return Err(RasterDecodeError::UnsupportedBitsPerPixel(other)),
    };

    let compression = read_le_u32(bytes, 30);
    if compression != BMP_COMPRESSION_BI_RGB {
        return Err(RasterDecodeError::UnsupportedCompression(compression));
    }

    let effective_max = max_pixels.min(MAX_DECODE_PIXELS as u64) as usize;
    let (_pixels, rgb_len) = validate_dimensions(width, height, max_pixels)?;

    // `biClrUsed` resides at offset 32 within the DIB header (file offset 46)
    // whenever `dib_size >= 40` (already enforced above via `BMP_MIN_DIB_HEADER_LEN`).
    let bi_clr_used = read_le_u32(bytes, BMP_FILE_HEADER_LEN + 32);
    let color_table_bytes = bi_clr_used
        .checked_mul(4)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or(RasterDecodeError::InvalidPixelOffset {
            offset: pixel_offset,
            header_end,
            file_len: bytes.len(),
        })?;
    let min_pixel_offset =
        header_end
            .checked_add(color_table_bytes)
            .ok_or(RasterDecodeError::InvalidPixelOffset {
                offset: pixel_offset,
                header_end,
                file_len: bytes.len(),
            })?;

    if pixel_offset < min_pixel_offset || pixel_offset > bytes.len() {
        return Err(RasterDecodeError::InvalidPixelOffset {
            offset: pixel_offset,
            header_end: min_pixel_offset,
            file_len: bytes.len(),
        });
    }

    let w = width as usize;
    let h = height as usize;
    let raw_row_bytes = w
        .checked_mul(bytes_per_pixel)
        .ok_or(RasterDecodeError::ImageTooLarge {
            width,
            height,
            max_pixels: effective_max,
        })?;
    let row_stride = raw_row_bytes
        .checked_add(3)
        .map(|n| n & !3)
        .ok_or(RasterDecodeError::ImageTooLarge {
            width,
            height,
            max_pixels: effective_max,
        })?;
    let required_bytes = row_stride
        .checked_mul(h)
        .ok_or(RasterDecodeError::ImageTooLarge {
            width,
            height,
            max_pixels: effective_max,
        })?;

    let available = bytes.len() - pixel_offset;
    if available < required_bytes {
        return Err(RasterDecodeError::InvalidDataLength {
            expected: required_bytes,
            actual: available,
        });
    }

    let mut rgb24 = Vec::with_capacity(rgb_len);
    for dst_y in 0..h {
        let src_y = if top_down { dst_y } else { h - 1 - dst_y };
        let row_start = pixel_offset + src_y * row_stride;
        let row = &bytes[row_start..row_start + raw_row_bytes];
        for px in row.chunks_exact(bytes_per_pixel) {
            // BMP stores channels in BGR(A) order; emit RGB24.
            rgb24.push(px[2]);
            rgb24.push(px[1]);
            rgb24.push(px[0]);
        }
    }

    Ok(DecodedRgbImage {
        width,
        height,
        rgb24,
    })
}

// ============================================================================
// Auto-Detect Decoder & Visual Token Bridge
// ============================================================================

/// Auto-detect PPM (`P6`), PGM (`P5`), or BMP (`BM`) magic bytes and decode
/// into a top-down [`DecodedRgbImage`].
pub fn decode_raster(bytes: &[u8]) -> Result<DecodedRgbImage, RasterDecodeError> {
    decode_raster_with_max_pixels(bytes, MAX_DECODE_PIXELS as u64)
}

/// Auto-detect PPM (`P6`), PGM (`P5`), or BMP (`BM`) magic bytes and decode
/// into a top-down [`DecodedRgbImage`], enforcing `max_pixels` (clamped to
/// [`MAX_DECODE_PIXELS`]) on image headers before allocating pixel buffers.
pub fn decode_raster_with_max_pixels(
    bytes: &[u8],
    max_pixels: u64,
) -> Result<DecodedRgbImage, RasterDecodeError> {
    if bytes.is_empty() {
        return Err(RasterDecodeError::EmptyInput);
    }
    if bytes.len() < 2 {
        return Err(RasterDecodeError::TruncatedHeader);
    }
    match (bytes[0], bytes[1]) {
        (b'P', b'6') | (b'P', b'5') => decode_ppm_pgm_with_max_pixels(bytes, max_pixels),
        (b'B', b'M') => decode_bmp_with_max_pixels(bytes, max_pixels),
        _ => Err(RasterDecodeError::UnsupportedMagic),
    }
}

/// Auto-detect PPM (`P6`), PGM (`P5`), or BMP (`BM`) raster bytes, decode to
/// RGB24, and bridge directly to Phase 16's [`encode_rgb_image_patches`] to
/// produce deterministic `u24` visual patch tokens (`IMG_START`, patches,
/// `IMG_ROW`, `IMG_END`).
pub fn raster_to_visual_tokens(bytes: &[u8]) -> Result<Vec<TokenId>, RasterDecodeError> {
    raster_to_visual_tokens_with_max_pixels(bytes, MAX_DECODE_PIXELS as u64)
}

/// Auto-detect PPM (`P6`), PGM (`P5`), or BMP (`BM`) raster bytes, decode to
/// RGB24 enforcing `max_pixels` (clamped to [`MAX_DECODE_PIXELS`]) before
/// allocating pixel buffers, and bridge directly to Phase 16's
/// [`encode_rgb_image_patches`].
pub fn raster_to_visual_tokens_with_max_pixels(
    bytes: &[u8],
    max_pixels: u64,
) -> Result<Vec<TokenId>, RasterDecodeError> {
    let img = decode_raster_with_max_pixels(bytes, max_pixels)?;
    Ok(img.to_visual_tokens())
}
