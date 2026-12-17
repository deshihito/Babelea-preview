//! Zero-dependency, `no_std + alloc`-compatible deterministic 2D/3D Morton (Z-order)
//! spatial layout and voxel tokenizers for Babelea's upper `u24` modality planes.
//!
//! Pure integer / fixed-point arithmetic only — bit-exact across `x86_64`, `aarch64`,
//! and `wasm32-unknown-unknown`.
//!
//! Token plane allocations:
//! - `0x20_0000..=0x2F_FFFF` (20-bit, 1,048,576 IDs): 2D Morton Z-order Bounding Box `(x5, y5, w5, h5)`.
//! - `0x30_0000..=0x3F_FFFF` (20-bit, 1,048,576 IDs): High-resolution 2D Morton point `(x10, y10)`.
//! - `0x70_0000..=0x8F_FFFF` (21-bit, 2,097,152 IDs): 3D Voxel Morton `(x7, y7, z7)`.

use crate::fact::TokenId;

/// Base `TokenId` for 2D Morton Z-order spatial layout bounding boxes (`0x20_0000..=0x2F_FFFF`).
pub const BBOX_MORTON_BASE: TokenId = 0x0020_0000;
/// Inclusive upper bound for 2D Morton Z-order spatial layout bounding boxes.
pub const BBOX_MORTON_END: TokenId = 0x002F_FFFF;

/// Base `TokenId` for 10-bit 2D Morton Z-order spatial points (`0x30_0000..=0x3F_FFFF`).
pub const POINT2D_MORTON_BASE: TokenId = 0x0030_0000;
/// Inclusive upper bound for 10-bit 2D Morton Z-order spatial points.
pub const POINT2D_MORTON_END: TokenId = 0x003F_FFFF;

/// Base `TokenId` for 7-bit 3D Voxel Morton tokens (`0x70_0000..=0x8F_FFFF`).
pub const VOXEL3D_MORTON_BASE: TokenId = 0x0070_0000;
/// Inclusive upper bound for 7-bit 3D Voxel Morton tokens.
pub const VOXEL3D_MORTON_END: TokenId = 0x008F_FFFF;

/// Quantized 5-bit-per-axis normalized 2D bounding box `(x, y, w, h)` in `0..=31`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QuantizedBBox {
    /// Quantized top-left X coordinate (`0..=31`).
    pub x: u8,
    /// Quantized top-left Y coordinate (`0..=31`).
    pub y: u8,
    /// Quantized width (`0..=31`).
    pub w: u8,
    /// Quantized height (`0..=31`).
    pub h: u8,
}

/// Quantized 7-bit-per-axis 3D voxel coordinate `(x, y, z)` in `0..=127`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QuantizedVoxel3D {
    /// Quantized X coordinate (`0..=127`).
    pub x: u8,
    /// Quantized Y coordinate (`0..=127`).
    pub y: u8,
    /// Quantized Z coordinate (`0..=127`).
    pub z: u8,
}

/// Branchless bit-spread of the lower 16 bits of `v` into even bit positions.
#[inline]
pub const fn spread_bits_2d(v: u16) -> u32 {
    let mut x = v as u32;
    x = (x | (x << 8)) & 0x00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333;
    x = (x | (x << 1)) & 0x5555_5555;
    x
}

/// Branchless bit-compact of even bit positions of `v` into the lower 16 bits.
#[inline]
pub const fn compact_bits_2d(v: u32) -> u16 {
    let mut x = v & 0x5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF;
    x as u16
}

/// Interleave 2D coordinates `(x, y)` into a 32-bit Morton (Z-order) code (`x` in even bits, `y` in odd bits).
#[inline]
pub const fn morton2d_encode(x: u16, y: u16) -> u32 {
    spread_bits_2d(x) | (spread_bits_2d(y) << 1)
}

/// De-interleave a 32-bit 2D Morton (Z-order) code back into `(x, y)`.
#[inline]
pub const fn morton2d_decode(z: u32) -> (u16, u16) {
    (compact_bits_2d(z), compact_bits_2d(z >> 1))
}

/// Branchless bit-spread of the lower 10 bits of `v` into every 3rd bit position (`0, 3, 6, ...`).
#[inline]
pub const fn spread_bits_3d(v: u16) -> u32 {
    let mut x = (v as u32) & 0x0000_03FF;
    x = (x | (x << 16)) & 0x0300_00FF;
    x = (x | (x << 8)) & 0x0300_F00F;
    x = (x | (x << 4)) & 0x030C_30C3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

/// Branchless bit-compact of every 3rd bit position (`0, 3, 6, ...`) into the lower 10 bits.
#[inline]
pub const fn compact_bits_3d(v: u32) -> u16 {
    let mut x = v & 0x0924_9249;
    x = (x | (x >> 2)) & 0x030C_30C3;
    x = (x | (x >> 4)) & 0x0300_F00F;
    x = (x | (x >> 8)) & 0x0300_00FF;
    x = (x | (x >> 16)) & 0x0000_03FF;
    x as u16
}

/// Interleave 10-bit 3D coordinates `(x, y, z)` into a 30-bit Morton (Z-order) code.
#[inline]
pub const fn morton3d_encode(x: u16, y: u16, z: u16) -> u32 {
    spread_bits_3d(x) | (spread_bits_3d(y) << 1) | (spread_bits_3d(z) << 2)
}

/// De-interleave a 30-bit 3D Morton (Z-order) code back into `(x, y, z)`.
#[inline]
pub const fn morton3d_decode(code: u32) -> (u16, u16, u16) {
    (
        compact_bits_3d(code),
        compact_bits_3d(code >> 1),
        compact_bits_3d(code >> 2),
    )
}

/// Quantize a `u16` normalized coordinate (`0..=65535` representing `[0.0, 1.0]`) to `bits` precision.
#[inline]
pub const fn quantize_q16(val: u16, bits: u32) -> u16 {
    if bits == 0 || bits >= 16 {
        return val;
    }
    val >> (16 - bits)
}

/// Encode a 5-bit quantized bounding box `(x, y, w, h)` (each clamped to `0..=31`) into a
/// `u24` token in `0x20_0000..=0x2F_FFFF` using 2D Morton Z-order interleaving.
#[inline]
pub const fn encode_bbox_grid5(x: u8, y: u8, w: u8, h: u8) -> TokenId {
    let x5 = (x & 0x1F) as u16;
    let y5 = (y & 0x1F) as u16;
    let w5 = (w & 0x1F) as u16;
    let h5 = (h & 0x1F) as u16;
    let pos_morton = morton2d_encode(x5, y5) & 0x03FF;
    let size_morton = morton2d_encode(w5, h5) & 0x03FF;
    BBOX_MORTON_BASE | (pos_morton << 10) | size_morton
}

/// Encode a Q16 normalized bounding box `(x_q16, y_q16, w_q16, h_q16)` (`0..=65535` = `[0.0, 1.0]`)
/// into a `u24` token in `0x20_0000..=0x2F_FFFF`.
#[inline]
pub const fn encode_bbox_norm_q16(x_q16: u16, y_q16: u16, w_q16: u16, h_q16: u16) -> TokenId {
    encode_bbox_grid5(
        quantize_q16(x_q16, 5) as u8,
        quantize_q16(y_q16, 5) as u8,
        quantize_q16(w_q16, 5) as u8,
        quantize_q16(h_q16, 5) as u8,
    )
}

/// Convert an integer pixel coordinate `v` relative to `dim` into a Q16 normalized
/// coordinate (`0..=65535`) so pixel and Q16 BBox encoders share identical 5-bit bucket
/// boundaries (`quantize_q16(..., 5)`).
#[inline]
const fn pixel_to_q16(v: u32, dim: u64) -> u16 {
    let v64 = v as u64;
    if v64 >= dim {
        return u16::MAX;
    }
    let scaled = ((v64 as u128) * 65_536u128 + ((dim as u128) / 2)) / (dim as u128);
    if scaled > u16::MAX as u128 {
        u16::MAX
    } else {
        scaled as u16
    }
}

/// Encode an integer pixel bounding box `(x, y, w, h)` relative to `(canvas_w, canvas_h)`
/// using pure integer arithmetic into a `u24` token in `0x20_0000..=0x2F_FFFF`.
///
/// Shares the exact same 5-bit quantization bucket boundaries as [`encode_bbox_norm_q16`].
#[inline]
pub const fn encode_bbox_pixels(
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    canvas_w: u32,
    canvas_h: u32,
) -> TokenId {
    let cw = if canvas_w == 0 { 1 } else { canvas_w } as u64;
    let ch = if canvas_h == 0 { 1 } else { canvas_h } as u64;
    encode_bbox_norm_q16(
        pixel_to_q16(x, cw),
        pixel_to_q16(y, ch),
        pixel_to_q16(w, cw),
        pixel_to_q16(h, ch),
    )
}

/// Decode a 2D Morton Z-order bounding box token (`0x20_0000..=0x2F_FFFF`) back into [`QuantizedBBox`].
#[inline]
pub const fn decode_bbox_grid5(token: TokenId) -> Option<QuantizedBBox> {
    if token < BBOX_MORTON_BASE || token > BBOX_MORTON_END {
        return None;
    }
    let code = token - BBOX_MORTON_BASE;
    let pos_morton = (code >> 10) & 0x03FF;
    let size_morton = code & 0x03FF;
    let (x, y) = morton2d_decode(pos_morton);
    let (w, h) = morton2d_decode(size_morton);
    Some(QuantizedBBox {
        x: x as u8,
        y: y as u8,
        w: w as u8,
        h: h as u8,
    })
}

/// Encode a 10-bit 2D point `(x, y)` (each `0..=1023`) into a `u24` token in `0x30_0000..=0x3F_FFFF`.
#[inline]
pub const fn encode_point2d_morton10(x: u16, y: u16) -> TokenId {
    let code = morton2d_encode(x & 0x03FF, y & 0x03FF) & 0x000F_FFFF;
    POINT2D_MORTON_BASE | code
}

/// Decode a 10-bit 2D Morton point token (`0x30_0000..=0x3F_FFFF`) back into `(x, y)`.
#[inline]
pub const fn decode_point2d_morton10(token: TokenId) -> Option<(u16, u16)> {
    if token < POINT2D_MORTON_BASE || token > POINT2D_MORTON_END {
        return None;
    }
    let code = token - POINT2D_MORTON_BASE;
    Some(morton2d_decode(code))
}

/// Encode a 7-bit 3D voxel coordinate `(x, y, z)` (each `0..=127`) into a `u24` token in `0x70_0000..=0x8F_FFFF`.
#[inline]
pub const fn encode_voxel3d(x: u8, y: u8, z: u8) -> TokenId {
    let code = morton3d_encode((x & 0x7F) as u16, (y & 0x7F) as u16, (z & 0x7F) as u16) & 0x001F_FFFF;
    VOXEL3D_MORTON_BASE + code
}

/// Encode a Q16 normalized 3D coordinate `(x_q16, y_q16, z_q16)` into a 7-bit 3D Voxel Morton token.
#[inline]
pub const fn encode_voxel3d_norm_q16(x_q16: u16, y_q16: u16, z_q16: u16) -> TokenId {
    encode_voxel3d(
        quantize_q16(x_q16, 7) as u8,
        quantize_q16(y_q16, 7) as u8,
        quantize_q16(z_q16, 7) as u8,
    )
}

/// Decode a 3D Voxel Morton token (`0x70_0000..=0x8F_FFFF`) back into [`QuantizedVoxel3D`].
#[inline]
pub const fn decode_voxel3d(token: TokenId) -> Option<QuantizedVoxel3D> {
    if token < VOXEL3D_MORTON_BASE || token > VOXEL3D_MORTON_END {
        return None;
    }
    let code = token - VOXEL3D_MORTON_BASE;
    let (x, y, z) = morton3d_decode(code);
    Some(QuantizedVoxel3D {
        x: x as u8,
        y: y as u8,
        z: z as u8,
    })
}
