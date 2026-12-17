//! Zero-dependency, `no_std + alloc`-compatible deterministic 8x8 block SAD
//! motion-vector & scene-cut video tokenizer for Babelea's `u24` visual-motion
//! subrange (`0xF0_F000..=0xF0_FFFF`).
//!
//! Pure integer arithmetic only — zero floating-point operations, guaranteeing
//! bit-exact determinism across `x86_64`, `aarch64`, and `wasm32-unknown-unknown`.
//!
//! ## Token Plane Allocation
//! - `0xF0_F000..=0xF0_FFFF` (4,096 IDs inside [`crate::tokenizer::ModalityPlane::FramingMediaAnchor`]):
//!   strictly disjoint from all Phase 16 planes (including `VISUAL_PATCH` `0x10_0000..=0x1F_FFFF`,
//!   `BBOX_MORTON` `0x20_0000..=0x2F_FFFF`, `POINT2D_MORTON` `0x30_0000..=0x3F_FFFF`, and
//!   `.bsrc` media anchors `0xF1_0000..=0xFF_FFFE`) as well as video framing & PTS tokens
//!   (`0xF0_0100..=0xF0_EFFF`).
//!
//! ## Bit Layout (`u24`, relative to [`VIDEO_MOTION_BASE`])
//! - Bits `0..2`: quantized SAD residual energy level (`0..=3`, 2 bits)
//! - Bits `2..4`: quantized motion magnitude level (`0..=3`, 2 bits)
//! - Bits `4..8`: quantized motion direction (`0..=8`, 4 bits: `0` = static, `1..=8` = 8 compass directions)
//! - Bits `8..12`: reserved (`0` in canonical tokens)

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::fact::TokenId;

/// Base `TokenId` for deterministic 8x8 block SAD visual-motion tokens (`0xF0_F000..=0xF0_FFFF`).
pub const VIDEO_MOTION_BASE: TokenId = 0x00F0_F000;

/// Inclusive upper bound for deterministic 8x8 block SAD visual-motion tokens (`0xF0_FFFF`).
pub const VIDEO_MOTION_END: TokenId = 0x00F0_FFFF;

// Compile-time invariants guaranteeing zero collision with `POINT2D_MORTON` (`0x30_0000..=0x3F_FFFF`),
// video framing & PTS (`0xF0_0100..=0xF0_EFFF`), and `.bsrc` media anchors (`0xF1_0000..=0xFF_FFFE`).
const _: () = {
    assert!(VIDEO_MOTION_BASE == 0x00F0_F000);
    assert!(VIDEO_MOTION_END == 0x00F0_FFFF);
    assert!(VIDEO_MOTION_BASE > crate::tokenizer::spatial_morton::POINT2D_MORTON_END);
    assert!(VIDEO_MOTION_BASE > 0x00F0_EFFF);
    assert!(VIDEO_MOTION_END < crate::tokenizer::multimodal::BSRC_MEDIA_ANCHOR_BASE);
};

/// Side length in pixels of each luma motion-estimation block (`8x8`).
pub const MOTION_BLOCK_SIZE: usize = 8;

/// Maximum possible 8x8 luma block SAD (`64 * 255 = 16_320`).
pub const MAX_BLOCK_SAD: u32 = (MOTION_BLOCK_SIZE * MOTION_BLOCK_SIZE * 255) as u32;

/// 9-way discrete motion direction (`0` = static, `1..=8` = 8 compass directions).
///
/// Directions follow forward block matching from `prev` to `curr`:
/// e.g. `East` (`dx = +1, dy = 0`) means image content shifted right (`+x`) in `curr`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MotionDirection {
    /// No significant displacement (`dx = 0, dy = 0`).
    Static = 0,
    /// Horizontal motion right (`dx = +1, dy = 0`).
    East = 1,
    /// Diagonal motion down-right (`dx = +1, dy = +1`).
    SouthEast = 2,
    /// Vertical motion down (`dx = 0, dy = +1`).
    South = 3,
    /// Diagonal motion down-left (`dx = -1, dy = +1`).
    SouthWest = 4,
    /// Horizontal motion left (`dx = -1, dy = 0`).
    West = 5,
    /// Diagonal motion up-left (`dx = -1, dy = -1`).
    NorthWest = 6,
    /// Vertical motion up (`dx = 0, dy = -1`).
    North = 7,
    /// Diagonal motion up-right (`dx = +1, dy = -1`).
    NorthEast = 8,
}

/// Fixed deterministic search order for the 8 non-static compass directions.
const COMPASS_DIRS: [MotionDirection; 8] = [
    MotionDirection::East,
    MotionDirection::SouthEast,
    MotionDirection::South,
    MotionDirection::SouthWest,
    MotionDirection::West,
    MotionDirection::NorthWest,
    MotionDirection::North,
    MotionDirection::NorthEast,
];

impl MotionDirection {
    /// Decode a 4-bit direction code (`0..=8`) into [`MotionDirection`].
    #[inline]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Static),
            1 => Some(Self::East),
            2 => Some(Self::SouthEast),
            3 => Some(Self::South),
            4 => Some(Self::SouthWest),
            5 => Some(Self::West),
            6 => Some(Self::NorthWest),
            7 => Some(Self::North),
            8 => Some(Self::NorthEast),
            _ => None,
        }
    }

    /// Return the unit integer search offset `(dx, dy)` in `{-1, 0, +1}^2`.
    #[inline]
    pub const fn to_dx_dy(self) -> (i8, i8) {
        match self {
            Self::Static => (0, 0),
            Self::East => (1, 0),
            Self::SouthEast => (1, 1),
            Self::South => (0, 1),
            Self::SouthWest => (-1, 1),
            Self::West => (-1, 0),
            Self::NorthWest => (-1, -1),
            Self::North => (0, -1),
            Self::NorthEast => (1, -1),
        }
    }

    /// Map a sign-normalized `(dx, dy)` pair into its [`MotionDirection`].
    #[inline]
    pub const fn from_dx_dy(dx: i8, dy: i8) -> Self {
        match (dx.signum(), dy.signum()) {
            (0, 0) => Self::Static,
            (1, 0) => Self::East,
            (1, 1) => Self::SouthEast,
            (0, 1) => Self::South,
            (-1, 1) => Self::SouthWest,
            (-1, 0) => Self::West,
            (-1, -1) => Self::NorthWest,
            (0, -1) => Self::North,
            (1, -1) => Self::NorthEast,
            _ => Self::Static,
        }
    }
}

/// Quantized 8x8 motion block payload packed into `0xF0_F000..=0xF0_FFFF`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QuantizedMotionBlock {
    /// Discrete 9-way motion direction (`0` = static, `1..=8` = 8 compass directions).
    pub direction: MotionDirection,
    /// Quantized motion magnitude level (`0..=3`, where `0` = static and `1..=3` = small/medium/large).
    pub magnitude: u8,
    /// Quantized post-compensation SAD residual energy level (`0..=3`, low to high).
    pub residual: u8,
}

/// Pure-integer configuration for [`encode_video_frame_diff`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MotionConfig {
    /// Pixel stride scaling the 3x3 integer search neighborhood `dx, dy in {-1, 0, +1}`.
    /// Must be `>= 1`.
    pub search_stride: u32,
    /// Per-block co-located `(0, 0)` SAD threshold at or below which a block is classified
    /// as [`MotionDirection::Static`] (`0..=16_320`).
    pub block_static_threshold: u32,
    /// Frame mean block SAD threshold at or below which the entire frame is suppressed as static
    /// (`is_static = true`, `motion_tokens` empty).
    pub static_frame_threshold: u32,
    /// Frame mean block SAD threshold strictly above which the frame is flagged as a scene cut
    /// (`is_scene_cut = true`). Must satisfy `scene_cut_threshold >= static_frame_threshold`.
    pub scene_cut_threshold: u32,
}

impl Default for MotionConfig {
    #[inline]
    fn default() -> Self {
        Self {
            search_stride: 2,
            block_static_threshold: 128,
            static_frame_threshold: 128,
            scene_cut_threshold: 4_096,
        }
    }
}

/// Output of [`encode_video_frame_diff`] for a pair of consecutive RGB24 frames.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameDiffOutput {
    /// True when `mean_sad > cfg.scene_cut_threshold`.
    pub is_scene_cut: bool,
    /// True when `!is_scene_cut && mean_sad <= cfg.static_frame_threshold`.
    pub is_static: bool,
    /// Mean co-located 8x8 luma block SAD across the frame (`0..=16_320`).
    pub mean_sad: u32,
    /// Row-major `u24` motion tokens in `0xF0_F000..=0xF0_FFFF` (empty when `is_static == true`).
    pub motion_tokens: Vec<TokenId>,
}

/// Fail-closed validation errors returned by [`encode_video_frame_diff`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotionError {
    /// Frame `width` or `height` was zero.
    ZeroDimensions,
    /// Computing `width * height * 3` or grid dimensions overflowed integer bounds.
    DimensionOverflow,
    /// `prev` or `curr` RGB24 slice length did not equal `width * height * 3`.
    BufferLengthMismatch {
        /// Exact required byte length (`width * height * 3`).
        expected: usize,
        /// Actual byte length of `prev`.
        prev_len: usize,
        /// Actual byte length of `curr`.
        curr_len: usize,
    },
    /// Configuration parameters were invalid (e.g., `search_stride == 0` or
    /// `static_frame_threshold > scene_cut_threshold`).
    InvalidConfig,
}

impl fmt::Display for MotionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::ZeroDimensions => write!(f, "video frame width and height must be non-zero"),
            Self::DimensionOverflow => write!(f, "video frame dimensions overflow buffer size"),
            Self::BufferLengthMismatch {
                expected,
                prev_len,
                curr_len,
            } => write!(
                f,
                "RGB24 frame buffer length mismatch: expected {expected} bytes, got prev={prev_len}, curr={curr_len}"
            ),
            Self::InvalidConfig => write!(
                f,
                "invalid MotionConfig: search_stride must be >= 1 and static_frame_threshold <= scene_cut_threshold"
            ),
        }
    }
}

impl core::error::Error for MotionError {}

/// Convert an sRGB pixel `(r, g, b)` to BT.601 integer luma (`0..=255`).
///
/// Uses the exact same integer weights `(77, 150, 29)` with `+128 >> 8` rounding
/// as [`crate::tokenizer::multimodal::encode_rgb_patch_8x8`].
#[inline]
pub const fn rgb_to_luma_bt601(r: u8, g: u8, b: u8) -> u8 {
    (((77u32 * (r as u32)) + (150u32 * (g as u32)) + (29u32 * (b as u32)) + 128) >> 8) as u8
}

/// Pack a [`QuantizedMotionBlock`] deterministically into a `u24` token in
/// `0xF0_F000..=0xF0_FFFF`.
#[inline]
pub const fn pack_motion_token(block: QuantizedMotionBlock) -> TokenId {
    let dir = (block.direction as u32) & 0x0F;
    let mag = if block.magnitude > 3 {
        3
    } else {
        block.magnitude as u32
    };
    let res = if block.residual > 3 {
        3
    } else {
        block.residual as u32
    };
    VIDEO_MOTION_BASE | (dir << 4) | (mag << 2) | res
}

/// Decode a `u24` visual-motion token (`0xF0_F000..=0xF0_FFFF`) back into
/// [`QuantizedMotionBlock`], returning `None` if out of range or malformed.
#[inline]
pub const fn decode_motion_token(token: TokenId) -> Option<QuantizedMotionBlock> {
    if token < VIDEO_MOTION_BASE || token > VIDEO_MOTION_END {
        return None;
    }
    let code = token - VIDEO_MOTION_BASE;
    if (code >> 8) != 0 {
        return None;
    }
    let dir_code = ((code >> 4) & 0x0F) as u8;
    let Some(direction) = MotionDirection::from_code(dir_code) else {
        return None;
    };
    let magnitude = ((code >> 2) & 0x03) as u8;
    let residual = (code & 0x03) as u8;
    Some(QuantizedMotionBlock {
        direction,
        magnitude,
        residual,
    })
}

/// True iff `token` is a canonical visual-motion token in `0xF0_F000..=0xF0_FFFF`.
#[inline]
pub const fn is_motion_token(token: TokenId) -> bool {
    decode_motion_token(token).is_some()
}

/// Quantize motion-compensation SAD gain (`zero_sad - best_sad`) into levels `1..=3`
/// for non-static blocks (level `0` is reserved for [`MotionDirection::Static`]).
#[inline]
const fn quantize_motion_magnitude(sad_gain: u32) -> u8 {
    if sad_gain < 1_024 {
        1
    } else if sad_gain < 3_072 {
        2
    } else {
        3
    }
}

/// Quantize post-compensation 8x8 block SAD residual energy into 4 levels (`0..=3`).
#[inline]
const fn quantize_sad_residual(best_sad: u32) -> u8 {
    if best_sad < 256 {
        0
    } else if best_sad < 1_024 {
        1
    } else if best_sad < 3_072 {
        2
    } else {
        3
    }
}

/// Borrowed 2D BT.601 luma plane used internally for 8x8 block SAD queries.
struct LumaPlane<'a> {
    data: &'a [u8],
    width: usize,
    height: usize,
}

/// Compute the 8x8 luma Sum of Absolute Differences (SAD) between `prev`
/// anchored at block `(bx, by)` and `curr` shifted by `(dx_px, dy_px)`.
///
/// Out-of-bounds coordinates clamp deterministically to frame borders.
#[inline]
fn block_sad_8x8(
    prev: &LumaPlane<'_>,
    curr: &LumaPlane<'_>,
    bx: usize,
    by: usize,
    dx_px: i64,
    dy_px: i64,
) -> u32 {
    let width = prev.width;
    let max_x = (width - 1) as i64;
    let max_y = (prev.height - 1) as i64;
    let base_x = (bx * MOTION_BLOCK_SIZE) as i64;
    let base_y = (by * MOTION_BLOCK_SIZE) as i64;

    let mut sad: u32 = 0;
    let mut row = 0i64;
    while row < MOTION_BLOCK_SIZE as i64 {
        let py = (base_y + row).clamp(0, max_y) as usize;
        let cy = (base_y + row + dy_px).clamp(0, max_y) as usize;
        let prev_row = py * width;
        let curr_row = cy * width;

        let mut col = 0i64;
        while col < MOTION_BLOCK_SIZE as i64 {
            let px = (base_x + col).clamp(0, max_x) as usize;
            let cx = (base_x + col + dx_px).clamp(0, max_x) as usize;
            let p = prev.data[prev_row + px];
            let c = curr.data[curr_row + cx];
            sad += p.abs_diff(c) as u32;
            col += 1;
        }
        row += 1;
    }
    sad
}

/// Convert an RGB24 buffer (`width * height * 3` bytes) into a contiguous BT.601
/// integer luma plane (`width * height` bytes).
fn rgb24_to_luma_plane(rgb: &[u8], num_pixels: usize) -> Vec<u8> {
    let mut luma = vec![0u8; num_pixels];
    for (i, px) in luma.iter_mut().enumerate() {
        let off = i * 3;
        *px = rgb_to_luma_bt601(rgb[off], rgb[off + 1], rgb[off + 2]);
    }
    luma
}

/// Compute deterministic pure-integer 8x8 block SAD motion tokens, scene-cut detection,
/// and static-frame suppression between two consecutive RGB24 frames (`prev`, `curr`).
///
/// # Errors
/// Returns [`MotionError`] fail-closed if:
/// - `cfg.search_stride == 0` or `cfg.static_frame_threshold > cfg.scene_cut_threshold`
/// - `width == 0` or `height == 0`
/// - `width * height * 3` overflows `usize`
/// - `prev.len() != width * height * 3` or `curr.len() != width * height * 3`
pub fn encode_video_frame_diff(
    prev: &[u8],
    curr: &[u8],
    width: u32,
    height: u32,
    cfg: MotionConfig,
) -> Result<FrameDiffOutput, MotionError> {
    if cfg.search_stride == 0 || cfg.static_frame_threshold > cfg.scene_cut_threshold {
        return Err(MotionError::InvalidConfig);
    }
    if width == 0 || height == 0 {
        return Err(MotionError::ZeroDimensions);
    }

    let w = usize::try_from(width).map_err(|_| MotionError::DimensionOverflow)?;
    let h = usize::try_from(height).map_err(|_| MotionError::DimensionOverflow)?;
    let num_pixels = w.checked_mul(h).ok_or(MotionError::DimensionOverflow)?;
    let expected_bytes = num_pixels
        .checked_mul(3)
        .ok_or(MotionError::DimensionOverflow)?;

    if prev.len() != expected_bytes || curr.len() != expected_bytes {
        return Err(MotionError::BufferLengthMismatch {
            expected: expected_bytes,
            prev_len: prev.len(),
            curr_len: curr.len(),
        });
    }

    let grid_w = w.div_ceil(MOTION_BLOCK_SIZE);
    let grid_h = h.div_ceil(MOTION_BLOCK_SIZE);
    let num_blocks = grid_w
        .checked_mul(grid_h)
        .ok_or(MotionError::DimensionOverflow)?;

    let prev_luma_buf = rgb24_to_luma_plane(prev, num_pixels);
    let curr_luma_buf = rgb24_to_luma_plane(curr, num_pixels);
    let prev_plane = LumaPlane {
        data: &prev_luma_buf,
        width: w,
        height: h,
    };
    let curr_plane = LumaPlane {
        data: &curr_luma_buf,
        width: w,
        height: h,
    };

    // Pass 1: compute co-located (0, 0) block SADs and frame mean SAD.
    let mut zero_sads = Vec::with_capacity(num_blocks);
    let mut total_zero_sad: u64 = 0;
    for by in 0..grid_h {
        for bx in 0..grid_w {
            let z_sad = block_sad_8x8(&prev_plane, &curr_plane, bx, by, 0, 0);
            total_zero_sad += z_sad as u64;
            zero_sads.push(z_sad);
        }
    }

    let mean_sad = (total_zero_sad / (num_blocks as u64)) as u32;
    let is_scene_cut = mean_sad > cfg.scene_cut_threshold;
    let is_static = !is_scene_cut && mean_sad <= cfg.static_frame_threshold;

    if is_static {
        return Ok(FrameDiffOutput {
            is_scene_cut: false,
            is_static: true,
            mean_sad,
            motion_tokens: Vec::new(),
        });
    }

    // Pass 2: 3x3 integer neighborhood search (dx, dy in {-1, 0, +1} * search_stride).
    let stride = cfg.search_stride as i64;
    let mut motion_tokens = Vec::with_capacity(num_blocks);

    for by in 0..grid_h {
        for bx in 0..grid_w {
            let zero_sad = zero_sads[by * grid_w + bx];
            let mut best_sad = zero_sad;
            let mut best_dir = MotionDirection::Static;

            if zero_sad > cfg.block_static_threshold {
                for dir in COMPASS_DIRS {
                    let (dx, dy) = dir.to_dx_dy();
                    let cand_sad = block_sad_8x8(
                        &prev_plane,
                        &curr_plane,
                        bx,
                        by,
                        (dx as i64) * stride,
                        (dy as i64) * stride,
                    );
                    if cand_sad < best_sad {
                        best_sad = cand_sad;
                        best_dir = dir;
                    }
                }
            }

            let magnitude = if best_dir == MotionDirection::Static {
                0
            } else {
                quantize_motion_magnitude(zero_sad.saturating_sub(best_sad))
            };
            let residual = quantize_sad_residual(best_sad);

            motion_tokens.push(pack_motion_token(QuantizedMotionBlock {
                direction: best_dir,
                magnitude,
                residual,
            }));
        }
    }

    Ok(FrameDiffOutput {
        is_scene_cut,
        is_static: false,
        mean_sad,
        motion_tokens,
    })
}

/// Encode consecutive frame pairs `(frames[i], frames[i + 1])` across a video sequence.
///
/// Returns an empty vector when `frames.len() < 2`.
pub fn encode_video_sequence_diffs(
    frames: &[&[u8]],
    width: u32,
    height: u32,
    cfg: MotionConfig,
) -> Result<Vec<FrameDiffOutput>, MotionError> {
    if frames.len() < 2 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(frames.len() - 1);
    for pair in frames.windows(2) {
        out.push(encode_video_frame_diff(pair[0], pair[1], width, height, cfg)?);
    }
    Ok(out)
}
