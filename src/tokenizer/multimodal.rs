//! Phase 16 (v0.5.0): `u24` Upper 4-bit Modality Plane Specification, Zero-Dep
//! Deterministic Multimodal Tokenizers, and O(1) Sparse Inspection Codec.
//!
//! Strictly `no_std + alloc`-compatible and pure integer / fixed-point arithmetic only,
//! guaranteeing bit-exact determinism across `x86_64`, `aarch64`, and `wasm32-unknown-unknown`.
//!
//! ## `u24` Upper 4-bit Plane Allocation (`plane = (id >> 20) as u8`)
//! - `0x0` (`0x00_0000..=0x0F_FFFF`, 1,048,576 IDs): [`ModalityPlane::TextBpe`]
//! - `0x1..=0x3` (`0x10_0000..=0x3F_FFFF`, 3,145,728 IDs): [`ModalityPlane::VisualSpatial`]
//!   - `0x10_0000..=0x1F_FFFF`: 8x8 Integer DCT + quantized OKLab/luma-chroma visual patch tokens
//!   - `0x20_0000..=0x2F_FFFF`: 2D Morton Z-order spatial layout BBox tokens
//!   - `0x30_0000..=0x3F_FFFF`: 10-bit 2D Morton spatial point tokens
//! - `0x4..=0x6` (`0x40_0000..=0x6F_FFFF`, 3,145,728 IDs): [`ModalityPlane::AudioRvq`]
//!   - `0x40_0000..=0x4F_FFFF`: Deterministic acoustic frame fingerprint tokens
//!   - `0x50_0000..=0x6F_FFFF`: Reversible multi-stage RVQ `(codebook_idx, code_id)` tokens
//! - `0x7..=0x9` (`0x70_0000..=0x9F_FFFF`, 3,145,728 IDs): [`ModalityPlane::GeometryTimeSeries`]
//!   - `0x70_0000..=0x8F_FFFF`: 3D Voxel Morton `(x7, y7, z7)` tokens
//!   - `0x90_0000..=0x9F_FFFF`: 1D Time-Series normalized slope Shapelet tokens
//! - `0xA..=0xE` (`0xA0_0000..=0xEF_FFFF`, 5,242,880 IDs): [`ModalityPlane::ExternalVqSlots`]
//! - `0xF` (`0xF0_0000..=0xFF_FFFE`, plus sentinel `0xFF_FFFF`): [`ModalityPlane::FramingMediaAnchor`]

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Write as _};

use crate::fact::TokenId;
use crate::tokenizer::acoustic_rvq::{
    decode_acoustic_fingerprint, unpack_rvq_default, AUDIO_FINGERPRINT_BASE, AUDIO_FINGERPRINT_END,
    AUDIO_RVQ_BASE, AUDIO_RVQ_END,
};
use crate::tokenizer::spatial_morton::{
    decode_bbox_grid5, decode_point2d_morton10, decode_voxel3d, BBOX_MORTON_BASE, BBOX_MORTON_END,
    POINT2D_MORTON_BASE, POINT2D_MORTON_END, VOXEL3D_MORTON_BASE, VOXEL3D_MORTON_END,
};

/// Maximum valid `u24` token ID (`0xFF_FFFF`).
pub const U24_TOKEN_MAX: TokenId = 0x00FF_FFFF;

/// Inclusive upper bound of the Text BPE plane (`0x0F_FFFF`).
pub const TEXT_BPE_PLANE_END: TokenId = 0x000F_FFFF;

/// First reserved multimodal `u24` token ID (`0x10_0000`, equal to `DENSE_RANK_CAP`).
pub const MULTIMODAL_PLANE_START: TokenId = 0x0010_0000;

/// Base `TokenId` for 8x8 integer DCT + quantized OKLab visual patch tokens (`0x10_0000..=0x1F_FFFF`).
pub const VISUAL_PATCH_BASE: TokenId = 0x0010_0000;
/// Inclusive upper bound for 8x8 visual patch tokens.
pub const VISUAL_PATCH_END: TokenId = 0x001F_FFFF;

/// Base `TokenId` for 1D time-series normalized slope Shapelet tokens (`0x90_0000..=0x9F_FFFF`).
pub const TIMESERIES_SHAPELET_BASE: TokenId = 0x0090_0000;
/// Inclusive upper bound for 1D time-series Shapelet tokens.
pub const TIMESERIES_SHAPELET_END: TokenId = 0x009F_FFFF;

/// Base `TokenId` for external VQ codebook slots (`0xA0_0000..=0xEF_FFFF`).
pub const EXTERNAL_VQ_BASE: TokenId = 0x00A0_0000;
/// Inclusive upper bound for external VQ codebook slots.
pub const EXTERNAL_VQ_END: TokenId = 0x00EF_FFFF;
/// Total capacity of the external VQ slot plane (`5,242,880` IDs = `80 * 65_536`).
pub const EXTERNAL_VQ_CAPACITY: u32 = EXTERNAL_VQ_END - EXTERNAL_VQ_BASE + 1;
/// Number of default 64K-entry external VQ slots (`0..80`).
pub const EXTERNAL_VQ_DEFAULT_SLOTS: u8 = 80;

/// Base `TokenId` for modality framing & `.bsrc` media anchor plane (`0xF0_0000..=0xFF_FFFF`).
pub const MODALITY_FRAMING_BASE: TokenId = 0x00F0_0000;
/// Start of an image patch sequence (`<|img_start|>`).
pub const IMG_START: TokenId = 0x00F0_0000;
/// End of an image patch sequence (`<|img_end|>`).
pub const IMG_END: TokenId = 0x00F0_0001;
/// Row break within a 2D image patch grid (`<|img_row|>`).
pub const IMG_ROW: TokenId = 0x00F0_0002;
/// Start of an acoustic / RVQ sequence (`<|audio_start|>`).
pub const AUDIO_START: TokenId = 0x00F0_0003;
/// End of an acoustic / RVQ sequence (`<|audio_end|>`).
pub const AUDIO_END: TokenId = 0x00F0_0004;
/// Spatial bounding-box layout anchor (`<|bbox_anchor|>`).
pub const BBOX_ANCHOR: TokenId = 0x00F0_0005;
/// Start of a 3D voxel sequence (`<|voxel_start|>`).
pub const VOXEL_START: TokenId = 0x00F0_0006;
/// End of a 3D voxel sequence (`<|voxel_end|>`).
pub const VOXEL_END: TokenId = 0x00F0_0007;
/// Start of a 1D time-series shapelet sequence (`<|series_start|>`).
pub const SERIES_START: TokenId = 0x00F0_0008;
/// End of a 1D time-series shapelet sequence (`<|series_end|>`).
pub const SERIES_END: TokenId = 0x00F0_0009;
/// Start of an external VQ codebook token sequence (`<|vq_start|>`).
pub const EXT_VQ_START: TokenId = 0x00F0_000A;
/// End of an external VQ codebook token sequence (`<|vq_end|>`).
pub const EXT_VQ_END: TokenId = 0x00F0_000B;
/// Generic `.bsrc` raw media span reference token (`<|bsrc_media_ref|>`).
pub const BSRC_MEDIA_REF: TokenId = 0x00F0_0010;

/// Base `TokenId` for indexed `.bsrc` raw media span anchor tokens (`0xF1_0000..=0xFF_FFFE`).
pub const BSRC_MEDIA_ANCHOR_BASE: TokenId = 0x00F1_0000;
/// Inclusive upper bound for indexed `.bsrc` raw media span anchor tokens.
pub const BSRC_MEDIA_ANCHOR_END: TokenId = 0x00FF_FFFE;
/// Maximum media span index encodable in an indexed `.bsrc` media anchor token (`983_038`).
pub const BSRC_MEDIA_ANCHOR_MAX_IDX: u32 = BSRC_MEDIA_ANCHOR_END - BSRC_MEDIA_ANCHOR_BASE;

/// Reserved `u24` sentinel token ID (`0xFF_FFFF`).
pub const MODALITY_SENTINEL: TokenId = 0x00FF_FFFF;

/// Modality plane classification derived in O(1) from the upper 4 bits `plane = (id >> 20) as u8`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModalityPlane {
    /// `0x0` (`0x00_0000..=0x0F_FFFF`, 1,048,576 IDs): Text BPE vocabulary plane.
    TextBpe = 0,
    /// `0x1..=0x3` (`0x10_0000..=0x3F_FFFF`, 3,145,728 IDs): Visual / Spatial Patch & Layout plane.
    VisualSpatial = 1,
    /// `0x4..=0x6` (`0x40_0000..=0x6F_FFFF`, 3,145,728 IDs): Audio / Acoustic & RVQ plane.
    AudioRvq = 2,
    /// `0x7..=0x9` (`0x70_0000..=0x9F_FFFF`, 3,145,728 IDs): Geometry / Time-Series / Motif plane.
    GeometryTimeSeries = 3,
    /// `0xA..=0xE` (`0xA0_0000..=0xEF_FFFF`, 5,242,880 IDs): External VQ Codebook Slots plane.
    ExternalVqSlots = 4,
    /// `0xF` (`0xF0_0000..=0xFF_FFFF`, 1,048,576 IDs): Modality Framing, MediaAnchor & Sentinel.
    FramingMediaAnchor = 5,
}

/// 16-entry branchless lookup table mapping `plane = (id >> 20) & 0x0F` to [`ModalityPlane`].
const PLANE_LUT: [ModalityPlane; 16] = [
    ModalityPlane::TextBpe,            // 0x0
    ModalityPlane::VisualSpatial,      // 0x1
    ModalityPlane::VisualSpatial,      // 0x2
    ModalityPlane::VisualSpatial,      // 0x3
    ModalityPlane::AudioRvq,           // 0x4
    ModalityPlane::AudioRvq,           // 0x5
    ModalityPlane::AudioRvq,           // 0x6
    ModalityPlane::GeometryTimeSeries, // 0x7
    ModalityPlane::GeometryTimeSeries, // 0x8
    ModalityPlane::GeometryTimeSeries, // 0x9
    ModalityPlane::ExternalVqSlots,    // 0xA
    ModalityPlane::ExternalVqSlots,    // 0xB
    ModalityPlane::ExternalVqSlots,    // 0xC
    ModalityPlane::ExternalVqSlots,    // 0xD
    ModalityPlane::ExternalVqSlots,    // 0xE
    ModalityPlane::FramingMediaAnchor, // 0xF
];

impl ModalityPlane {
    /// Branchless O(1) classification of any `u24` token ID (`id <= 0xFF_FFFF`) using
    /// `plane = ((id >> 20) & 0x0F) as usize`.
    #[inline]
    pub const fn from_u24_branchless(id: TokenId) -> Self {
        PLANE_LUT[((id >> 20) & 0x0F) as usize]
    }

    /// Classify a `TokenId` into its [`ModalityPlane`], returning `None` if `id > 0xFF_FFFF`.
    #[inline]
    pub const fn classify(id: TokenId) -> Option<Self> {
        if id > U24_TOKEN_MAX {
            None
        } else {
            Some(Self::from_u24_branchless(id))
        }
    }

    /// Return the inclusive `(start, end)` `TokenId` bounds for this plane.
    #[inline]
    pub const fn range(self) -> (TokenId, TokenId) {
        match self {
            Self::TextBpe => (0x0000_0000, 0x000F_FFFF),
            Self::VisualSpatial => (0x0010_0000, 0x003F_FFFF),
            Self::AudioRvq => (0x0040_0000, 0x006F_FFFF),
            Self::GeometryTimeSeries => (0x0070_0000, 0x009F_FFFF),
            Self::ExternalVqSlots => (0x00A0_0000, 0x00EF_FFFF),
            Self::FramingMediaAnchor => (0x00F0_0000, 0x00FF_FFFF),
        }
    }

    /// Return the total number of `TokenId`s allocated to this plane.
    #[inline]
    pub const fn capacity(self) -> u32 {
        let (s, e) = self.range();
        e - s + 1
    }

    /// True iff `id` belongs to the Text BPE plane (`0x00_0000..=0x0F_FFFF`).
    #[inline]
    pub const fn is_text_bpe(id: TokenId) -> bool {
        id <= TEXT_BPE_PLANE_END
    }

    /// True iff `id` is a valid non-sentinel multimodal or framing `u24` token (`0x10_0000..=0xFF_FFFE`).
    #[inline]
    pub const fn is_multimodal(id: TokenId) -> bool {
        id >= MULTIMODAL_PLANE_START && id < MODALITY_SENTINEL
    }

    /// True iff `id` is a modality content token (planes `0x1..=0xE`: `0x10_0000..=0xEF_FFFF`).
    #[inline]
    pub const fn is_multimodal_content(id: TokenId) -> bool {
        id >= MULTIMODAL_PLANE_START && id <= EXTERNAL_VQ_END
    }

    /// True iff `id` is a framing or `.bsrc` media anchor token (`0xF0_0000..=0xFF_FFFE`).
    #[inline]
    pub const fn is_framing_or_anchor(id: TokenId) -> bool {
        id >= MODALITY_FRAMING_BASE && id < MODALITY_SENTINEL
    }

    /// True iff `id` is the reserved `u24` sentinel (`0xFF_FFFF`).
    #[inline]
    pub const fn is_sentinel(id: TokenId) -> bool {
        id == MODALITY_SENTINEL
    }
}

/// Encode an indexed `.bsrc` raw media span anchor token (`0xF1_0000..=0xFF_FFFE`).
#[inline]
pub const fn encode_bsrc_media_anchor(media_idx: u32) -> Option<TokenId> {
    if media_idx > BSRC_MEDIA_ANCHOR_MAX_IDX {
        None
    } else {
        Some(BSRC_MEDIA_ANCHOR_BASE + media_idx)
    }
}

/// Decode an indexed `.bsrc` raw media span anchor token (`0xF1_0000..=0xFF_FFFE`) into its `media_idx`.
#[inline]
pub const fn decode_bsrc_media_anchor(token: TokenId) -> Option<u32> {
    if token < BSRC_MEDIA_ANCHOR_BASE || token > BSRC_MEDIA_ANCHOR_END {
        None
    } else {
        Some(token - BSRC_MEDIA_ANCHOR_BASE)
    }
}

// ============================================================================
// Visual / Spatial Plane: 8x8 Integer DCT + Fixed-Point OKLab Patch Tokenizer
// ============================================================================

/// Quantized 20-bit visual patch code packed into `0x10_0000..=0x1F_FFFF`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QuantizedVisualPatch {
    /// Quantized OKLab perceptual lightness `L` (`0..=15`, 4 bits).
    pub l_q: u8,
    /// Quantized OKLab green-red chroma `a` (`0..=7`, 3 bits, `4` = neutral).
    pub a_q: u8,
    /// Quantized OKLab blue-yellow chroma `b` (`0..=7`, 3 bits, `4` = neutral).
    pub b_q: u8,
    /// Quantized horizontal 8x8 DCT low-frequency gradient `AC(0,1)` (`0..=15`, 4 bits, `8` = flat).
    pub ac_h_q: u8,
    /// Quantized vertical 8x8 DCT low-frequency gradient `AC(1,0)` (`0..=15`, 4 bits, `8` = flat).
    pub ac_v_q: u8,
    /// Quantized diagonal / texture energy `AC(1,1)` (`0..=3`, 2 bits).
    pub ac_d_q: u8,
}

/// Pack a [`QuantizedVisualPatch`] into a `u24` token in `0x10_0000..=0x1F_FFFF`.
#[inline]
pub const fn pack_visual_patch(p: QuantizedVisualPatch) -> TokenId {
    let code = (((p.l_q & 0x0F) as u32) << 16)
        | (((p.a_q & 0x07) as u32) << 13)
        | (((p.b_q & 0x07) as u32) << 10)
        | (((p.ac_h_q & 0x0F) as u32) << 6)
        | (((p.ac_v_q & 0x0F) as u32) << 2)
        | ((p.ac_d_q & 0x03) as u32);
    VISUAL_PATCH_BASE | code
}

/// Decode a visual patch token (`0x10_0000..=0x1F_FFFF`) back into [`QuantizedVisualPatch`].
#[inline]
pub const fn decode_visual_patch(token: TokenId) -> Option<QuantizedVisualPatch> {
    if token < VISUAL_PATCH_BASE || token > VISUAL_PATCH_END {
        return None;
    }
    let code = token - VISUAL_PATCH_BASE;
    Some(QuantizedVisualPatch {
        l_q: ((code >> 16) & 0x0F) as u8,
        a_q: ((code >> 13) & 0x07) as u8,
        b_q: ((code >> 10) & 0x07) as u8,
        ac_h_q: ((code >> 6) & 0x0F) as u8,
        ac_v_q: ((code >> 2) & 0x0F) as u8,
        ac_d_q: (code & 0x03) as u8,
    })
}

/// Exact integer cube root `floor(cbrt(n))` via deterministic binary search (no floats).
#[inline]
const fn icbrt_u64(n: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    let mut lo: u64 = 0;
    let mut hi: u64 = 2_642_245; // floor(cbrt(u64::MAX))
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let cube = mid.saturating_mul(mid).saturating_mul(mid);
        if cube <= n {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Fixed-point sRGB `[0..=255]` to approximate OKLab `(L_q10, a_q10, b_q10)` using pure integer math.
///
/// Uses Björn Ottosson's OKLab LMS linear matrices scaled to Q10 (`1024 = 1.0`) and exact integer
/// cube root (`icbrt_u64`), eliminating all floating-point non-determinism across CPU ISAs.
#[inline]
fn srgb_to_oklab_q10(r: u8, g: u8, b: u8) -> (i32, i32, i32) {
    // Approximate gamma 2.0 linearization in Q16: (c * c) maps 0..=255 -> 0..=65025 (~Q16).
    let rl = (r as u64) * (r as u64);
    let gl = (g as u64) * (g as u64);
    let bl = (b as u64) * (b as u64);

    // LMS in Q26 (coefficients scaled by 1024, input ~65025 -> max ~66_585_600).
    let l_lin = 422 * rl + 549 * gl + 53 * bl;
    let m_lin = 217 * rl + 697 * gl + 110 * bl;
    let s_lin = 90 * rl + 297 * gl + 637 * bl;

    // Scale into Q30 before integer cube root so cbrt yields Q10 (~0..=1024).
    // Note: max(l_lin) = 1024 * 65025 = 66_585_600. Multiply by 16_125 -> ~1.0737e12 (~1024^3).
    let l_c = icbrt_u64(l_lin.saturating_mul(16_125)) as i64;
    let m_c = icbrt_u64(m_lin.saturating_mul(16_125)) as i64;
    let s_c = icbrt_u64(s_lin.saturating_mul(16_125)) as i64;

    // OKLab linear transform (coefficients scaled by 1024):
    // L =  0.2104542553*l + 0.7936177850*m - 0.0040720468*s
    // a =  1.9779984951*l - 2.4285922050*m + 0.4505937099*s
    // b =  0.0259040371*l + 0.7827717662*m - 0.8086757660*s
    let ok_l = (216 * l_c + 813 * m_c - 4 * s_c) >> 10;
    let ok_a = (2025 * l_c - 2487 * m_c + 461 * s_c) >> 10;
    let ok_b = (27 * l_c + 802 * m_c - 828 * s_c) >> 10;

    (ok_l as i32, ok_a as i32, ok_b as i32)
}

/// Scaled 8-point DCT-II basis for `k = 1` (`cos((2*n + 1) * pi / 16) * 1024`).
const DCT_COS1_Q10: [i32; 8] = [1004, 851, 569, 200, -200, -569, -851, -1004];

/// Encode an 8x8 RGB pixel patch (`64` pixels in row-major order) into a deterministic
/// `u24` visual patch token (`0x10_0000..=0x1F_FFFF`) using integer 8x8 DCT low-frequency
/// gradients and fixed-point OKLab color quantization.
pub fn encode_rgb_patch_8x8(rgb: &[[u8; 3]; 64]) -> TokenId {
    let mut sum_r: u32 = 0;
    let mut sum_g: u32 = 0;
    let mut sum_b: u32 = 0;
    let mut luma = [0i32; 64];

    for (i, &[r, g, b]) in rgb.iter().enumerate() {
        sum_r += r as u32;
        sum_g += g as u32;
        sum_b += b as u32;
        // BT.601 integer luma in 0..=255
        luma[i] = ((77 * (r as i32) + 150 * (g as i32) + 29 * (b as i32)) + 128) >> 8;
    }

    let mean_r = ((sum_r + 32) >> 6) as u8;
    let mean_g = ((sum_g + 32) >> 6) as u8;
    let mean_b = ((sum_b + 32) >> 6) as u8;
    let (ok_l, ok_a, ok_b) = srgb_to_oklab_q10(mean_r, mean_g, mean_b);

    // Quantize OKLab: L in [0..=1024] -> 4 bits (0..=15); a,b in [-320..=+320] -> 3 bits (0..=7).
    let l_q = ((ok_l.clamp(0, 1024) * 15 + 512) / 1024) as u8;
    let a_q = (((ok_a.clamp(-320, 320) + 320) * 7 + 320) / 640) as u8;
    let b_q = (((ok_b.clamp(-320, 320) + 320) * 7 + 320) / 640) as u8;

    // 2D Integer DCT low-frequency coefficients: AC(0,1) horizontal, AC(1,0) vertical, AC(1,1) diagonal.
    let mut ac_h: i64 = 0;
    let mut ac_v: i64 = 0;
    let mut ac_d: i64 = 0;
    for y in 0..8 {
        let cy = DCT_COS1_Q10[y] as i64;
        for x in 0..8 {
            let cx = DCT_COS1_Q10[x] as i64;
            let px = luma[y * 8 + x] as i64;
            ac_h += px * cx;
            ac_v += px * cy;
            ac_d += px * ((cx * cy) >> 10);
        }
    }
    // Max |ac_h| = 255 * 8 * (1004+851+569+200) = ~5.35M; normalize by >> 16 into approx [-82..=+82].
    let ac_h_norm = (ac_h >> 16) as i32;
    let ac_v_norm = (ac_v >> 16) as i32;
    let ac_d_abs = (ac_d.abs() >> 16) as i32;

    let ac_h_q = ((ac_h_norm.clamp(-64, 63) + 64) >> 3).clamp(0, 15) as u8;
    let ac_v_q = ((ac_v_norm.clamp(-64, 63) + 64) >> 3).clamp(0, 15) as u8;
    let ac_d_q = (ac_d_abs >> 3).clamp(0, 3) as u8;

    pack_visual_patch(QuantizedVisualPatch {
        l_q,
        a_q,
        b_q,
        ac_h_q,
        ac_v_q,
        ac_d_q,
    })
}

/// Encode an 8x8 grayscale luma patch (`64` bytes) into a deterministic `u24` visual patch token.
pub fn encode_luma_patch_8x8(luma: &[u8; 64]) -> TokenId {
    let mut rgb = [[0u8; 3]; 64];
    for i in 0..64 {
        let v = luma[i];
        rgb[i] = [v, v, v];
    }
    encode_rgb_patch_8x8(&rgb)
}

/// Tile an RGB24 image (`rgb.len() >= width * height * 3`) into 8x8 patches framed with
/// [`IMG_START`], [`IMG_ROW`] between patch rows, and [`IMG_END`].
///
/// Edge patches smaller than 8x8 clamp to the border pixel deterministically.
pub fn encode_rgb_image_patches(rgb: &[u8], width: usize, height: usize) -> Vec<TokenId> {
    let mut out = Vec::new();
    out.push(IMG_START);
    let Some(required_bytes) = width.checked_mul(height).and_then(|n| n.checked_mul(3)) else {
        out.push(IMG_END);
        return out;
    };
    if width == 0 || height == 0 || rgb.len() < required_bytes {
        out.push(IMG_END);
        return out;
    }

    let grid_w = width.div_ceil(8);
    let grid_h = height.div_ceil(8);
    out.reserve(grid_w * grid_h + grid_h + 2);

    for py in 0..grid_h {
        if py > 0 {
            out.push(IMG_ROW);
        }
        for px in 0..grid_w {
            let mut patch = [[0u8; 3]; 64];
            for dy in 0..8 {
                let sy = (py * 8 + dy).min(height - 1);
                for dx in 0..8 {
                    let sx = (px * 8 + dx).min(width - 1);
                    let idx = (sy * width + sx) * 3;
                    patch[dy * 8 + dx] = [rgb[idx], rgb[idx + 1], rgb[idx + 2]];
                }
            }
            out.push(encode_rgb_patch_8x8(&patch));
        }
    }

    out.push(IMG_END);
    out
}

// ============================================================================
// Geometry / Time-Series Plane: 1D Normalized Slope Shapelet Tokenizer
// ============================================================================

/// Pack a 5-segment quantized slope shapelet (`[i8; 5]`, each in `-8..=+7`) into a `u24`
/// token in `0x90_0000..=0x9F_FFFF`.
#[inline]
pub const fn pack_timeseries_shapelet(slopes: [i8; 5]) -> TokenId {
    let mut code: u32 = 0;
    let mut i = 0;
    while i < 5 {
        let clamped = if slopes[i] < -8 {
            -8
        } else if slopes[i] > 7 {
            7
        } else {
            slopes[i]
        };
        let nibble = (clamped + 8) as u32;
        code |= (nibble & 0x0F) << (16 - i * 4);
        i += 1;
    }
    TIMESERIES_SHAPELET_BASE | code
}

/// Decode a 1D time-series Shapelet token (`0x90_0000..=0x9F_FFFF`) back into its 5 quantized
/// signed slopes (`-8..=+7`).
#[inline]
pub const fn decode_timeseries_shapelet(token: TokenId) -> Option<[i8; 5]> {
    if token < TIMESERIES_SHAPELET_BASE || token > TIMESERIES_SHAPELET_END {
        return None;
    }
    let code = token - TIMESERIES_SHAPELET_BASE;
    Some([
        (((code >> 16) & 0x0F) as i8) - 8,
        (((code >> 12) & 0x0F) as i8) - 8,
        (((code >> 8) & 0x0F) as i8) - 8,
        (((code >> 4) & 0x0F) as i8) - 8,
        ((code & 0x0F) as i8) - 8,
    ])
}

/// Encode a 1D integer/fixed-point time-series window into a normalized 5-segment slope
/// Shapelet token (`0x90_0000..=0x9F_FFFF`) using pure integer arithmetic.
pub fn encode_timeseries_shapelet(window: &[i32]) -> TokenId {
    if window.len() < 2 {
        return pack_timeseries_shapelet([0, 0, 0, 0, 0]);
    }

    let mut min_v = i64::MAX;
    let mut max_v = i64::MIN;
    for &v in window {
        let vi = v as i64;
        if vi < min_v {
            min_v = vi;
        }
        if vi > max_v {
            max_v = vi;
        }
    }
    let range = (max_v - min_v).max(1);

    // Sample 6 evenly spaced anchor points along `window` (pure integer interpolation),
    // keeping them scaled by denominator 5 (`a * 5 + (b - a) * rem`) until the final
    // quantization `(delta * 7) / (range * 5)` so positive amplitude scaling (e.g. `[0, 1]`
    // vs `[0, 10]`) is strictly invariant with zero premature integer truncation or overflow.
    let last = window.len() - 1;
    let mut anchors_x5 = [0i128; 6];
    for (k, slot) in anchors_x5.iter_mut().enumerate() {
        let num = (k as u128) * (last as u128);
        let idx = (num / 5) as usize;
        let rem = (num % 5) as i128;
        if rem == 0 || idx >= last {
            *slot = (window[idx] as i128) * 5;
        } else {
            let a = window[idx] as i128;
            let b = window[idx + 1] as i128;
            *slot = a * 5 + (b - a) * rem;
        }
    }

    let denom = (range as i128) * 5;
    let mut slopes = [0i8; 5];
    for k in 0..5 {
        let delta_x5 = anchors_x5[k + 1] - anchors_x5[k];
        // Scale delta / range into [-7, +7] (with -8 reserved for steepest drop).
        let q = (delta_x5 * 7) / denom;
        slopes[k] = q.clamp(-8, 7) as i8;
    }
    pack_timeseries_shapelet(slopes)
}

/// Encode a 1D time-series into framed Shapelet tokens (`[SERIES_START, s_0, ..., SERIES_END]`).
pub fn encode_timeseries_windows(series: &[i32], window_len: usize, hop_len: usize) -> Vec<TokenId> {
    let wlen = window_len.max(2);
    let hop = hop_len.max(1);
    let mut out = Vec::new();
    out.push(SERIES_START);
    if series.is_empty() {
        out.push(SERIES_END);
        return out;
    }
    let mut offset = 0usize;
    while offset < series.len() {
        let end = offset.saturating_add(wlen).min(series.len());
        out.push(encode_timeseries_shapelet(&series[offset..end]));
        if end == series.len() {
            break;
        }
        offset = offset.saturating_add(hop);
    }
    out.push(SERIES_END);
    out
}

// ============================================================================
// External VQ Slots Plane (`0xA0_0000..=0xEF_FFFF`)
// ============================================================================

/// Pack `(slot_id, code_id)` into the default 64K-per-slot external VQ layout
/// (`slot_id` in `0..80`, `code_id` in `0..=65_535`) within `0xA0_0000..=0xEF_FFFF`.
#[inline]
pub const fn pack_external_vq(slot_id: u8, code_id: u16) -> Option<TokenId> {
    if slot_id >= EXTERNAL_VQ_DEFAULT_SLOTS {
        return None;
    }
    Some(EXTERNAL_VQ_BASE + ((slot_id as u32) << 16) + (code_id as u32))
}

/// Unpack a default external VQ token (`0xA0_0000..=0xEF_FFFF`) back into `(slot_id, code_id)`.
#[inline]
pub const fn unpack_external_vq(token: TokenId) -> Option<(u8, u16)> {
    if token < EXTERNAL_VQ_BASE || token > EXTERNAL_VQ_END {
        return None;
    }
    let offset = token - EXTERNAL_VQ_BASE;
    let slot_id = (offset >> 16) as u8;
    let code_id = (offset & 0xFFFF) as u16;
    Some((slot_id, code_id))
}

/// Configurable bidirectional `(slot_id, code_id)` projector over `0xA0_0000..=0xEF_FFFF`
/// for external VQ codebooks (VQGAN, TiTok, EnCodec, Chameleon, etc.).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExternalVqProjector {
    num_slots: u32,
    codes_per_slot: u32,
}

impl ExternalVqProjector {
    /// Construct a validated projector for `num_slots` codebooks of `codes_per_slot` entries each.
    #[inline]
    pub const fn new(num_slots: u32, codes_per_slot: u32) -> Option<Self> {
        if num_slots == 0 || codes_per_slot == 0 {
            return None;
        }
        let Some(total) = num_slots.checked_mul(codes_per_slot) else {
            return None;
        };
        if total > EXTERNAL_VQ_CAPACITY {
            return None;
        }
        Some(Self {
            num_slots,
            codes_per_slot,
        })
    }

    /// Number of codebook slots.
    #[inline]
    pub const fn num_slots(&self) -> u32 {
        self.num_slots
    }

    /// Number of codes in each slot.
    #[inline]
    pub const fn codes_per_slot(&self) -> u32 {
        self.codes_per_slot
    }

    /// Project `(slot_id, code_id)` to a `u24` token in `0xA0_0000..=0xEF_FFFF`.
    #[inline]
    pub const fn encode(&self, slot_id: u32, code_id: u32) -> Option<TokenId> {
        if slot_id >= self.num_slots || code_id >= self.codes_per_slot {
            return None;
        }
        Some(EXTERNAL_VQ_BASE + slot_id * self.codes_per_slot + code_id)
    }

    /// Recover `(slot_id, code_id)` from a `u24` token in `0xA0_0000..=0xEF_FFFF`.
    #[inline]
    pub const fn decode(&self, token: TokenId) -> Option<(u32, u32)> {
        if token < EXTERNAL_VQ_BASE || token > EXTERNAL_VQ_END {
            return None;
        }
        let offset = token - EXTERNAL_VQ_BASE;
        if offset >= self.num_slots * self.codes_per_slot {
            return None;
        }
        Some((offset / self.codes_per_slot, offset % self.codes_per_slot))
    }
}

// ============================================================================
// O(1) Zero-Heap-Table Sparse Inspection Codec (`ModalityTokenCodec`)
// ============================================================================

/// Fixed-capacity stack string writer used by [`ModalityTokenCodec::format_inspection_tag_stack`]
/// to render structured inspection tags with zero heap allocations.
struct StackBufWriter<'a> {
    buf: &'a mut [u8],
    len: usize,
}

impl<'a> StackBufWriter<'a> {
    #[inline]
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, len: 0 }
    }

}

impl fmt::Write for StackBufWriter<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        let avail = self.buf.len().saturating_sub(self.len);
        let n = bytes.len().min(avail);
        self.buf[self.len..self.len + n].copy_from_slice(&bytes[..n]);
        self.len += n;
        Ok(())
    }
}

/// O(1) sparse decoder for upper `u24` multimodal tokens (`0x10_0000..=0xFF_FFFF`).
///
/// Invoked by `BvocabView` and `BvocabCodec` whenever `token >= DENSE_RANK_CAP (0x10_0000)`,
/// avoiding any 16M-entry dense table allocation while rendering structured inspection tags.
pub struct ModalityTokenCodec;

impl ModalityTokenCodec {
    /// Format an upper `u24` token (`0x10_0000..=0xFF_FFFF`) into a caller-provided stack buffer
    /// with **zero heap allocations**. Returns `None` if `id < 0x10_0000` or `id > 0xFF_FFFF`.
    pub fn format_inspection_tag_stack(
        id: TokenId,
        buf: &mut [u8; 64],
    ) -> Option<&str> {
        if !(MULTIMODAL_PLANE_START..=U24_TOKEN_MAX).contains(&id) {
            return None;
        }
        let mut w = StackBufWriter::new(buf);
        match id {
            IMG_START => {
                let _ = w.write_str("<|img_start|>");
            }
            IMG_END => {
                let _ = w.write_str("<|img_end|>");
            }
            IMG_ROW => {
                let _ = w.write_str("<|img_row|>");
            }
            AUDIO_START => {
                let _ = w.write_str("<|audio_start|>");
            }
            AUDIO_END => {
                let _ = w.write_str("<|audio_end|>");
            }
            BBOX_ANCHOR => {
                let _ = w.write_str("<|bbox_anchor|>");
            }
            VOXEL_START => {
                let _ = w.write_str("<|voxel_start|>");
            }
            VOXEL_END => {
                let _ = w.write_str("<|voxel_end|>");
            }
            SERIES_START => {
                let _ = w.write_str("<|series_start|>");
            }
            SERIES_END => {
                let _ = w.write_str("<|series_end|>");
            }
            EXT_VQ_START => {
                let _ = w.write_str("<|vq_start|>");
            }
            EXT_VQ_END => {
                let _ = w.write_str("<|vq_end|>");
            }
            BSRC_MEDIA_REF => {
                let _ = w.write_str("<|bsrc_media_ref|>");
            }
            MODALITY_SENTINEL => {
                let _ = w.write_str("<|u24_sentinel|>");
            }
            VISUAL_PATCH_BASE..=VISUAL_PATCH_END => {
                if let Some(p) = decode_visual_patch(id) {
                    let _ = write!(
                        w,
                        "<|vis:L{},a{},b{},h{},v{},d{}|>",
                        p.l_q, p.a_q, p.b_q, p.ac_h_q, p.ac_v_q, p.ac_d_q
                    );
                }
            }
            BBOX_MORTON_BASE..=BBOX_MORTON_END => {
                if let Some(b) = decode_bbox_grid5(id) {
                    let _ = write!(w, "<|bbox:{},{},{},{}|>", b.x, b.y, b.w, b.h);
                }
            }
            POINT2D_MORTON_BASE..=POINT2D_MORTON_END => {
                if let Some((x, y)) = decode_point2d_morton10(id) {
                    let _ = write!(w, "<|pt2d:{},{}|>", x, y);
                }
            }
            AUDIO_FINGERPRINT_BASE..=AUDIO_FINGERPRINT_END => {
                if let Some(fp) = decode_acoustic_fingerprint(id) {
                    let _ = write!(
                        w,
                        "<|aud:e{},z{},t{},o{}|>",
                        fp.log_energy_q, fp.zcr_q, fp.band_tilt_q, fp.onset_q
                    );
                }
            }
            AUDIO_RVQ_BASE..=AUDIO_RVQ_END => {
                if let Some((cb, code)) = unpack_rvq_default(id) {
                    let _ = write!(w, "<|rvq:{}:{}|>", cb, code);
                }
            }
            VOXEL3D_MORTON_BASE..=VOXEL3D_MORTON_END => {
                if let Some(v) = decode_voxel3d(id) {
                    let _ = write!(w, "<|vox:{},{},{}|>", v.x, v.y, v.z);
                }
            }
            TIMESERIES_SHAPELET_BASE..=TIMESERIES_SHAPELET_END => {
                if let Some(s) = decode_timeseries_shapelet(id) {
                    let _ = write!(w, "<|ts:{},{},{},{},{}|>", s[0], s[1], s[2], s[3], s[4]);
                }
            }
            EXTERNAL_VQ_BASE..=EXTERNAL_VQ_END => {
                if let Some((slot, code)) = unpack_external_vq(id) {
                    let _ = write!(w, "<|vq:{}:{}|>", slot, code);
                }
            }
            BSRC_MEDIA_ANCHOR_BASE..=BSRC_MEDIA_ANCHOR_END => {
                if let Some(idx) = decode_bsrc_media_anchor(id) {
                    let _ = write!(w, "<|bsrc_media:{}|>", idx);
                }
            }
            _ => {
                let _ = write!(w, "<|frame:0x{:06X}|>", id);
            }
        }
        let len = w.len;
        core::str::from_utf8(&buf[..len]).ok()
    }

    /// Append the structured inspection tag bytes for an upper `u24` token directly into `out`.
    /// Returns `true` if `id` was handled as a multimodal/framing token (`0x10_0000..=0xFF_FFFF`).
    #[inline]
    pub fn write_inspection_tag(id: TokenId, out: &mut Vec<u8>) -> bool {
        let mut stack_buf = [0u8; 64];
        if let Some(tag) = Self::format_inspection_tag_stack(id, &mut stack_buf) {
            out.extend_from_slice(tag.as_bytes());
            true
        } else {
            false
        }
    }

    /// Decode an upper `u24` token into an owned inspection `String` (`None` for text BPE or `> 0xFF_FFFF`).
    pub fn decode_inspection_tag(id: TokenId) -> Option<String> {
        let mut stack_buf = [0u8; 64];
        Self::format_inspection_tag_stack(id, &mut stack_buf).map(String::from)
    }
}
