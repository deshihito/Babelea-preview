//! Phase 17 (v0.5.0): Video Framing Control Tokens, Quantized PTS Reversible Token Codec,
//! and Hierarchical Time-Range Query Helpers.
//!
//! Strictly `no_std + alloc`-compatible and pure integer arithmetic only, guaranteeing
//! bit-exact determinism across `x86_64`, `aarch64`, and `wasm32-unknown-unknown`.
//!
//! ## Token Plane Allocation (within `ModalityPlane::FramingMediaAnchor`, `0xF0_0000..=0xFF_FFFE`)
//! - `0xF0_0100..=0xF0_01FF` (256 IDs): Video framing & track control tokens
//!   - [`VIDEO_START`] (`0xF0_0100`)
//!   - [`VIDEO_END`] (`0xF0_0101`)
//!   - [`VIDEO_FRAME_TS`] (`0xF0_0102`)
//!   - [`VIDEO_SCENE_CUT`] (`0xF0_0103`)
//!   - [`VIDEO_TRACK_AUDIO`] (`0xF0_0104`)
//!   - [`VIDEO_KEYFRAME`] (`0xF0_0105`)
//! - `0xF2_0000..=0xF3_FFFF` (131,072 IDs): Quantized PTS (Presentation Timestamp) bucket tokens
//!   - `0xF2_0000..=0xF3_CCEF` (118,000 IDs): Fine 100 ms buckets (`0..11,800 s`, ~3.28 hours)
//!   - `0xF3_CD00..=0xF3_FB17` (11,800 IDs): Coarse 1-second buckets (`0..11,800 s`)
//!   - `0xF3_FB20..=0xF3_FFBB` (1,180 IDs): Coarse 10-second buckets (`0..11,800 s`)
//!
//! All tokens reside in `u24` (`<= 0xFF_FFFE`) and store natively in 3B/token `.bpack` v2 arenas
//! and `.bfmi` BWT indices without touching any existing `multimodal.rs` framing constants.

extern crate alloc;

use alloc::vec::Vec;

use crate::fact::TokenId;

// ============================================================================
// Video Framing Control Tokens (`0xF0_0100..=0xF0_01FF`)
// ============================================================================

/// Base `TokenId` for video framing control tokens (`0xF0_0100..=0xF0_01FF`).
pub const VIDEO_FRAMING_BASE: TokenId = 0x00F0_0100;
/// Inclusive upper bound for video framing control tokens (`0xF0_0100..=0xF0_01FF`).
pub const VIDEO_FRAMING_END: TokenId = 0x00F0_01FF;

/// Start of a video segment token block (`<|video_start|>`).
pub const VIDEO_START: TokenId = 0x00F0_0100;
/// End of a video segment token block (`<|video_end|>`).
pub const VIDEO_END: TokenId = 0x00F0_0101;
/// Marker introducing quantized PTS timestamp bucket tokens (`<|video_frame_ts|>`).
pub const VIDEO_FRAME_TS: TokenId = 0x00F0_0102;
/// Scene-cut boundary marker within a video timeline (`<|video_scene_cut|>`).
pub const VIDEO_SCENE_CUT: TokenId = 0x00F0_0103;
/// Marker introducing synchronized audio track tokens (`<|video_track_audio|>`).
pub const VIDEO_TRACK_AUDIO: TokenId = 0x00F0_0104;
/// Marker introducing keyframe visual patch tokens (`<|video_keyframe|>`).
pub const VIDEO_KEYFRAME: TokenId = 0x00F0_0105;

// ============================================================================
// Quantized PTS Bucket Subrange (`0xF2_0000..=0xF3_FFFF`, 131,072 IDs)
// ============================================================================

/// Base `TokenId` of the dedicated quantized PTS subrange (`0xF2_0000..=0xF3_FFFF`).
pub const PTS_SUBRANGE_BASE: TokenId = 0x00F2_0000;
/// Inclusive upper bound of the dedicated quantized PTS subrange (`0xF2_0000..=0xF3_FFFF`).
pub const PTS_SUBRANGE_END: TokenId = 0x00F3_FFFF;
/// Total capacity of the quantized PTS subrange (`131,072` IDs).
pub const PTS_SUBRANGE_CAPACITY: u32 = PTS_SUBRANGE_END - PTS_SUBRANGE_BASE + 1;

/// Milliseconds per fine PTS bucket (`100` ms).
pub const PTS_FINE_STEP_MS: u64 = 100;
/// Milliseconds per coarse 1-second PTS bucket (`1,000` ms).
pub const PTS_COARSE_1S_STEP_MS: u64 = 1_000;
/// Milliseconds per coarse 10-second PTS bucket (`10,000` ms).
pub const PTS_COARSE_10S_STEP_MS: u64 = 10_000;

/// Number of fine 100 ms buckets (`118,000` buckets = `11,800` seconds = 3h 16m 40s).
pub const PTS_FINE_100MS_COUNT: u32 = 118_000;
/// Base `TokenId` for fine 100 ms PTS buckets (`0xF2_0000..=0xF3_CCEF`).
pub const PTS_FINE_100MS_BASE: TokenId = 0x00F2_0000;
/// Inclusive upper bound for fine 100 ms PTS buckets (`0xF3_CCEF`).
pub const PTS_FINE_100MS_END: TokenId = PTS_FINE_100MS_BASE + PTS_FINE_100MS_COUNT - 1;

/// Number of coarse 1-second buckets (`11,800` buckets = `11,800` seconds).
pub const PTS_COARSE_1S_COUNT: u32 = 11_800;
/// Base `TokenId` for coarse 1-second PTS buckets (`0xF3_CD00..=0xF3_FB17`).
pub const PTS_COARSE_1S_BASE: TokenId = 0x00F3_CD00;
/// Inclusive upper bound for coarse 1-second PTS buckets (`0xF3_FB17`).
pub const PTS_COARSE_1S_END: TokenId = PTS_COARSE_1S_BASE + PTS_COARSE_1S_COUNT - 1;

/// Number of coarse 10-second buckets (`1,180` buckets = `11,800` seconds).
pub const PTS_COARSE_10S_COUNT: u32 = 1_180;
/// Base `TokenId` for coarse 10-second PTS buckets (`0xF3_FB20..=0xF3_FFBB`).
pub const PTS_COARSE_10S_BASE: TokenId = 0x00F3_FB20;
/// Inclusive upper bound for coarse 10-second PTS buckets (`0xF3_FFBB`).
pub const PTS_COARSE_10S_END: TokenId = PTS_COARSE_10S_BASE + PTS_COARSE_10S_COUNT - 1;

/// Maximum representable PTS in milliseconds before clamping (`11,799,999` ms).
pub const PTS_MAX_MS: u64 = (PTS_FINE_100MS_COUNT as u64) * PTS_FINE_STEP_MS - 1;

// Compile-time invariants guaranteeing non-overlapping subranges within `0xF2_0000..=0xF3_FFFF`.
const _: () = {
    assert!(PTS_FINE_100MS_BASE >= PTS_SUBRANGE_BASE);
    assert!(PTS_FINE_100MS_END < PTS_COARSE_1S_BASE);
    assert!(PTS_COARSE_1S_END < PTS_COARSE_10S_BASE);
    assert!(PTS_COARSE_10S_END <= PTS_SUBRANGE_END);
    assert!(PTS_FINE_100MS_COUNT == PTS_COARSE_1S_COUNT * 10);
    assert!(PTS_COARSE_1S_COUNT == PTS_COARSE_10S_COUNT * 10);
};

/// Granularity tier of a quantized PTS bucket token.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PtsGranularity {
    /// Fine 100 ms bucket (`0xF2_0000..=0xF3_CCEF`).
    Fine100ms = 0,
    /// Coarse 1-second bucket (`0xF3_CD00..=0xF3_FB17`).
    Coarse1s = 1,
    /// Coarse 10-second bucket (`0xF3_FB20..=0xF3_FFBB`).
    Coarse10s = 2,
}

impl PtsGranularity {
    /// Duration of one bucket at this granularity tier in milliseconds.
    #[inline]
    pub const fn step_ms(self) -> u64 {
        match self {
            Self::Fine100ms => PTS_FINE_STEP_MS,
            Self::Coarse1s => PTS_COARSE_1S_STEP_MS,
            Self::Coarse10s => PTS_COARSE_10S_STEP_MS,
        }
    }
}

/// Decoded quantized PTS bucket token returned by [`decode_pts_token`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DecodedPtsToken {
    /// Quantization granularity tier of the token.
    pub granularity: PtsGranularity,
    /// Zero-based bucket index within `granularity`.
    pub bucket_index: u32,
    /// Inclusive start timestamp of this bucket in milliseconds.
    pub start_ms: u64,
    /// Exclusive end timestamp of this bucket in milliseconds (`start_ms + granularity.step_ms()`).
    pub end_ms_exclusive: u64,
}

impl DecodedPtsToken {
    /// Duration covered by this bucket in milliseconds.
    #[inline]
    pub const fn duration_ms(self) -> u64 {
        self.end_ms_exclusive - self.start_ms
    }

    /// Returns `true` iff `pts_ms` falls within `[self.start_ms, self.end_ms_exclusive)`.
    #[inline]
    pub const fn contains_ms(self, pts_ms: u64) -> bool {
        pts_ms >= self.start_ms && pts_ms < self.end_ms_exclusive
    }
}

/// Returns `true` iff `tok` falls in the allocated video framing control range (`0xF0_0100..=0xF0_01FF`).
#[inline]
pub const fn is_video_framing_token(tok: TokenId) -> bool {
    tok >= VIDEO_FRAMING_BASE && tok <= VIDEO_FRAMING_END
}

/// Returns the human-readable inspection tag for a defined video framing control token.
#[inline]
pub const fn video_framing_tag(tok: TokenId) -> Option<&'static str> {
    match tok {
        VIDEO_START => Some("<|video_start|>"),
        VIDEO_END => Some("<|video_end|>"),
        VIDEO_FRAME_TS => Some("<|video_frame_ts|>"),
        VIDEO_SCENE_CUT => Some("<|video_scene_cut|>"),
        VIDEO_TRACK_AUDIO => Some("<|video_track_audio|>"),
        VIDEO_KEYFRAME => Some("<|video_keyframe|>"),
        _ => None,
    }
}

/// Returns `true` iff `tok` is a valid quantized PTS bucket token in any tier.
#[inline]
pub const fn is_pts_token(tok: TokenId) -> bool {
    decode_pts_token(tok).is_some()
}

/// Encode `pts_ms` into a fine 100 ms bucket token (`0xF2_0000..=0xF3_CCEF`).
///
/// Timestamps above [`PTS_MAX_MS`] saturate deterministically to the final bucket.
#[inline]
pub const fn encode_pts_fine_100ms(pts_ms: u64) -> TokenId {
    let bucket = pts_ms / PTS_FINE_STEP_MS;
    let max_bucket = (PTS_FINE_100MS_COUNT - 1) as u64;
    let clamped = if bucket > max_bucket {
        max_bucket
    } else {
        bucket
    };
    PTS_FINE_100MS_BASE + (clamped as TokenId)
}

/// Encode `pts_ms` into a coarse 1-second bucket token (`0xF3_CD00..=0xF3_FB17`).
///
/// Timestamps above [`PTS_MAX_MS`] saturate deterministically to the final bucket.
#[inline]
pub const fn encode_pts_coarse_1s(pts_ms: u64) -> TokenId {
    let bucket = pts_ms / PTS_COARSE_1S_STEP_MS;
    let max_bucket = (PTS_COARSE_1S_COUNT - 1) as u64;
    let clamped = if bucket > max_bucket {
        max_bucket
    } else {
        bucket
    };
    PTS_COARSE_1S_BASE + (clamped as TokenId)
}

/// Encode `pts_ms` into a coarse 10-second bucket token (`0xF3_FB20..=0xF3_FFBB`).
///
/// Timestamps above [`PTS_MAX_MS`] saturate deterministically to the final bucket.
#[inline]
pub const fn encode_pts_coarse_10s(pts_ms: u64) -> TokenId {
    let bucket = pts_ms / PTS_COARSE_10S_STEP_MS;
    let max_bucket = (PTS_COARSE_10S_COUNT - 1) as u64;
    let clamped = if bucket > max_bucket {
        max_bucket
    } else {
        bucket
    };
    PTS_COARSE_10S_BASE + (clamped as TokenId)
}

/// Encode `pts_ms` into a reversible `[coarse_1s, fine_100ms]` token pair.
///
/// Both tokens are strictly monotonic with `pts_ms` up to [`PTS_MAX_MS`] and can be
/// independently decoded via [`decode_pts_token`].
#[inline]
pub const fn encode_pts_ms(pts_ms: u64) -> [TokenId; 2] {
    [encode_pts_coarse_1s(pts_ms), encode_pts_fine_100ms(pts_ms)]
}

/// Encode `pts_ms` into the full 3-tier hierarchy `[coarse_10s, coarse_1s, fine_100ms]`.
///
/// Indexing all three tiers enables O(window / 10s) WAND range queries via
/// [`pts_range_query_tokens_tiered`] while preserving 100 ms boundary precision.
#[inline]
pub const fn encode_pts_hierarchy_ms(pts_ms: u64) -> [TokenId; 3] {
    [
        encode_pts_coarse_10s(pts_ms),
        encode_pts_coarse_1s(pts_ms),
        encode_pts_fine_100ms(pts_ms),
    ]
}

/// Convert a zero-based `frame_idx` at rational framerate `fps_num / fps_den` (e.g. `30000 / 1001`
/// for 29.97 fps or `30 / 1` for 30 fps) into `[coarse_1s, fine_100ms]` PTS tokens using pure
/// integer arithmetic.
///
/// Returns `encode_pts_ms(0)` if `fps_num == 0`.
#[inline]
pub const fn encode_frame_index(frame_idx: u64, fps_num: u32, fps_den: u32) -> [TokenId; 2] {
    if fps_num == 0 {
        return encode_pts_ms(0);
    }
    let num = (frame_idx as u128) * 1_000u128 * (fps_den as u128);
    let pts_ms = num / (fps_num as u128);
    let clamped = if pts_ms > PTS_MAX_MS as u128 {
        PTS_MAX_MS
    } else {
        pts_ms as u64
    };
    encode_pts_ms(clamped)
}

/// Decode a quantized PTS bucket token from any tier (`Fine100ms`, `Coarse1s`, or `Coarse10s`).
///
/// Returns `None` if `tok` is not a valid PTS bucket token.
#[inline]
pub const fn decode_pts_token(tok: TokenId) -> Option<DecodedPtsToken> {
    if tok >= PTS_FINE_100MS_BASE && tok <= PTS_FINE_100MS_END {
        let idx = tok - PTS_FINE_100MS_BASE;
        let start_ms = (idx as u64) * PTS_FINE_STEP_MS;
        Some(DecodedPtsToken {
            granularity: PtsGranularity::Fine100ms,
            bucket_index: idx,
            start_ms,
            end_ms_exclusive: start_ms + PTS_FINE_STEP_MS,
        })
    } else if tok >= PTS_COARSE_1S_BASE && tok <= PTS_COARSE_1S_END {
        let idx = tok - PTS_COARSE_1S_BASE;
        let start_ms = (idx as u64) * PTS_COARSE_1S_STEP_MS;
        Some(DecodedPtsToken {
            granularity: PtsGranularity::Coarse1s,
            bucket_index: idx,
            start_ms,
            end_ms_exclusive: start_ms + PTS_COARSE_1S_STEP_MS,
        })
    } else if tok >= PTS_COARSE_10S_BASE && tok <= PTS_COARSE_10S_END {
        let idx = tok - PTS_COARSE_10S_BASE;
        let start_ms = (idx as u64) * PTS_COARSE_10S_STEP_MS;
        Some(DecodedPtsToken {
            granularity: PtsGranularity::Coarse10s,
            bucket_index: idx,
            start_ms,
            end_ms_exclusive: start_ms + PTS_COARSE_10S_STEP_MS,
        })
    } else {
        None
    }
}

/// Build an interleaved `u24` video segment token sequence combining PTS anchors,
/// optional scene-cut flag, text caption tokens, keyframe visual patch tokens,
/// and synchronized audio track tokens.
///
/// Layout:
/// ```text
/// [VIDEO_START,
///  VIDEO_FRAME_TS, coarse_10s, coarse_1s, fine_100ms,
///  (VIDEO_SCENE_CUT)?,
///  caption_tokens...,
///  (VIDEO_KEYFRAME, visual_tokens...)?,
///  (VIDEO_TRACK_AUDIO, audio_tokens...)?,
///  VIDEO_END]
/// ```
pub fn build_video_segment_tokens(
    caption_tokens: &[TokenId],
    pts_ms: u64,
    is_scene_cut: bool,
    visual_tokens: &[TokenId],
    audio_tokens: &[TokenId],
) -> Vec<TokenId> {
    let extra_markers = 6
        + usize::from(is_scene_cut)
        + usize::from(!visual_tokens.is_empty())
        + usize::from(!audio_tokens.is_empty());
    let mut out = Vec::with_capacity(
        extra_markers + caption_tokens.len() + visual_tokens.len() + audio_tokens.len(),
    );

    out.push(VIDEO_START);
    out.push(VIDEO_FRAME_TS);
    out.extend_from_slice(&encode_pts_hierarchy_ms(pts_ms));
    if is_scene_cut {
        out.push(VIDEO_SCENE_CUT);
    }
    out.extend_from_slice(caption_tokens);
    if !visual_tokens.is_empty() {
        out.push(VIDEO_KEYFRAME);
        out.extend_from_slice(visual_tokens);
    }
    if !audio_tokens.is_empty() {
        out.push(VIDEO_TRACK_AUDIO);
        out.extend_from_slice(audio_tokens);
    }
    out.push(VIDEO_END);
    out
}

/// Generate the minimal exact-coverage PTS query token list for the inclusive time window
/// `[start_ms, end_ms]` using coarse 1-second buckets for aligned full seconds and fine 100 ms
/// buckets for partial sub-second boundaries.
///
/// Compatible with segments indexed via either [`encode_pts_ms`] or [`build_video_segment_tokens`].
/// Returns an empty vector if `start_ms > end_ms` or `start_ms > PTS_MAX_MS`.
pub fn pts_range_query_tokens(start_ms: u64, end_ms: u64) -> Vec<TokenId> {
    if start_ms > end_ms || start_ms > PTS_MAX_MS {
        return Vec::new();
    }
    let clamped_end = if end_ms > PTS_MAX_MS {
        PTS_MAX_MS
    } else {
        end_ms
    };
    let mut lo = (start_ms / PTS_FINE_STEP_MS) as u32;
    let hi = (clamped_end / PTS_FINE_STEP_MS) as u32;

    let mut out = Vec::new();
    while lo <= hi {
        if lo % 10 == 0 && lo + 9 <= hi {
            out.push(PTS_COARSE_1S_BASE + (lo / 10));
            lo += 10;
        } else {
            out.push(PTS_FINE_100MS_BASE + lo);
            lo += 1;
        }
    }
    out
}

/// Generate the minimal 3-tier exact-coverage PTS query token list (`Coarse10s` + `Coarse1s` +
/// `Fine100ms`) for the inclusive time window `[start_ms, end_ms]`.
///
/// Intended for long time-window WAND queries over segments built with
/// [`build_video_segment_tokens`] or [`encode_pts_hierarchy_ms`].
/// Returns an empty vector if `start_ms > end_ms` or `start_ms > PTS_MAX_MS`.
pub fn pts_range_query_tokens_tiered(start_ms: u64, end_ms: u64) -> Vec<TokenId> {
    if start_ms > end_ms || start_ms > PTS_MAX_MS {
        return Vec::new();
    }
    let clamped_end = if end_ms > PTS_MAX_MS {
        PTS_MAX_MS
    } else {
        end_ms
    };
    let mut lo = (start_ms / PTS_FINE_STEP_MS) as u32;
    let hi = (clamped_end / PTS_FINE_STEP_MS) as u32;

    let mut out = Vec::new();
    while lo <= hi {
        if lo % 100 == 0 && lo + 99 <= hi {
            out.push(PTS_COARSE_10S_BASE + (lo / 100));
            lo += 100;
        } else if lo % 10 == 0 && lo + 9 <= hi {
            out.push(PTS_COARSE_1S_BASE + (lo / 10));
            lo += 10;
        } else {
            out.push(PTS_FINE_100MS_BASE + lo);
            lo += 1;
        }
    }
    out
}

/// Extract all fine 100 ms PTS start timestamps embedded in a token sequence.
///
/// If no `Fine100ms` tokens are present, falls back to any `Coarse1s` or `Coarse10s` PTS tokens.
pub fn extract_segment_pts_ms(tokens: &[TokenId]) -> Vec<u64> {
    let mut fine = Vec::new();
    let mut coarse = Vec::new();
    for &t in tokens {
        if let Some(decoded) = decode_pts_token(t) {
            match decoded.granularity {
                PtsGranularity::Fine100ms => fine.push(decoded.start_ms),
                PtsGranularity::Coarse1s | PtsGranularity::Coarse10s => {
                    coarse.push(decoded.start_ms);
                }
            }
        }
    }
    if !fine.is_empty() {
        fine
    } else {
        coarse
    }
}
