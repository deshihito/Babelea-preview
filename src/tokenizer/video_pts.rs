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
//! - `0xF0_1000..=0xF0_EFFF` (57,344 IDs): Quantized PTS (Presentation Timestamp) bucket tokens
//!   (strictly disjoint from `.bsrc` media anchors `0xF1_0000..=0xFF_FFFE` and video motion
//!   tokens `0xF0_F000..=0xF0_FFFF`)
//!   - `0xF0_1000..=0xF0_AFFF` (40,960 IDs): Fine 100 ms buckets (`0..4,096.0 s`, ~68.26 min)
//!   - `0xF0_B000..=0xF0_CFFF` (8,192 IDs): Coarse 1-second buckets (`0..8,192 s`, ~2.27 hours)
//!   - `0xF0_D000..=0xF0_EFFF` (8,192 IDs): Super-coarse 10-second buckets (`0..81,920 s`, ~22.75 hours)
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
// Quantized PTS Bucket Subrange (`0xF0_1000..=0xF0_EFFF`, 57,344 IDs)
// ============================================================================

/// Base `TokenId` of the dedicated quantized PTS subrange (`0xF0_1000..=0xF0_EFFF`).
pub const PTS_SUBRANGE_BASE: TokenId = 0x00F0_1000;
/// Inclusive upper bound of the dedicated quantized PTS subrange (`0xF0_1000..=0xF0_EFFF`).
pub const PTS_SUBRANGE_END: TokenId = 0x00F0_EFFF;
/// Total capacity of the quantized PTS subrange (`57,344` IDs).
pub const PTS_SUBRANGE_CAPACITY: u32 = PTS_SUBRANGE_END - PTS_SUBRANGE_BASE + 1;

/// Milliseconds per fine PTS bucket (`100` ms).
pub const PTS_FINE_STEP_MS: u64 = 100;
/// Milliseconds per coarse 1-second PTS bucket (`1,000` ms).
pub const PTS_COARSE_1S_STEP_MS: u64 = 1_000;
/// Milliseconds per coarse 10-second PTS bucket (`10,000` ms).
pub const PTS_COARSE_10S_STEP_MS: u64 = 10_000;

/// Number of fine 100 ms buckets (`40,960` buckets = `4,096.0` seconds = 68.26 min).
pub const PTS_FINE_100MS_COUNT: u32 = 40_960;
/// Base `TokenId` for fine 100 ms PTS buckets (`0xF0_1000..=0xF0_AFFF`).
pub const PTS_FINE_100MS_BASE: TokenId = 0x00F0_1000;
/// Inclusive upper bound for fine 100 ms PTS buckets (`0xF0_AFFF`).
pub const PTS_FINE_100MS_END: TokenId = PTS_FINE_100MS_BASE + PTS_FINE_100MS_COUNT - 1;

/// Number of coarse 1-second buckets (`8,192` buckets = `8,192` seconds = 2.27 hours).
pub const PTS_COARSE_1S_COUNT: u32 = 8_192;
/// Base `TokenId` for coarse 1-second PTS buckets (`0xF0_B000..=0xF0_CFFF`).
pub const PTS_COARSE_1S_BASE: TokenId = 0x00F0_B000;
/// Inclusive upper bound for coarse 1-second PTS buckets (`0xF0_CFFF`).
pub const PTS_COARSE_1S_END: TokenId = PTS_COARSE_1S_BASE + PTS_COARSE_1S_COUNT - 1;

/// Number of super-coarse 10-second buckets (`8,192` buckets = `81,920` seconds = 22.75 hours).
pub const PTS_COARSE_10S_COUNT: u32 = 8_192;
/// Base `TokenId` for super-coarse 10-second PTS buckets (`0xF0_D000..=0xF0_EFFF`).
pub const PTS_COARSE_10S_BASE: TokenId = 0x00F0_D000;
/// Inclusive upper bound for super-coarse 10-second PTS buckets (`0xF0_EFFF`).
pub const PTS_COARSE_10S_END: TokenId = PTS_COARSE_10S_BASE + PTS_COARSE_10S_COUNT - 1;

/// Maximum representable fine 100 ms PTS in milliseconds before clamping (`4,095,999` ms).
pub const PTS_MAX_MS: u64 = (PTS_FINE_100MS_COUNT as u64) * PTS_FINE_STEP_MS - 1;

// Compile-time invariants guaranteeing non-overlapping subranges within `0xF0_1000..=0xF0_EFFF`
// and strict disjointness from video framing (`0xF0_0100..=0xF0_01FF`), video motion
// (`0xF0_F000..=0xF0_FFFF`), and `.bsrc` media anchors (`0xF1_0000..=0xFF_FFFE`).
const _: () = {
    assert!(PTS_SUBRANGE_BASE > VIDEO_FRAMING_END);
    assert!(PTS_FINE_100MS_BASE == PTS_SUBRANGE_BASE);
    assert!(PTS_FINE_100MS_END == 0x00F0_AFFF);
    assert!(PTS_COARSE_1S_BASE == 0x00F0_B000);
    assert!(PTS_COARSE_1S_END == 0x00F0_CFFF);
    assert!(PTS_COARSE_10S_BASE == 0x00F0_D000);
    assert!(PTS_COARSE_10S_END == PTS_SUBRANGE_END);
    assert!(PTS_SUBRANGE_END < 0x00F0_F000);
    assert!(PTS_SUBRANGE_END < crate::tokenizer::multimodal::BSRC_MEDIA_ANCHOR_BASE);
    assert!(PTS_COARSE_1S_COUNT * 10 >= PTS_FINE_100MS_COUNT);
    assert!(PTS_COARSE_10S_COUNT * 10 >= PTS_COARSE_1S_COUNT);
};

/// Granularity tier of a quantized PTS bucket token.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PtsGranularity {
    /// Fine 100 ms bucket (`0xF0_1000..=0xF0_AFFF`).
    Fine100ms = 0,
    /// Coarse 1-second bucket (`0xF0_B000..=0xF0_CFFF`).
    Coarse1s = 1,
    /// Super-coarse 10-second bucket (`0xF0_D000..=0xF0_EFFF`).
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

    /// Returns `true` iff this token is at the maximum (saturated) bucket index of its tier.
    #[inline]
    pub const fn is_saturated(self) -> bool {
        match self.granularity {
            PtsGranularity::Fine100ms => self.bucket_index == PTS_FINE_100MS_COUNT - 1,
            PtsGranularity::Coarse1s => self.bucket_index == PTS_COARSE_1S_COUNT - 1,
            PtsGranularity::Coarse10s => self.bucket_index == PTS_COARSE_10S_COUNT - 1,
        }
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

/// Encode `pts_ms` into a fine 100 ms bucket token (`0xF0_1000..=0xF0_AFFF`).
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

/// Encode `pts_ms` into a coarse 1-second bucket token (`0xF0_B000..=0xF0_CFFF`).
///
/// Timestamps above `8,191,999` ms saturate deterministically to the final bucket.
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

/// Encode `pts_ms` into a super-coarse 10-second bucket token (`0xF0_D000..=0xF0_EFFF`).
///
/// Timestamps above `81,919,999` ms saturate deterministically to the final bucket.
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
    let clamped = if pts_ms > u64::MAX as u128 {
        u64::MAX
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

/// Resolve a grouped set of PTS tier tokens into a single timestamp in milliseconds.
///
/// Prefers the finest non-saturated tier. When `fine` is at its saturated maximum bucket
/// and a coarser tier (`c1s` or `c10s`) decodes to a strictly larger timestamp, falls back
/// to the higher-range coarse tier (and similarly falls back from a saturated `c1s` to a
/// strictly larger `c10s`).
#[inline]
const fn resolve_pts_group(
    c10s: Option<DecodedPtsToken>,
    c1s: Option<DecodedPtsToken>,
    fine: Option<DecodedPtsToken>,
) -> Option<u64> {
    if let Some(f) = fine {
        if !f.is_saturated() {
            return Some(f.start_ms);
        }
        if let Some(s) = c1s {
            if s.start_ms > f.start_ms {
                if s.is_saturated() {
                    if let Some(t) = c10s {
                        if t.start_ms > s.start_ms {
                            return Some(t.start_ms);
                        }
                    }
                }
                return Some(s.start_ms);
            }
        }
        if let Some(t) = c10s {
            if t.start_ms > f.start_ms {
                return Some(t.start_ms);
            }
        }
        return Some(f.start_ms);
    }

    if let Some(s) = c1s {
        if s.is_saturated() {
            if let Some(t) = c10s {
                if t.start_ms > s.start_ms {
                    return Some(t.start_ms);
                }
            }
        }
        return Some(s.start_ms);
    }

    if let Some(t) = c10s {
        return Some(t.start_ms);
    }

    None
}

/// Extract PTS start timestamps embedded in a token sequence.
///
/// Adjacent PTS tier tokens (such as `[coarse_10s, coarse_1s, fine_100ms]` from
/// [`encode_pts_hierarchy_ms`] or `[coarse_1s, fine_100ms]` from [`encode_pts_ms`]) are
/// resolved together as a single timestamp. When a finer tier is at its saturated maximum
/// bucket and a coarser tier decodes to a strictly larger timestamp, the higher-range
/// coarse timestamp is returned instead of saturating at ~68.26 minutes (100 ms tier) or
/// ~2.27 hours (1-second tier).
pub fn extract_segment_pts_ms(tokens: &[TokenId]) -> Vec<u64> {
    let mut out = Vec::new();
    let mut c10s: Option<DecodedPtsToken> = None;
    let mut c1s: Option<DecodedPtsToken> = None;
    let mut fine: Option<DecodedPtsToken> = None;

    let flush = |out: &mut Vec<u64>,
                 c10s: &mut Option<DecodedPtsToken>,
                 c1s: &mut Option<DecodedPtsToken>,
                 fine: &mut Option<DecodedPtsToken>| {
        if let Some(ts) = resolve_pts_group(*c10s, *c1s, *fine) {
            out.push(ts);
        }
        *c10s = None;
        *c1s = None;
        *fine = None;
    };

    for &t in tokens {
        if let Some(decoded) = decode_pts_token(t) {
            let starts_new_group = match decoded.granularity {
                PtsGranularity::Coarse10s => c10s.is_some() || c1s.is_some() || fine.is_some(),
                PtsGranularity::Coarse1s => c1s.is_some() || fine.is_some(),
                PtsGranularity::Fine100ms => fine.is_some(),
            };
            if starts_new_group {
                flush(&mut out, &mut c10s, &mut c1s, &mut fine);
            }
            match decoded.granularity {
                PtsGranularity::Coarse10s => c10s = Some(decoded),
                PtsGranularity::Coarse1s => c1s = Some(decoded),
                PtsGranularity::Fine100ms => fine = Some(decoded),
            }
        } else {
            flush(&mut out, &mut c10s, &mut c1s, &mut fine);
        }
    }
    flush(&mut out, &mut c10s, &mut c1s, &mut fine);
    out
}
