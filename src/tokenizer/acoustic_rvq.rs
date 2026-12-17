//! Zero-dependency, `no_std + alloc`-compatible deterministic acoustic frame fingerprint
//! and reversible multi-stage RVQ (`(codebook_idx, code_id) <-> u24`) tokenizers.
//!
//! Pure integer / fixed-point arithmetic only — bit-exact across `x86_64`, `aarch64`,
//! and `wasm32-unknown-unknown`.
//!
//! Token plane allocations (within `0x40_0000..=0x6F_FFFF`):
//! - `0x40_0000..=0x4F_FFFF` (20-bit, 1,048,576 IDs): Short-time log-energy / zero-crossing /
//!   band spectral tilt / onset fingerprint token.
//! - `0x50_0000..=0x6F_FFFF` (21-bit, 2,097,152 IDs): Reversible multi-stage RVQ codebook
//!   token `(codebook_idx, code_id)` (EnCodec / DAC / Mimi compatible).

extern crate alloc;

use alloc::vec::Vec;

use crate::fact::TokenId;

/// Base `TokenId` for deterministic acoustic frame fingerprint tokens (`0x40_0000..=0x4F_FFFF`).
pub const AUDIO_FINGERPRINT_BASE: TokenId = 0x0040_0000;
/// Inclusive upper bound for acoustic frame fingerprint tokens.
pub const AUDIO_FINGERPRINT_END: TokenId = 0x004F_FFFF;

/// Base `TokenId` for reversible multi-stage RVQ codebook tokens (`0x50_0000..=0x6F_FFFF`).
pub const AUDIO_RVQ_BASE: TokenId = 0x0050_0000;
/// Inclusive upper bound for reversible multi-stage RVQ codebook tokens.
pub const AUDIO_RVQ_END: TokenId = 0x006F_FFFF;
/// Total capacity of the RVQ sub-plane (`2,097,152` IDs = 21 bits).
pub const AUDIO_RVQ_CAPACITY: u32 = AUDIO_RVQ_END - AUDIO_RVQ_BASE + 1;

/// Default RVQ codebook index bit-width (7 bits -> `0..=127`).
pub const DEFAULT_RVQ_CODEBOOK_MAX: u8 = 127;
/// Default RVQ code ID bit-width (14 bits -> `0..=16_383`).
pub const DEFAULT_RVQ_CODE_MAX: u16 = 16_383;

/// Quantized acoustic frame features packed into a 20-bit fingerprint token (`0x40_0000..=0x4F_FFFF`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AcousticFingerprint {
    /// Quantized short-time log2 energy (`0..=31`).
    pub log_energy_q: u8,
    /// Quantized zero-crossing rate (`0..=31`).
    pub zcr_q: u8,
    /// Quantized high-vs-low band spectral tilt (`0..=31`).
    pub band_tilt_q: u8,
    /// Quantized energy onset / flux delta (`0..=31`, `16` = steady).
    pub onset_q: u8,
}

/// Deterministic integer log2 approximation in Q1 (half-bit resolution, `0..=31`) for a `u64` energy value.
#[inline]
const fn ilog2_q5(val: u64) -> u8 {
    if val == 0 {
        return 0;
    }
    let leading = val.leading_zeros();
    let msb = 63 - leading; // 0..=63
    // Map msb in 0..=30 (mean squared i16 <= 32768^2 = 2^30) cleanly into 1..=31
    let q = msb + 1;
    if q > 31 {
        31
    } else {
        q as u8
    }
}

/// Pack an [`AcousticFingerprint`] into a `u24` token in `0x40_0000..=0x4F_FFFF`.
#[inline]
pub const fn pack_acoustic_fingerprint(fp: AcousticFingerprint) -> TokenId {
    let e = (fp.log_energy_q & 0x1F) as u32;
    let z = (fp.zcr_q & 0x1F) as u32;
    let t = (fp.band_tilt_q & 0x1F) as u32;
    let o = (fp.onset_q & 0x1F) as u32;
    AUDIO_FINGERPRINT_BASE | (e << 15) | (z << 10) | (t << 5) | o
}

/// Decode an acoustic fingerprint token (`0x40_0000..=0x4F_FFFF`) back into [`AcousticFingerprint`].
#[inline]
pub const fn decode_acoustic_fingerprint(token: TokenId) -> Option<AcousticFingerprint> {
    if token < AUDIO_FINGERPRINT_BASE || token > AUDIO_FINGERPRINT_END {
        return None;
    }
    let code = token - AUDIO_FINGERPRINT_BASE;
    Some(AcousticFingerprint {
        log_energy_q: ((code >> 15) & 0x1F) as u8,
        zcr_q: ((code >> 10) & 0x1F) as u8,
        band_tilt_q: ((code >> 5) & 0x1F) as u8,
        onset_q: (code & 0x1F) as u8,
    })
}

/// Compute a deterministic acoustic frame fingerprint token (`0x40_0000..=0x4F_FFFF`) from a
/// 16-bit signed PCM frame and optional previous frame quantized log-energy (`0..=31`).
///
/// Uses pure integer accumulation (`u64` / `i64`) with zero floating-point operations.
pub fn encode_pcm_frame(samples: &[i16], prev_log_energy_q: Option<u8>) -> (TokenId, u8) {
    if samples.is_empty() {
        let fp = AcousticFingerprint {
            log_energy_q: 0,
            zcr_q: 0,
            band_tilt_q: 0,
            onset_q: 16,
        };
        return (pack_acoustic_fingerprint(fp), 0);
    }

    let n = samples.len() as u64;
    let mut sum_sq: u64 = 0;
    let mut zc_count: u64 = 0;
    let mut hi_energy: u64 = 0;
    let mut lo_energy: u64 = 0;
    let mut first_half_sq: u64 = 0;
    let mut second_half_sq: u64 = 0;
    let half = samples.len() / 2;

    for (i, &s) in samples.iter().enumerate() {
        let si = s as i64;
        let sq = (si * si) as u64;
        sum_sq = sum_sq.saturating_add(sq);
        if i < half {
            first_half_sq = first_half_sq.saturating_add(sq);
        } else {
            second_half_sq = second_half_sq.saturating_add(sq);
        }
        if i > 0 {
            let prev = samples[i - 1] as i64;
            if (prev < 0 && si >= 0) || (prev >= 0 && si < 0) {
                zc_count += 1;
            }
            let diff = si - prev;
            let sum = si + prev;
            hi_energy = hi_energy.saturating_add((diff * diff) as u64);
            lo_energy = lo_energy.saturating_add((sum * sum) as u64);
        }
    }

    let mean_sq = sum_sq / n;
    let log_energy_q = ilog2_q5(mean_sq);

    // Zero-crossing rate scaled to 0..=31.
    let zcr_denom = n.saturating_sub(1).max(1);
    let zcr_q = ((zc_count.saturating_mul(31) + zcr_denom / 2) / zcr_denom).min(31) as u8;

    // Band spectral tilt: hi_energy / (hi_energy + lo_energy) scaled to 0..=31.
    let total_band = hi_energy.saturating_add(lo_energy);
    let band_tilt_q = hi_energy
        .saturating_mul(31)
        .saturating_add(total_band / 2)
        .checked_div(total_band)
        .map_or(0, |v| v.min(31) as u8);

    // Onset / flux delta relative to previous frame or intra-frame half-energy jump, biased by +16.
    let onset_delta: i32 = match prev_log_energy_q {
        Some(prev_e) => (log_energy_q as i32) - (prev_e as i32),
        None => {
            let e1 = ilog2_q5(first_half_sq / (half.max(1) as u64)) as i32;
            let e2 = ilog2_q5(second_half_sq / ((samples.len() - half).max(1) as u64)) as i32;
            e2 - e1
        }
    };
    let onset_q = (onset_delta + 16).clamp(0, 31) as u8;

    let fp = AcousticFingerprint {
        log_energy_q,
        zcr_q,
        band_tilt_q,
        onset_q,
    };
    (pack_acoustic_fingerprint(fp), log_energy_q)
}

/// Tokenize a 16-bit PCM audio stream into framed deterministic acoustic fingerprint tokens
/// (`[AUDIO_START, fp_0, fp_1, ..., AUDIO_END]`).
pub fn encode_pcm_stream(samples: &[i16], frame_len: usize, hop_len: usize) -> Vec<TokenId> {
    let flen = frame_len.max(1);
    let hop = hop_len.max(1);
    let mut out = Vec::new();
    out.push(crate::tokenizer::multimodal::AUDIO_START);

    let mut prev_e: Option<u8> = None;
    let mut offset = 0usize;
    while offset < samples.len() {
        let end = offset.saturating_add(flen).min(samples.len());
        let (tok, cur_e) = encode_pcm_frame(&samples[offset..end], prev_e);
        out.push(tok);
        prev_e = Some(cur_e);
        if end == samples.len() {
            break;
        }
        offset = offset.saturating_add(hop);
    }

    out.push(crate::tokenizer::multimodal::AUDIO_END);
    out
}

/// Pack `(codebook_idx, code_id)` into the default fixed-bit RVQ layout (`0x50_0000..=0x6F_FFFF`):
/// 7-bit `codebook_idx` (`0..=127`) and 14-bit `code_id` (`0..=16_383`).
#[inline]
pub const fn pack_rvq_default(codebook_idx: u8, code_id: u16) -> Option<TokenId> {
    if codebook_idx > DEFAULT_RVQ_CODEBOOK_MAX || code_id > DEFAULT_RVQ_CODE_MAX {
        return None;
    }
    Some(AUDIO_RVQ_BASE + (((codebook_idx as u32) << 14) | (code_id as u32)))
}

/// Unpack a default fixed-bit RVQ token (`0x50_0000..=0x6F_FFFF`) back into `(codebook_idx, code_id)`.
#[inline]
pub const fn unpack_rvq_default(token: TokenId) -> Option<(u8, u16)> {
    if token < AUDIO_RVQ_BASE || token > AUDIO_RVQ_END {
        return None;
    }
    let code = token - AUDIO_RVQ_BASE;
    let codebook_idx = ((code >> 14) & 0x7F) as u8;
    let code_id = (code & 0x3FFF) as u16;
    Some((codebook_idx, code_id))
}

/// Configurable reversible multi-stage RVQ packer (`codebook_idx * codebook_size + code_id`)
/// bounded strictly within `0x50_0000..=0x6F_FFFF` (2,097,152 IDs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RvqCodebookPacker {
    num_codebooks: u32,
    codebook_size: u32,
}

impl RvqCodebookPacker {
    /// Construct a validated RVQ packer for `num_codebooks` stages of `codebook_size` entries each.
    ///
    /// Returns `None` if `num_codebooks == 0`, `codebook_size == 0`, or their product exceeds
    /// [`AUDIO_RVQ_CAPACITY`] (`2,097,152`).
    #[inline]
    pub const fn new(num_codebooks: u32, codebook_size: u32) -> Option<Self> {
        if num_codebooks == 0 || codebook_size == 0 {
            return None;
        }
        let Some(total) = num_codebooks.checked_mul(codebook_size) else {
            return None;
        };
        if total > AUDIO_RVQ_CAPACITY {
            return None;
        }
        Some(Self {
            num_codebooks,
            codebook_size,
        })
    }

    /// Number of RVQ codebook stages.
    #[inline]
    pub const fn num_codebooks(&self) -> u32 {
        self.num_codebooks
    }

    /// Number of discrete codes per RVQ stage.
    #[inline]
    pub const fn codebook_size(&self) -> u32 {
        self.codebook_size
    }

    /// Pack `(codebook_idx, code_id)` into a `u24` token in `0x50_0000..=0x6F_FFFF`.
    #[inline]
    pub const fn pack(&self, codebook_idx: u32, code_id: u32) -> Option<TokenId> {
        if codebook_idx >= self.num_codebooks || code_id >= self.codebook_size {
            return None;
        }
        Some(AUDIO_RVQ_BASE + codebook_idx * self.codebook_size + code_id)
    }

    /// Unpack a `u24` RVQ token back into `(codebook_idx, code_id)`.
    #[inline]
    pub const fn unpack(&self, token: TokenId) -> Option<(u32, u32)> {
        if token < AUDIO_RVQ_BASE || token > AUDIO_RVQ_END {
            return None;
        }
        let offset = token - AUDIO_RVQ_BASE;
        let total = self.num_codebooks * self.codebook_size;
        if offset >= total {
            return None;
        }
        Some((offset / self.codebook_size, offset % self.codebook_size))
    }

    /// Pack a multi-stage RVQ frame (`codes[stage]` for each stage `0..codes.len()`) into tokens.
    pub fn pack_frame(&self, stage_codes: &[u32]) -> Option<Vec<TokenId>> {
        let mut out = Vec::with_capacity(stage_codes.len());
        for (stage, &code) in stage_codes.iter().enumerate() {
            out.push(self.pack(stage as u32, code)?);
        }
        Some(out)
    }
}
