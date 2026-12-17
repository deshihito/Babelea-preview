//! Zero-dependency, `no_std + alloc`-compatible pure-Rust RIFF/WAVE PCM & IEEE-Float decoder
//! with deterministic integer multi-channel mono downmix, optional integer linear resampling,
//! and direct bridging to Phase 16 acoustic `u24` tokenization ([`encode_pcm_stream`]).
//!
//! All sample decoding, channel averaging, IEEE-754 float-to-`i16` conversion, and resampling
//! use pure integer arithmetic — bit-exact across `x86_64`, `aarch64`, and
//! `wasm32-unknown-unknown`.
//!
//! [`encode_pcm_stream`]: crate::tokenizer::acoustic_rvq::encode_pcm_stream

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::fact::TokenId;
use crate::tokenizer::acoustic_rvq::encode_pcm_stream;

/// Maximum number of mono audio frames accepted by default (`4,800,000` frames:
/// 5 minutes at 16 kHz or 100 seconds at 48 kHz). Payloads exceeding this bound
/// are rejected fail-closed with [`WavDecodeError::OversizedPayload`].
pub const MAX_WAV_SAMPLES: usize = 4_800_000;

/// Default target sample rate (16 kHz) commonly used for acoustic speech/audio framing.
pub const DEFAULT_TARGET_SAMPLE_RATE: u32 = 16_000;

/// Standard RIFF/WAVE format tag for uncompressed integer PCM (`WAVE_FORMAT_PCM`).
pub const WAV_FORMAT_PCM: u16 = 1;

/// Standard RIFF/WAVE format tag for 32-bit IEEE floating-point PCM (`WAVE_FORMAT_IEEE_FLOAT`).
pub const WAV_FORMAT_IEEE_FLOAT: u16 = 3;

/// Standard RIFF/WAVE format tag for extensible multi-channel / high-bit-depth streams (`WAVE_FORMAT_EXTENSIBLE`).
pub const WAV_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// `KSDATAFORMAT_SUBTYPE_PCM` GUID (`00000001-0000-0010-8000-00aa00389b71`).
pub const KSDATAFORMAT_SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT` GUID (`00000003-0000-0010-8000-00aa00389b71`).
pub const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Maximum channel count accepted in a WAV `fmt ` header to guard against malformed inputs.
pub const MAX_WAV_CHANNELS: u16 = 64;

/// Supported WAV sample encodings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WavFormat {
    /// Uncompressed 8-bit unsigned integer PCM (format tag `1`, `bits_per_sample == 8`).
    Pcm8,
    /// Uncompressed 16-bit signed little-endian PCM (format tag `1`, `bits_per_sample == 16`).
    Pcm16,
    /// Uncompressed 24-bit signed little-endian PCM (format tag `1`, `bits_per_sample == 24`).
    Pcm24,
    /// Uncompressed 32-bit signed little-endian integer PCM (format tag `1`, `bits_per_sample == 32`).
    Pcm32,
    /// Uncompressed 32-bit little-endian IEEE 754 float (format tag `3`, `bits_per_sample == 32`).
    IeeeFloat32,
}

impl WavFormat {
    /// Bytes per single channel sample.
    #[inline]
    pub const fn bytes_per_sample(self) -> u16 {
        match self {
            Self::Pcm8 => 1,
            Self::Pcm16 => 2,
            Self::Pcm24 => 3,
            Self::Pcm32 | Self::IeeeFloat32 => 4,
        }
    }

    /// Raw RIFF/WAVE format tag (`1` for PCM, `3` for IEEE Float).
    #[inline]
    pub const fn format_tag(self) -> u16 {
        match self {
            Self::Pcm8 | Self::Pcm16 | Self::Pcm24 | Self::Pcm32 => WAV_FORMAT_PCM,
            Self::IeeeFloat32 => WAV_FORMAT_IEEE_FLOAT,
        }
    }
}

/// Parsed and validated RIFF/WAVE stream metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WavHeader {
    /// Decoded sample format.
    pub format: WavFormat,
    /// Number of interleaved channels in the source WAV stream (`1..=MAX_WAV_CHANNELS`).
    pub channels: u16,
    /// Original sample rate in Hz (`> 0`).
    pub sample_rate: u32,
    /// Bits per sample (`8`, `16`, `24`, or `32`).
    pub bits_per_sample: u16,
    /// Bytes per interleaved multi-channel frame (`channels * bytes_per_sample`).
    pub block_align: u16,
    /// Number of audio frames in the `data` chunk before optional resampling.
    pub frame_count: usize,
}

/// Decoded mono 16-bit signed PCM audio along with its source WAV metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedWav {
    /// Original RIFF/WAVE header metadata.
    pub header: WavHeader,
    /// Output sample rate in Hz (equals `header.sample_rate` unless resampled).
    pub sample_rate: u32,
    /// Deterministic mono 16-bit signed PCM samples.
    pub samples: Vec<i16>,
}

/// Configuration options for [`decode_wav_with_options`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WavDecodeOptions {
    /// Optional target sample rate in Hz for deterministic integer linear resampling
    /// (for example, `Some(16_000)`). `None` preserves the source sample rate.
    pub target_sample_rate: Option<u32>,
    /// Upper bound on decoded and resampled mono frame counts (defaults to [`MAX_WAV_SAMPLES`]).
    pub max_samples: usize,
    /// When `true`, any `NaN` or `±Inf` 32-bit IEEE float sample fails closed with
    /// [`WavDecodeError::NonFiniteFloatSample`]. When `false` (default), `NaN` is clamped
    /// cleanly to `0` and `±Inf` is clamped to `[-1.0, 1.0]` (`i16::MIN` / `i16::MAX`).
    pub reject_non_finite_float: bool,
}

impl Default for WavDecodeOptions {
    #[inline]
    fn default() -> Self {
        Self {
            target_sample_rate: None,
            max_samples: MAX_WAV_SAMPLES,
            reject_non_finite_float: false,
        }
    }
}

impl WavDecodeOptions {
    /// Strict decoding options that reject `NaN` and `±Inf` float samples fail-closed.
    #[inline]
    pub const fn strict() -> Self {
        Self {
            target_sample_rate: None,
            max_samples: MAX_WAV_SAMPLES,
            reject_non_finite_float: true,
        }
    }
}

/// Fail-closed error type returned by WAV decoding and resampling routines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WavDecodeError {
    /// Input does not start with a valid `RIFF....WAVE` container header.
    InvalidRiffHeader,
    /// The `fmt ` chunk is malformed, duplicated, or has invalid channel/rate/alignment fields.
    InvalidFmtChunk,
    /// Unsupported RIFF/WAVE format tag (only `1` PCM and `3` IEEE Float are supported).
    UnsupportedFormat(u16),
    /// Unsupported bit depth for the given format tag.
    UnsupportedBitDepth(u16),
    /// Container ended without a `fmt ` chunk.
    MissingFmtChunk,
    /// Container ended without a `data` chunk.
    MissingDataChunk,
    /// Container contains more than one `data` chunk.
    DuplicateDataChunk,
    /// Container, chunk header, or sample payload is truncated or unaligned.
    Truncated,
    /// Checked integer arithmetic overflowed while parsing bounds or resampling.
    ArithmeticOverflow,
    /// Decoded or resampled frame count exceeds the configured sample limit.
    OversizedPayload {
        /// Frame count requested by the WAV payload or resampling target.
        requested: usize,
        /// Maximum allowed frame count.
        max: usize,
    },
    /// Encountered a `NaN` or `±Inf` IEEE float sample under strict validation.
    NonFiniteFloatSample {
        /// Zero-based audio frame index.
        frame_index: usize,
        /// Zero-based channel index within the frame.
        channel: u16,
    },
    /// Sample rate is zero or otherwise invalid.
    InvalidSampleRate(u32),
}

impl fmt::Display for WavDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidRiffHeader => write!(f, "invalid RIFF/WAVE header"),
            Self::InvalidFmtChunk => write!(f, "invalid or malformed WAV fmt chunk"),
            Self::UnsupportedFormat(tag) => write!(f, "unsupported WAV audio format tag: {tag}"),
            Self::UnsupportedBitDepth(bits) => write!(f, "unsupported WAV bit depth: {bits}"),
            Self::MissingFmtChunk => write!(f, "missing WAV fmt chunk"),
            Self::MissingDataChunk => write!(f, "missing WAV data chunk"),
            Self::DuplicateDataChunk => write!(f, "duplicate WAV data chunk"),
            Self::Truncated => write!(f, "truncated WAV container or sample payload"),
            Self::ArithmeticOverflow => write!(f, "arithmetic overflow while parsing WAV bounds"),
            Self::OversizedPayload { requested, max } => {
                write!(f, "WAV payload exceeds max samples: {requested} > {max}")
            }
            Self::NonFiniteFloatSample {
                frame_index,
                channel,
            } => write!(
                f,
                "non-finite IEEE float sample at frame {frame_index}, channel {channel}"
            ),
            Self::InvalidSampleRate(rate) => write!(f, "invalid sample rate: {rate}"),
        }
    }
}

impl core::error::Error for WavDecodeError {}

#[inline]
fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16, WavDecodeError> {
    let end = offset.checked_add(2).ok_or(WavDecodeError::ArithmeticOverflow)?;
    let slice = bytes.get(offset..end).ok_or(WavDecodeError::Truncated)?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, WavDecodeError> {
    let end = offset.checked_add(4).ok_or(WavDecodeError::ArithmeticOverflow)?;
    let slice = bytes.get(offset..end).ok_or(WavDecodeError::Truncated)?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Deterministic, pure-integer conversion of an IEEE 754 binary32 bit pattern into `i16`.
///
/// - `NaN` -> `Ok(0)` (or `Err(NonFiniteFloatSample)` when `reject_non_finite` is `true`).
/// - `+Inf` / values `>= 1.0` -> `i16::MAX` (`32767`).
/// - `-Inf` / values `<= -1.0` -> `i16::MIN` (`-32768`).
/// - Finite values in `(-1.0, 1.0)` are scaled and rounded to nearest using exact integer shifts,
///   avoiding any hardware floating-point rounding divergence.
#[inline]
fn ieee_f32_bits_to_i16(
    bits: u32,
    reject_non_finite: bool,
    frame_index: usize,
    channel: u16,
) -> Result<i16, WavDecodeError> {
    let sign = (bits >> 31) != 0;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if reject_non_finite {
            return Err(WavDecodeError::NonFiniteFloatSample {
                frame_index,
                channel,
            });
        }
        if frac != 0 {
            // NaN -> clamp cleanly to 0.
            return Ok(0);
        }
        // ±Inf -> clamp cleanly to [-1.0, 1.0].
        return Ok(if sign { i16::MIN } else { i16::MAX });
    }

    if exp == 0 {
        // Zero or subnormal (|f| < 2^-126): always rounds to 0 in i16.
        return Ok(0);
    }

    let unbiased_exp = exp - 127;
    if unbiased_exp >= 0 {
        // |f| >= 1.0: clamp to [-1.0, 1.0].
        return Ok(if sign { i16::MIN } else { i16::MAX });
    }
    if unbiased_exp < -16 {
        // |f| < 2^-16: |f| * 32768 < 0.5, rounds to 0.
        return Ok(0);
    }

    let mantissa: u64 = (1u64 << 23) | (frac as u64);
    let scale: u64 = if sign { 32_768 } else { 32_767 };
    let shift = (23 - unbiased_exp) as u32; // 24..=39
    let scaled_num = mantissa * scale;
    let half = 1u64 << (shift - 1);
    let mag = ((scaled_num + half) >> shift) as i32;

    if sign {
        Ok((-mag).max(i16::MIN as i32) as i16)
    } else {
        Ok(mag.min(i16::MAX as i32) as i16)
    }
}

/// Parse the `fmt ` chunk payload (at least 16 bytes).
fn parse_fmt_chunk(chunk: &[u8]) -> Result<WavHeader, WavDecodeError> {
    if chunk.len() < 16 {
        return Err(WavDecodeError::InvalidFmtChunk);
    }

    let audio_format = read_u16_le(chunk, 0)?;
    let channels = read_u16_le(chunk, 2)?;
    let sample_rate = read_u32_le(chunk, 4)?;
    let byte_rate = read_u32_le(chunk, 8)?;
    let block_align = read_u16_le(chunk, 12)?;
    let bits_per_sample = read_u16_le(chunk, 14)?;

    if channels == 0 || channels > MAX_WAV_CHANNELS {
        return Err(WavDecodeError::InvalidFmtChunk);
    }
    if sample_rate == 0 {
        return Err(WavDecodeError::InvalidSampleRate(sample_rate));
    }

    let effective_format = if audio_format == WAV_FORMAT_EXTENSIBLE {
        if chunk.len() < 40 {
            return Err(WavDecodeError::InvalidFmtChunk);
        }
        let cb_size = read_u16_le(chunk, 16)?;
        if cb_size < 22 {
            return Err(WavDecodeError::InvalidFmtChunk);
        }
        let valid_bits_per_sample = read_u16_le(chunk, 18)?;
        if valid_bits_per_sample == 0 || valid_bits_per_sample > bits_per_sample {
            return Err(WavDecodeError::InvalidFmtChunk);
        }
        let subformat = &chunk[24..40];
        if subformat == KSDATAFORMAT_SUBTYPE_PCM {
            WAV_FORMAT_PCM
        } else if subformat == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT {
            WAV_FORMAT_IEEE_FLOAT
        } else {
            return Err(WavDecodeError::UnsupportedFormat(audio_format));
        }
    } else {
        audio_format
    };

    let format = match effective_format {
        WAV_FORMAT_PCM => match bits_per_sample {
            8 => WavFormat::Pcm8,
            16 => WavFormat::Pcm16,
            24 => WavFormat::Pcm24,
            32 => WavFormat::Pcm32,
            other => return Err(WavDecodeError::UnsupportedBitDepth(other)),
        },
        WAV_FORMAT_IEEE_FLOAT => match bits_per_sample {
            32 => WavFormat::IeeeFloat32,
            other => return Err(WavDecodeError::UnsupportedBitDepth(other)),
        },
        other => return Err(WavDecodeError::UnsupportedFormat(other)),
    };

    let expected_block_align = channels
        .checked_mul(format.bytes_per_sample())
        .ok_or(WavDecodeError::ArithmeticOverflow)?;
    if block_align == 0 || block_align != expected_block_align {
        return Err(WavDecodeError::InvalidFmtChunk);
    }

    let expected_byte_rate = sample_rate
        .checked_mul(u32::from(block_align))
        .ok_or(WavDecodeError::ArithmeticOverflow)?;
    if byte_rate != expected_byte_rate {
        return Err(WavDecodeError::InvalidFmtChunk);
    }

    Ok(WavHeader {
        format,
        channels,
        sample_rate,
        bits_per_sample,
        block_align,
        frame_count: 0,
    })
}

/// Deterministically resample mono `i16` PCM from `src_rate` Hz to `dst_rate` Hz using
/// pure `u128`/`i128` linear interpolation (zero floating-point operations).
///
/// Rejects zero sample rates and resampled output lengths exceeding [`MAX_WAV_SAMPLES`].
pub fn resample_pcm_linear(
    samples: &[i16],
    src_rate: u32,
    dst_rate: u32,
) -> Result<Vec<i16>, WavDecodeError> {
    resample_pcm_linear_with_limit(samples, src_rate, dst_rate, MAX_WAV_SAMPLES)
}

fn resample_pcm_linear_with_limit(
    samples: &[i16],
    src_rate: u32,
    dst_rate: u32,
    max_samples: usize,
) -> Result<Vec<i16>, WavDecodeError> {
    if src_rate == 0 {
        return Err(WavDecodeError::InvalidSampleRate(src_rate));
    }
    if dst_rate == 0 {
        return Err(WavDecodeError::InvalidSampleRate(dst_rate));
    }
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    if src_rate == dst_rate {
        if samples.len() > max_samples {
            return Err(WavDecodeError::OversizedPayload {
                requested: samples.len(),
                max: max_samples,
            });
        }
        return Ok(samples.to_vec());
    }

    let scaled = (samples.len() as u128)
        .checked_mul(dst_rate as u128)
        .ok_or(WavDecodeError::ArithmeticOverflow)?;
    let out_len_u128 = (scaled / (src_rate as u128)).max(1);
    let out_len = usize::try_from(out_len_u128).map_err(|_| WavDecodeError::ArithmeticOverflow)?;
    if out_len > max_samples {
        return Err(WavDecodeError::OversizedPayload {
            requested: out_len,
            max: max_samples,
        });
    }

    if samples.len() == 1 {
        return Ok(vec![samples[0]; out_len]);
    }

    let mut out = Vec::with_capacity(out_len);
    let src_u128 = src_rate as u128;
    let dst_u128 = dst_rate as u128;
    let last_idx = samples.len() - 1;

    for i in 0..out_len {
        let num = (i as u128)
            .checked_mul(src_u128)
            .ok_or(WavDecodeError::ArithmeticOverflow)?;
        let idx = (num / dst_u128) as usize;
        let rem = (num % dst_u128) as i128;

        let s0 = samples[idx.min(last_idx)] as i128;
        let s1 = samples[idx.saturating_add(1).min(last_idx)] as i128;
        let delta = (s1 - s0)
            .checked_mul(rem)
            .ok_or(WavDecodeError::ArithmeticOverflow)?;
        let interp = s0 + (delta / (dst_u128 as i128));
        out.push(interp.clamp(i16::MIN as i128, i16::MAX as i128) as i16);
    }

    Ok(out)
}

/// Decode a RIFF/WAVE byte buffer into deterministic mono 16-bit signed PCM using default
/// [`WavDecodeOptions`].
///
/// - Supports PCM format tag `1` (8-bit unsigned, 16-bit signed LE, 24-bit signed LE)
///   and IEEE Float format tag `3` (32-bit LE float, clamping `NaN` to `0` and `±Inf`
///   to `[-1.0, 1.0]`).
/// - Unknown chunks (such as `LIST`, `JUNK`, `fact`, `bext`) are skipped cleanly.
/// - Multi-channel audio is downmixed to mono using pure integer averaging.
/// - Truncated, corrupted, or oversized (`> MAX_WAV_SAMPLES`) inputs are rejected fail-closed.
pub fn decode_wav(bytes: &[u8]) -> Result<DecodedWav, WavDecodeError> {
    decode_wav_with_options(bytes, WavDecodeOptions::default())
}

/// Decode a RIFF/WAVE byte buffer into deterministic mono 16-bit signed PCM with explicit
/// [`WavDecodeOptions`] (optional target sample rate resampling, custom sample limit, and
/// strict non-finite float rejection).
pub fn decode_wav_with_options(
    bytes: &[u8],
    options: WavDecodeOptions,
) -> Result<DecodedWav, WavDecodeError> {
    if bytes.len() < 12 {
        return Err(WavDecodeError::Truncated);
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(WavDecodeError::InvalidRiffHeader);
    }

    let riff_size = read_u32_le(bytes, 4)? as usize;
    if riff_size < 4 {
        return Err(WavDecodeError::InvalidRiffHeader);
    }
    let riff_end = riff_size
        .checked_add(8)
        .ok_or(WavDecodeError::ArithmeticOverflow)?;
    if riff_end > bytes.len() {
        return Err(WavDecodeError::Truncated);
    }

    let mut parsed_fmt: Option<WavHeader> = None;
    let mut data_slice: Option<&[u8]> = None;

    let mut offset = 12usize;
    while offset < riff_end {
        let header_end = offset
            .checked_add(8)
            .ok_or(WavDecodeError::ArithmeticOverflow)?;
        if header_end > riff_end {
            return Err(WavDecodeError::Truncated);
        }

        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = read_u32_le(bytes, offset + 4)? as usize;
        let payload_end = header_end
            .checked_add(chunk_size)
            .ok_or(WavDecodeError::ArithmeticOverflow)?;
        if payload_end > riff_end {
            return Err(WavDecodeError::Truncated);
        }

        let payload = &bytes[header_end..payload_end];
        match chunk_id {
            b"fmt " => {
                if parsed_fmt.is_some() {
                    return Err(WavDecodeError::InvalidFmtChunk);
                }
                parsed_fmt = Some(parse_fmt_chunk(payload)?);
            }
            b"data" => {
                if data_slice.is_some() {
                    return Err(WavDecodeError::DuplicateDataChunk);
                }
                data_slice = Some(payload);
            }
            _ => {
                // Skip unknown chunks (LIST, JUNK, fact, bext, INFO, etc.) cleanly.
            }
        }

        // RIFF chunks are word-aligned (2-byte aligned) with a 1-byte pad if chunk_size is odd.
        let pad = chunk_size & 1;
        let next_offset = payload_end
            .checked_add(pad)
            .ok_or(WavDecodeError::ArithmeticOverflow)?;
        offset = if next_offset <= riff_end {
            next_offset
        } else {
            payload_end
        };
    }

    let mut header = parsed_fmt.ok_or(WavDecodeError::MissingFmtChunk)?;
    let data = data_slice.ok_or(WavDecodeError::MissingDataChunk)?;

    let block_align = header.block_align as usize;
    if data.len() % block_align != 0 {
        return Err(WavDecodeError::Truncated);
    }

    let frame_count = data.len() / block_align;
    let effective_max = options.max_samples.min(MAX_WAV_SAMPLES);
    if frame_count > effective_max {
        return Err(WavDecodeError::OversizedPayload {
            requested: frame_count,
            max: effective_max,
        });
    }
    header.frame_count = frame_count;

    let channels = header.channels as usize;
    let bytes_per_sample = header.format.bytes_per_sample() as usize;
    let mut mono = Vec::with_capacity(frame_count);

    for frame_idx in 0..frame_count {
        let frame_base = frame_idx
            .checked_mul(block_align)
            .ok_or(WavDecodeError::ArithmeticOverflow)?;
        let mut sum: i64 = 0;

        for ch in 0..channels {
            let sample_off = frame_base
                .checked_add(
                    ch.checked_mul(bytes_per_sample)
                        .ok_or(WavDecodeError::ArithmeticOverflow)?,
                )
                .ok_or(WavDecodeError::ArithmeticOverflow)?;

            let sample_i16 = match header.format {
                WavFormat::Pcm8 => {
                    let u = data[sample_off] as i32;
                    ((u - 128) << 8) as i16
                }
                WavFormat::Pcm16 => i16::from_le_bytes([data[sample_off], data[sample_off + 1]]),
                WavFormat::Pcm24 => {
                    let b0 = data[sample_off] as i32;
                    let b1 = (data[sample_off + 1] as i32) << 8;
                    let b2 = (data[sample_off + 2] as i8 as i32) << 16;
                    let raw24 = b0 | b1 | b2;
                    (raw24 >> 8) as i16
                }
                WavFormat::Pcm32 => {
                    let s32 = i32::from_le_bytes([
                        data[sample_off],
                        data[sample_off + 1],
                        data[sample_off + 2],
                        data[sample_off + 3],
                    ]);
                    (s32 >> 16) as i16
                }
                WavFormat::IeeeFloat32 => {
                    let bits = u32::from_le_bytes([
                        data[sample_off],
                        data[sample_off + 1],
                        data[sample_off + 2],
                        data[sample_off + 3],
                    ]);
                    ieee_f32_bits_to_i16(
                        bits,
                        options.reject_non_finite_float,
                        frame_idx,
                        ch as u16,
                    )?
                }
            };

            sum += sample_i16 as i64;
        }

        let avg = (sum / (channels as i64)) as i16;
        mono.push(avg);
    }

    let (sample_rate, samples) = match options.target_sample_rate {
        Some(target_rate) => {
            let resampled =
                resample_pcm_linear_with_limit(&mono, header.sample_rate, target_rate, effective_max)?;
            (target_rate, resampled)
        }
        None => (header.sample_rate, mono),
    };

    Ok(DecodedWav {
        header,
        sample_rate,
        samples,
    })
}

/// Decode a RIFF/WAVE payload to deterministic mono `i16` PCM and tokenize it directly into
/// Phase 16 `u24` acoustic fingerprint tokens (`[AUDIO_START, fp_0, ..., AUDIO_END]`) via
/// [`encode_pcm_stream`].
pub fn wav_to_acoustic_tokens(
    bytes: &[u8],
    frame_samples: usize,
    hop_samples: usize,
) -> Result<Vec<TokenId>, WavDecodeError> {
    let decoded = decode_wav(bytes)?;
    Ok(encode_pcm_stream(
        &decoded.samples,
        frame_samples,
        hop_samples,
    ))
}

/// Decode a RIFF/WAVE payload using [`WavDecodeOptions`] (for example, resampling to 16 kHz
/// or enforcing strict non-finite float rejection) and tokenize it into Phase 16 `u24`
/// acoustic fingerprint tokens via [`encode_pcm_stream`].
pub fn wav_to_acoustic_tokens_with_options(
    bytes: &[u8],
    options: WavDecodeOptions,
    frame_samples: usize,
    hop_samples: usize,
) -> Result<Vec<TokenId>, WavDecodeError> {
    let decoded = decode_wav_with_options(bytes, options)?;
    Ok(encode_pcm_stream(
        &decoded.samples,
        frame_samples,
        hop_samples,
    ))
}
