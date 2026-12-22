//! Phase 17: Decoupled local process pipe bridge for `ffmpeg` and external media encoders
//! with Biba `L0` quarantine and fail-closed resource bounds.
//!
//! ## License & Security Isolation
//! Babelea never links, embeds, or bundles `ffmpeg` (`libav*`) or any external encoder
//! library. Media decoding runs strictly out-of-process via `std::process::Command`
//! stdout pipes (gated under `#[cfg(not(target_arch = "wasm32"))]`) or caller-provided
//! [`std::io::Read`] streams, keeping the core MIT-licensed, zero-dependency, and
//! `wasm32-unknown-unknown`-compatible.
//!
//! ## Security Controls (Fail-Closed)
//! - **Biba `L0` Quarantine**: Every emitted token batch is unconditionally tagged with
//!   [`TrustLevel::Quarantined`] (`L0`) and [`TrustTier::L0Staging`]; configurations
//!   attempting to bypass quarantine are rejected before reading any bytes.
//! - **Bounded Resource Caps**: Strict `max_bytes` and `max_frames` limits are enforced
//!   incrementally while reading, terminating before unbounded allocation.
//! - **Path Confinement**: Rejects `..` parent-directory traversal, NUL/control bytes,
//!   protocol-scheme injections (`http://`, `concat:`, `pipe:`, etc.), and (when
//!   `allowed_root` is configured on native targets) symlink escapes outside the canonical
//!   root directory.
//! - **Argument Injection Guard**: Rejects leading-dash filenames (`-foo.mp4`) and
//!   restricts `ffmpeg` to local files via `-protocol_whitelist file` and validated paths.
//! - **Container Allowlist**: `-format_whitelist` leaves out playlist and concatenation formats,
//!   whose files name other files to read.
//! - **Bounded Runtime**: A subprocess that runs longer than [`MAX_FFMPEG_RUNTIME`] is killed.

use crate::fact::TokenId;
use crate::ingest::biba_manifest::TrustTier;
use crate::tokenizer::acoustic_rvq::encode_pcm_frame;
use crate::tokenizer::multimodal::{encode_rgb_image_patches, AUDIO_END, AUDIO_START};
use std::fmt;
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
use std::process::{Child, Command, Stdio};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc::{self, RecvTimeoutError};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Mutex, MutexGuard};

const ALLOWED_DEMUXERS: &str = "mov,matroska,avi,mpegts,mpeg,mpegvideo,flv,ogg,wav,w64,mp3,flac,\
aac,aiff,au,caf,amr,ac3,eac3,asf,gif,apng,h264,hevc,av1,obu,m4v,mjpeg,ivf,rm,image2,png_pipe,\
jpeg_pipe,webp_pipe,bmp_pipe,tiff_pipe";

/// Longest time a spawned `ffmpeg` may run before it is killed.
pub const MAX_FFMPEG_RUNTIME: Duration = Duration::from_secs(600);

/// Maximum permitted video frame dimension (width or height) in pixels (`4096`).
pub const MAX_FRAME_DIMENSION: u32 = 4096;

/// Maximum permitted PCM audio sample rate in Hz (`384_000`).
pub const MAX_SAMPLE_RATE: u32 = 384_000;

/// Default maximum frames accepted per stream (`256`).
pub const DEFAULT_MAX_FRAMES: usize = 256;

/// Default maximum raw bytes accepted per stream (`64 MiB`).
pub const DEFAULT_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Default video frame width in pixels (`64`).
pub const DEFAULT_FRAME_WIDTH: u32 = 64;

/// Default video frame height in pixels (`64`).
pub const DEFAULT_FRAME_HEIGHT: u32 = 64;

/// Default PCM audio sample rate in Hz (`16_000`).
pub const DEFAULT_SAMPLE_RATE: u32 = 16_000;

/// Default number of signed 16-bit PCM samples per acoustic fingerprint frame (`320` = 20ms at 16kHz).
pub const DEFAULT_PCM_FRAME_SAMPLES: usize = 320;

/// Maximum stderr bytes retained from a failed child process (`4 KiB`).
#[cfg(not(target_arch = "wasm32"))]
const MAX_STDERR_BYTES: usize = 4096;

/// FNV-1a 64-bit offset basis for streaming content hashing.
const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime.
const FNV1A_PRIME: u64 = 0x0100_0000_01b3;

/// Biba integrity trust classification for media ingested through the external pipe bridge.
///
/// External decoders and encoders are untrusted by default and MUST enter the knowledge
/// store at [`TrustLevel::Quarantined`] (`L0`, corresponding to [`TrustTier::L0Staging`]).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TrustLevel {
    /// Biba `L0` quarantine for uncorroborated external media streams (default & required).
    #[default]
    Quarantined = 0,
    /// Biba `L1` corroborated trust level (not permitted for raw external pipes).
    Corroborated = 1,
    /// Biba `L2` verified trust level (not permitted for raw external pipes).
    Verified = 2,
    /// Biba `L3` axiomatic trust level (not permitted for raw external pipes).
    Axiom = 3,
}

impl TrustLevel {
    /// Numeric Biba level (`0` for [`TrustLevel::Quarantined`]).
    #[inline]
    pub const fn biba_level(self) -> u8 {
        self as u8
    }

    /// True iff this trust level represents Biba `L0` quarantine.
    #[inline]
    pub const fn is_quarantined(self) -> bool {
        matches!(self, Self::Quarantined)
    }

    /// Map this [`TrustLevel`] onto the BMAN v3 [`TrustTier`] lattice.
    #[inline]
    pub const fn as_trust_tier(self) -> TrustTier {
        match self {
            Self::Quarantined => TrustTier::L0Staging,
            Self::Corroborated => TrustTier::L1Corroborated,
            Self::Verified => TrustTier::L2Verified,
            Self::Axiom => TrustTier::L3Axiom,
        }
    }

    /// Canonical label for audit and provenance metadata.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Quarantined => "L0Quarantined",
            Self::Corroborated => "L1Corroborated",
            Self::Verified => "L2Verified",
            Self::Axiom => "L3Axiom",
        }
    }
}

/// Kind of raw media stream consumed by the pipe bridge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MediaStreamKind {
    /// Raw packed 24-bit RGB video frames (`width * height * 3` bytes per frame).
    VideoRgb24,
    /// Raw mono signed 16-bit little-endian PCM audio (`s16le`).
    AudioPcmS16Le,
}

/// Fail-closed configuration for external media pipe ingestion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaPipeConfig {
    /// Maximum number of video or acoustic frames permitted in a single stream.
    pub max_frames: usize,
    /// Maximum total raw bytes permitted from the pipe before failing closed.
    pub max_bytes: usize,
    /// Target video frame width in pixels (RGB24).
    pub frame_width: u32,
    /// Target video frame height in pixels (RGB24).
    pub frame_height: u32,
    /// Target audio sample rate in Hz (mono `s16le`).
    pub sample_rate: u32,
    /// Number of signed 16-bit PCM samples grouped into each acoustic frame token.
    pub pcm_frame_samples: usize,
    /// Optional root directory confining all input paths (rejects `..` and symlink escape).
    pub allowed_root: Option<PathBuf>,
    /// Biba trust tag applied to all output tokens (must be [`TrustLevel::Quarantined`]).
    pub trust_level: TrustLevel,
    /// Executable name or path for `ffmpeg` (defaults to `"ffmpeg"`).
    pub ffmpeg_binary: String,
}

impl Default for MediaPipeConfig {
    fn default() -> Self {
        Self {
            max_frames: DEFAULT_MAX_FRAMES,
            max_bytes: DEFAULT_MAX_BYTES,
            frame_width: DEFAULT_FRAME_WIDTH,
            frame_height: DEFAULT_FRAME_HEIGHT,
            sample_rate: DEFAULT_SAMPLE_RATE,
            pcm_frame_samples: DEFAULT_PCM_FRAME_SAMPLES,
            allowed_root: None,
            trust_level: TrustLevel::Quarantined,
            ffmpeg_binary: String::from("ffmpeg"),
        }
    }
}

impl MediaPipeConfig {
    /// Validate common configuration invariants, failing closed on zero bounds,
    /// oversized dimensions/rates, or attempts to bypass Biba `L0` quarantine.
    pub fn validate(&self) -> Result<(), FfmpegBridgeError> {
        if !self.trust_level.is_quarantined() {
            return Err(FfmpegBridgeError::QuarantineViolation {
                requested: self.trust_level,
            });
        }
        if self.max_frames == 0 {
            return Err(FfmpegBridgeError::InvalidConfig(
                "max_frames must be greater than zero".into(),
            ));
        }
        if self.max_bytes == 0 {
            return Err(FfmpegBridgeError::InvalidConfig(
                "max_bytes must be greater than zero".into(),
            ));
        }
        if self.frame_width == 0 || self.frame_width > MAX_FRAME_DIMENSION {
            return Err(FfmpegBridgeError::InvalidConfig(format!(
                "frame_width {} out of bounds (1..={})",
                self.frame_width, MAX_FRAME_DIMENSION
            )));
        }
        if self.frame_height == 0 || self.frame_height > MAX_FRAME_DIMENSION {
            return Err(FfmpegBridgeError::InvalidConfig(format!(
                "frame_height {} out of bounds (1..={})",
                self.frame_height, MAX_FRAME_DIMENSION
            )));
        }
        if self.sample_rate == 0 || self.sample_rate > MAX_SAMPLE_RATE {
            return Err(FfmpegBridgeError::InvalidConfig(format!(
                "sample_rate {} out of bounds (1..={})",
                self.sample_rate, MAX_SAMPLE_RATE
            )));
        }
        if self.pcm_frame_samples == 0 {
            return Err(FfmpegBridgeError::InvalidConfig(
                "pcm_frame_samples must be greater than zero".into(),
            ));
        }
        if self.ffmpeg_binary.trim().is_empty()
            || self.ffmpeg_binary.contains('\0')
            || self.ffmpeg_binary.starts_with('-')
        {
            return Err(FfmpegBridgeError::InvalidConfig(
                "ffmpeg_binary must be a non-empty executable name not starting with '-'".into(),
            ));
        }
        Ok(())
    }

    /// Checked byte size of a single RGB24 frame (`frame_width * frame_height * 3`).
    pub fn rgb24_frame_bytes(&self) -> Result<usize, FfmpegBridgeError> {
        let pixels = (self.frame_width as usize)
            .checked_mul(self.frame_height as usize)
            .ok_or_else(|| FfmpegBridgeError::InvalidConfig("frame dimensions overflow".into()))?;
        pixels
            .checked_mul(3)
            .ok_or_else(|| FfmpegBridgeError::InvalidConfig("rgb24 frame byte size overflow".into()))
    }

    /// Checked byte size of a single `s16le` PCM frame (`pcm_frame_samples * 2`).
    pub fn pcm_frame_bytes(&self) -> Result<usize, FfmpegBridgeError> {
        self.pcm_frame_samples
            .checked_mul(2)
            .ok_or_else(|| FfmpegBridgeError::InvalidConfig("pcm frame byte size overflow".into()))
    }
}

/// Fail-closed error type returned by [`FfmpegBridge`] and streaming media readers.
#[derive(Debug)]
pub enum FfmpegBridgeError {
    /// Invalid or out-of-bounds [`MediaPipeConfig`].
    InvalidConfig(String),
    /// Caller attempted to ingest external media above Biba `L0` quarantine.
    QuarantineViolation {
        /// The disallowed trust level requested in config.
        requested: TrustLevel,
    },
    /// Input path failed lexical or canonical confinement (`..`, symlink escape, or bad root).
    PathEscape(String),
    /// Input filename or path posed an argument-injection or protocol-injection risk.
    ArgumentInjection(String),
    /// Incoming stream exceeded `MediaPipeConfig::max_bytes`.
    ByteLimitExceeded {
        /// Configured byte cap.
        max_bytes: usize,
        /// Bytes observed when the cap was breached.
        observed: usize,
    },
    /// Incoming stream exceeded `MediaPipeConfig::max_frames`.
    FrameLimitExceeded {
        /// Configured frame cap.
        max_frames: usize,
    },
    /// Stream ended mid-frame or with an odd trailing byte count for `s16le` PCM.
    TruncatedFrame {
        /// Expected byte multiple or frame size.
        expected: usize,
        /// Actual trailing byte count read before EOF.
        got: usize,
    },
    /// Underlying I/O error reading from the pipe or spawning the subprocess.
    Io(io::Error),
    /// Subprocess exited with a non-zero status code.
    ProcessFailed {
        /// Process exit code, if available.
        code: Option<i32>,
        /// Bounded stderr diagnostic excerpt.
        stderr: String,
    },
}

impl fmt::Display for FfmpegBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid media pipe config: {msg}"),
            Self::QuarantineViolation { requested } => write!(
                f,
                "biba quarantine violation: external media must use L0 Quarantined, got {}",
                requested.as_str()
            ),
            Self::PathEscape(msg) => write!(f, "path confinement rejected input: {msg}"),
            Self::ArgumentInjection(msg) => {
                write!(f, "argument/protocol injection rejected: {msg}")
            }
            Self::ByteLimitExceeded {
                max_bytes,
                observed,
            } => write!(
                f,
                "media stream exceeded max_bytes limit ({observed} > {max_bytes})"
            ),
            Self::FrameLimitExceeded { max_frames } => {
                write!(f, "media stream exceeded max_frames limit ({max_frames})")
            }
            Self::TruncatedFrame { expected, got } => write!(
                f,
                "truncated media frame at EOF (expected {expected} bytes, got {got})"
            ),
            Self::Io(err) => write!(f, "media pipe I/O error: {err}"),
            Self::ProcessFailed { code, stderr } => {
                write!(f, "external media process failed (exit={code:?}): {stderr}")
            }
        }
    }
}

impl std::error::Error for FfmpegBridgeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for FfmpegBridgeError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Quarantined Phase 16 `u24` token output produced by [`FfmpegBridge`] or the streaming readers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuarantinedMediaBatch {
    /// Emitted Phase 16 `u24` visual/acoustic tokens (with framing tokens).
    pub tokens: Vec<TokenId>,
    /// Number of decoded video or acoustic frames processed.
    pub frames_processed: usize,
    /// Exact number of raw bytes consumed from the pipe.
    pub bytes_read: usize,
    /// Biba trust level (always [`TrustLevel::Quarantined`]).
    pub trust_level: TrustLevel,
    /// Corresponding BMAN v3 shard trust tier (always [`TrustTier::L0Staging`]).
    pub biba_tier: TrustTier,
    /// Kind of raw media stream decoded.
    pub modality: MediaStreamKind,
    /// Deterministic FNV-1a 64-bit digest over all consumed raw stream bytes.
    pub content_hash: u64,
}

impl QuarantinedMediaBatch {
    /// True iff this batch is tagged with Biba `L0` quarantine (`TrustLevel::Quarantined` and
    /// `TrustTier::L0Staging`).
    #[inline]
    pub const fn is_l0_quarantined(&self) -> bool {
        self.trust_level.is_quarantined() && matches!(self.biba_tier, TrustTier::L0Staging)
    }
}

/// Update a streaming FNV-1a 64-bit hash state with `bytes`.
#[inline]
fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

/// Read up to `buf.len()` bytes from `reader`, retrying on `ErrorKind::Interrupted` and
/// short reads until either `buf` is full or clean EOF (`0` bytes) is reached.
fn read_exact_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

/// Probe whether `reader` has at least one more unread byte without consuming more than 1 byte.
fn has_trailing_byte<R: Read>(reader: &mut R) -> io::Result<bool> {
    let mut probe = [0u8; 1];
    loop {
        match reader.read(&mut probe) {
            Ok(0) => return Ok(false),
            Ok(_) => return Ok(true),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
}

/// Deterministically stream raw RGB24 frames (`width * height * 3` bytes each) from any
/// [`Read`] source, enforcing `max_bytes` / `max_frames` caps and emitting Phase 16 `u24`
/// visual patch tokens (`0x10_0000..=0x1F_FFFF`, framed with `IMG_START` / `IMG_ROW` / `IMG_END`)
/// tagged with Biba `L0` quarantine.
///
/// Works identically on native targets and `wasm32-unknown-unknown` with peak buffer memory
/// bounded to a single frame.
pub fn read_raw_rgb24_frames_from_reader<R: Read>(
    reader: &mut R,
    config: &MediaPipeConfig,
) -> Result<QuarantinedMediaBatch, FfmpegBridgeError> {
    config.validate()?;
    let frame_bytes = config.rgb24_frame_bytes()?;
    if frame_bytes > config.max_bytes {
        return Err(FfmpegBridgeError::ByteLimitExceeded {
            max_bytes: config.max_bytes,
            observed: frame_bytes,
        });
    }

    let width = config.frame_width as usize;
    let height = config.frame_height as usize;
    let mut frame_buf = vec![0u8; frame_bytes];
    let mut tokens: Vec<TokenId> = Vec::new();
    let mut frames_processed = 0usize;
    let mut bytes_read = 0usize;
    let mut hash = FNV1A_OFFSET_BASIS;

    loop {
        if frames_processed == config.max_frames {
            if has_trailing_byte(reader)? {
                return Err(FfmpegBridgeError::FrameLimitExceeded {
                    max_frames: config.max_frames,
                });
            }
            break;
        }

        let remaining_bytes = config.max_bytes.saturating_sub(bytes_read);
        if remaining_bytes < frame_bytes {
            // Check whether the stream actually has more data beyond the byte cap.
            if has_trailing_byte(reader)? {
                return Err(FfmpegBridgeError::ByteLimitExceeded {
                    max_bytes: config.max_bytes,
                    observed: bytes_read.saturating_add(1),
                });
            }
            break;
        }

        let got = read_exact_or_eof(reader, &mut frame_buf)?;
        if got == 0 {
            break;
        }
        if got < frame_bytes {
            return Err(FfmpegBridgeError::TruncatedFrame {
                expected: frame_bytes,
                got,
            });
        }

        bytes_read = bytes_read.saturating_add(got);
        hash = fnv1a_update(hash, &frame_buf);
        let frame_tokens = encode_rgb_image_patches(&frame_buf, width, height);
        tokens.extend_from_slice(&frame_tokens);
        frames_processed += 1;
    }

    Ok(QuarantinedMediaBatch {
        tokens,
        frames_processed,
        bytes_read,
        trust_level: TrustLevel::Quarantined,
        biba_tier: TrustLevel::Quarantined.as_trust_tier(),
        modality: MediaStreamKind::VideoRgb24,
        content_hash: hash,
    })
}

/// Deterministically stream raw mono signed 16-bit little-endian PCM (`s16le`) audio from any
/// [`Read`] source, enforcing `max_bytes` / `max_frames` caps and emitting Phase 16 `u24`
/// acoustic fingerprint tokens (`[AUDIO_START, fp_0, ..., AUDIO_END]` with `fp_i` in
/// `0x40_0000..=0x4F_FFFF`) tagged with Biba `L0` quarantine.
///
/// Works identically on native targets and `wasm32-unknown-unknown` with peak buffer memory
/// bounded to a single acoustic frame.
pub fn read_raw_pcm_s16le_from_reader<R: Read>(
    reader: &mut R,
    config: &MediaPipeConfig,
) -> Result<QuarantinedMediaBatch, FfmpegBridgeError> {
    config.validate()?;
    let frame_bytes = config.pcm_frame_bytes()?;
    let buffer_bytes = frame_bytes.min(config.max_bytes);
    let mut raw_buf = vec![0u8; buffer_bytes];
    let mut sample_buf: Vec<i16> = Vec::with_capacity(buffer_bytes / 2);
    let mut tokens: Vec<TokenId> = Vec::new();
    tokens.push(AUDIO_START);

    let mut frames_processed = 0usize;
    let mut bytes_read = 0usize;
    let mut prev_log_energy_q: Option<u8> = None;
    let mut hash = FNV1A_OFFSET_BASIS;

    loop {
        if frames_processed == config.max_frames {
            if has_trailing_byte(reader)? {
                return Err(FfmpegBridgeError::FrameLimitExceeded {
                    max_frames: config.max_frames,
                });
            }
            break;
        }

        let remaining_bytes = config.max_bytes.saturating_sub(bytes_read);
        if remaining_bytes == 0 {
            if has_trailing_byte(reader)? {
                return Err(FfmpegBridgeError::ByteLimitExceeded {
                    max_bytes: config.max_bytes,
                    observed: bytes_read.saturating_add(1),
                });
            }
            break;
        }

        let to_read = frame_bytes.min(remaining_bytes);
        let got = read_exact_or_eof(reader, &mut raw_buf[..to_read])?;
        if got == 0 {
            break;
        }

        // If we hit the exact remaining_bytes cap and it's smaller than a full frame,
        // verify whether the stream actually has more bytes beyond max_bytes.
        if got == remaining_bytes && has_trailing_byte(reader)? {
            return Err(FfmpegBridgeError::ByteLimitExceeded {
                max_bytes: config.max_bytes,
                observed: bytes_read.saturating_add(got).saturating_add(1),
            });
        }

        // Signed 16-bit PCM requires an even byte count.
        if got % 2 != 0 {
            return Err(FfmpegBridgeError::TruncatedFrame {
                expected: got + 1,
                got,
            });
        }

        bytes_read = bytes_read.saturating_add(got);
        hash = fnv1a_update(hash, &raw_buf[..got]);

        sample_buf.clear();
        for chunk in raw_buf[..got].chunks_exact(2) {
            sample_buf.push(i16::from_le_bytes([chunk[0], chunk[1]]));
        }
        let (tok, cur_e) = encode_pcm_frame(&sample_buf, prev_log_energy_q);
        tokens.push(tok);
        prev_log_energy_q = Some(cur_e);
        frames_processed += 1;

        if got < frame_bytes {
            break;
        }
    }

    tokens.push(AUDIO_END);

    Ok(QuarantinedMediaBatch {
        tokens,
        frames_processed,
        bytes_read,
        trust_level: TrustLevel::Quarantined,
        biba_tier: TrustLevel::Quarantined.as_trust_tier(),
        modality: MediaStreamKind::AudioPcmS16Le,
        content_hash: hash,
    })
}

/// Detect dangerous `ffmpeg` protocol / URL prefixes (e.g. `http://`, `concat:`, `pipe:`,
/// `subfile:`, `crypto:`, `data:`, `fd:`) while permitting standard Windows drive letters
/// such as `C:\path`.
fn has_disallowed_protocol_prefix(raw: &str) -> bool {
    if raw.contains("://") {
        return true;
    }
    if let Some(colon_idx) = raw.find(':') {
        let prefix = &raw[..colon_idx];
        // Allow single ASCII drive letter like "C:\foo" or "D:/bar".
        let is_drive_letter = prefix.len() == 1
            && prefix.as_bytes()[0].is_ascii_alphabetic()
            && raw[colon_idx + 1..].starts_with(['\\', '/']);
        if !is_drive_letter {
            return true;
        }
    }
    false
}

/// Decoupled out-of-process `ffmpeg` / external encoder pipe bridge.
///
/// Validates input paths against traversal, symlink escape, and argument injection,
/// builds deterministic `ffmpeg` CLI arguments, and streams raw RGB24 / PCM `s16le`
/// output directly into Phase 16 `u24` tokens under Biba `L0` quarantine.
#[derive(Clone, Debug)]
pub struct FfmpegBridge {
    config: MediaPipeConfig,
}

impl FfmpegBridge {
    /// Construct a new [`FfmpegBridge`] after validating `config` fail-closed.
    pub fn new(config: MediaPipeConfig) -> Result<Self, FfmpegBridgeError> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Borrow the active [`MediaPipeConfig`].
    #[inline]
    pub fn config(&self) -> &MediaPipeConfig {
        &self.config
    }

    /// Validate `input_path` against empty/control-byte inputs, leading-dash argument
    /// injection, protocol-prefix injection, `..` parent traversal, and (when
    /// `allowed_root` is configured) canonical root confinement and symlink escape.
    ///
    /// Returns a safe, argument-injection-proof path string ready for `ffmpeg -i`.
    pub fn validate_input_path(&self, input_path: &Path) -> Result<String, FfmpegBridgeError> {
        self.config.validate()?;

        let raw = input_path.to_str().ok_or_else(|| {
            FfmpegBridgeError::PathEscape("input path contains invalid UTF-8".into())
        })?;
        if raw.is_empty() {
            return Err(FfmpegBridgeError::PathEscape(
                "input path must not be empty".into(),
            ));
        }
        if raw.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7F) {
            return Err(FfmpegBridgeError::ArgumentInjection(
                "input path contains NUL or ASCII control bytes".into(),
            ));
        }
        if raw.starts_with('-') {
            return Err(FfmpegBridgeError::ArgumentInjection(format!(
                "leading-dash input path rejected: {raw}"
            )));
        }
        if has_disallowed_protocol_prefix(raw) {
            return Err(FfmpegBridgeError::ArgumentInjection(format!(
                "disallowed protocol/URI scheme in input path: {raw}"
            )));
        }

        // Reject any lexical `..` parent directory traversal component unconditionally.
        for comp in input_path.components() {
            if matches!(comp, Component::ParentDir) {
                return Err(FfmpegBridgeError::PathEscape(format!(
                    "parent directory traversal ('..') rejected: {raw}"
                )));
            }
        }

        // Reject file names starting with '-' on any component as an extra defense-in-depth
        // guard when no canonical root resolves it to an absolute path.
        if let Some(name) = input_path.file_name().and_then(|n| n.to_str()) {
            if name.starts_with('-') && self.config.allowed_root.is_none() {
                return Err(FfmpegBridgeError::ArgumentInjection(format!(
                    "leading-dash filename rejected: {raw}"
                )));
            }
        }

        if let Some(root) = &self.config.allowed_root {
            return self.confine_to_root(root, input_path);
        }

        // When no allowed_root is set, normalize relative paths with `./` prefix if needed
        // so the path argument can never be misinterpreted as an option flag.
        if input_path.is_absolute() || raw.starts_with("./") || raw.starts_with(".\\") {
            Ok(raw.to_string())
        } else {
            Ok(format!("./{raw}"))
        }
    }

    /// Native filesystem confinement: canonicalize both `root` and the target path to
    /// defeat symlink escapes and verify the canonical target stays inside `root`.
    #[cfg(not(target_arch = "wasm32"))]
    fn confine_to_root(&self, root: &Path, input_path: &Path) -> Result<String, FfmpegBridgeError> {
        let canonical_root = std::fs::canonicalize(root).map_err(|e| {
            FfmpegBridgeError::PathEscape(format!(
                "allowed_root '{}' cannot be canonicalized: {e}",
                root.display()
            ))
        })?;
        if !canonical_root.is_dir() {
            return Err(FfmpegBridgeError::PathEscape(format!(
                "allowed_root '{}' is not a directory",
                canonical_root.display()
            )));
        }

        let candidate = if input_path.is_absolute() {
            input_path.to_path_buf()
        } else {
            canonical_root.join(input_path)
        };

        let canonical_target = std::fs::canonicalize(&candidate).map_err(|e| {
            FfmpegBridgeError::PathEscape(format!(
                "input path '{}' cannot be canonicalized: {e}",
                candidate.display()
            ))
        })?;

        if !canonical_target.starts_with(&canonical_root) {
            return Err(FfmpegBridgeError::PathEscape(format!(
                "resolved path '{}' escapes allowed_root '{}'",
                canonical_target.display(),
                canonical_root.display()
            )));
        }
        if !canonical_target.is_file() {
            return Err(FfmpegBridgeError::PathEscape(format!(
                "resolved path '{}' is not a regular file",
                canonical_target.display()
            )));
        }

        let safe = canonical_target.to_str().ok_or_else(|| {
            FfmpegBridgeError::PathEscape("canonical path is not valid UTF-8".into())
        })?;
        if safe.starts_with('-') {
            return Err(FfmpegBridgeError::ArgumentInjection(format!(
                "canonical path unexpectedly starts with '-': {safe}"
            )));
        }
        Ok(safe.to_string())
    }

    /// `wasm32` lexical confinement fallback when `allowed_root` is configured without host FS.
    #[cfg(target_arch = "wasm32")]
    fn confine_to_root(&self, root: &Path, input_path: &Path) -> Result<String, FfmpegBridgeError> {
        for comp in root.components() {
            if matches!(comp, Component::ParentDir) {
                return Err(FfmpegBridgeError::PathEscape(
                    "allowed_root must not contain '..'".into(),
                ));
            }
        }
        let candidate = if input_path.is_absolute() {
            if !input_path.starts_with(root) {
                return Err(FfmpegBridgeError::PathEscape(format!(
                    "input path '{}' escapes allowed_root '{}'",
                    input_path.display(),
                    root.display()
                )));
            }
            input_path.to_path_buf()
        } else {
            root.join(input_path)
        };
        let safe = candidate.to_str().ok_or_else(|| {
            FfmpegBridgeError::PathEscape("confined path is not valid UTF-8".into())
        })?;
        if safe.starts_with('-') {
            return Err(FfmpegBridgeError::ArgumentInjection(format!(
                "confined path starts with '-': {safe}"
            )));
        }
        Ok(safe.to_string())
    }

    /// Build hardened `ffmpeg` CLI arguments to decode `input_path` into bounded raw RGB24
    /// video frames on `stdout` (`pipe:1`).
    ///
    /// Rejects leading-dash filenames, protocol schemes, `..` traversal, and (when
    /// `allowed_root` is set) symlink escapes.
    pub fn build_video_rgb24_args(&self, input_path: &Path) -> Result<Vec<String>, FfmpegBridgeError> {
        let safe_input = self.validate_input_path(input_path)?;
        let mut args = vec![
            String::from("-nostdin"),
            String::from("-hide_banner"),
            String::from("-loglevel"),
            String::from("error"),
            String::from("-xerror"),
            String::from("-protocol_whitelist"),
            String::from("file"),
            String::from("-format_whitelist"),
            String::from(ALLOWED_DEMUXERS),
            String::from("-i"),
            safe_input,
            String::from("-an"),
            String::from("-sn"),
            String::from("-dn"),
            String::from("-vsync"),
            String::from("0"),
            String::from("-f"),
            String::from("rawvideo"),
            String::from("-pix_fmt"),
            String::from("rgb24"),
            String::from("-s"),
            format!("{}x{}", self.config.frame_width, self.config.frame_height),
        ];
        if let Some(probe_cap) = self.config.max_frames.checked_add(1) {
            args.push(String::from("-frames:v"));
            args.push(probe_cap.to_string());
        }
        args.push(String::from("pipe:1"));
        Ok(args)
    }

    /// Build hardened `ffmpeg` CLI arguments to decode `input_path` into bounded mono
    /// signed 16-bit little-endian PCM (`s16le`) audio on `stdout` (`pipe:1`).
    ///
    /// Rejects leading-dash filenames, protocol schemes, `..` traversal, and (when
    /// `allowed_root` is set) symlink escapes.
    pub fn build_audio_pcm_args(&self, input_path: &Path) -> Result<Vec<String>, FfmpegBridgeError> {
        let safe_input = self.validate_input_path(input_path)?;
        Ok(vec![
            String::from("-nostdin"),
            String::from("-hide_banner"),
            String::from("-loglevel"),
            String::from("error"),
            String::from("-xerror"),
            String::from("-protocol_whitelist"),
            String::from("file"),
            String::from("-format_whitelist"),
            String::from(ALLOWED_DEMUXERS),
            String::from("-i"),
            safe_input,
            String::from("-vn"),
            String::from("-sn"),
            String::from("-dn"),
            String::from("-f"),
            String::from("s16le"),
            String::from("-ac"),
            String::from("1"),
            String::from("-ar"),
            self.config.sample_rate.to_string(),
            String::from("pipe:1"),
        ])
    }

    /// Convenience wrapper over [`read_raw_rgb24_frames_from_reader`] using this bridge's config.
    pub fn read_rgb24_frames<R: Read>(
        &self,
        reader: &mut R,
    ) -> Result<QuarantinedMediaBatch, FfmpegBridgeError> {
        read_raw_rgb24_frames_from_reader(reader, &self.config)
    }

    /// Convenience wrapper over [`read_raw_pcm_s16le_from_reader`] using this bridge's config.
    pub fn read_pcm_s16le<R: Read>(
        &self,
        reader: &mut R,
    ) -> Result<QuarantinedMediaBatch, FfmpegBridgeError> {
        read_raw_pcm_s16le_from_reader(reader, &self.config)
    }

    /// Spawn `ffmpeg` out-of-process to decode `input_path` into raw RGB24 frames over `stdout`
    /// and stream them directly into quarantined Phase 16 `u24` visual tokens.
    ///
    /// Enforces path confinement, argument-injection guards, `max_bytes` / `max_frames` caps,
    /// and kills the child process immediately on any cap breach.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn spawn_and_read_frames(
        &self,
        input_path: &Path,
    ) -> Result<QuarantinedMediaBatch, FfmpegBridgeError> {
        let args = self.build_video_rgb24_args(input_path)?;
        self.spawn_and_stream(&args, MediaStreamKind::VideoRgb24, MAX_FFMPEG_RUNTIME)
    }

    /// Spawn `ffmpeg` out-of-process to decode `input_path` into mono `s16le` PCM over `stdout`
    /// and stream it directly into quarantined Phase 16 `u24` acoustic fingerprint tokens.
    ///
    /// Enforces path confinement, argument-injection guards, `max_bytes` / `max_frames` caps,
    /// and kills the child process immediately on any cap breach.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn spawn_and_read_pcm(
        &self,
        input_path: &Path,
    ) -> Result<QuarantinedMediaBatch, FfmpegBridgeError> {
        let args = self.build_audio_pcm_args(input_path)?;
        self.spawn_and_stream(&args, MediaStreamKind::AudioPcmS16Le, MAX_FFMPEG_RUNTIME)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn spawn_and_stream(
        &self,
        args: &[String],
        kind: MediaStreamKind,
        max_runtime: Duration,
    ) -> Result<QuarantinedMediaBatch, FfmpegBridgeError> {
        let mut child = Command::new(&self.config.ffmpeg_binary)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let mut stdout = child.stdout.take().ok_or_else(|| {
            let _ = child.kill();
            let _ = child.wait();
            io::Error::new(io::ErrorKind::BrokenPipe, "child stdout pipe unavailable")
        })?;

        let stderr_pipe = child.stderr.take();
        let stderr_handle = std::thread::spawn(move || drain_bounded_stderr(stderr_pipe));

        let child = Arc::new(Mutex::new(child));
        let watched = Arc::clone(&child);
        let (finished, watch) = mpsc::channel::<()>();
        let watchdog = std::thread::spawn(move || {
            let timed_out = watch.recv_timeout(max_runtime) == Err(RecvTimeoutError::Timeout);
            if timed_out {
                let _ = lock_child(&watched).kill();
            }
            timed_out
        });

        let read_result = match kind {
            MediaStreamKind::VideoRgb24 => read_raw_rgb24_frames_from_reader(&mut stdout, &self.config),
            MediaStreamKind::AudioPcmS16Le => read_raw_pcm_s16le_from_reader(&mut stdout, &self.config),
        };

        drop(stdout);
        if read_result.is_err() {
            // Fail-closed: ensure the child process is terminated and reaped on cap breach.
            let _ = lock_child(&child).kill();
        }
        let status = loop {
            if let Some(status) = lock_child(&child).try_wait()? {
                break status;
            }
            std::thread::sleep(Duration::from_millis(2));
        };
        drop(finished);
        let timed_out = watchdog.join().unwrap_or(false);
        let stderr = stderr_handle.join().unwrap_or_default();
        if timed_out {
            return Err(FfmpegBridgeError::Io(io::Error::new(
                io::ErrorKind::TimedOut,
                format!("ffmpeg ran longer than {} s", max_runtime.as_secs_f64()),
            )));
        }

        match read_result {
            Ok(batch) => {
                if !status.success() {
                    return Err(FfmpegBridgeError::ProcessFailed {
                        code: status.code(),
                        stderr,
                    });
                }
                Ok(batch)
            }
            Err(err) => Err(err),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn lock_child(child: &Mutex<Child>) -> MutexGuard<'_, Child> {
    child.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(not(target_arch = "wasm32"))]
fn drain_bounded_stderr(stderr_pipe: Option<std::process::ChildStderr>) -> String {
    let Some(mut pipe) = stderr_pipe else {
        return String::new();
    };
    let mut retained = Vec::new();
    let mut scratch = [0u8; 1024];
    loop {
        match pipe.read(&mut scratch) {
            Ok(0) => break,
            Ok(n) => {
                let remaining = MAX_STDERR_BYTES.saturating_sub(retained.len());
                if remaining > 0 {
                    let take = n.min(remaining);
                    retained.extend_from_slice(&scratch[..take]);
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    String::from_utf8_lossy(&retained).trim().to_string()
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn a_decoder_that_never_ends_is_stopped() {
        let bridge = FfmpegBridge::new(MediaPipeConfig {
            ffmpeg_binary: "sleep".to_string(),
            ..MediaPipeConfig::default()
        })
        .unwrap();
        let started = std::time::Instant::now();
        let result = bridge.spawn_and_stream(
            &["30".to_string()],
            MediaStreamKind::AudioPcmS16Le,
            Duration::from_millis(100),
        );
        assert!(
            matches!(&result, Err(FfmpegBridgeError::Io(e)) if e.kind() == io::ErrorKind::TimedOut),
            "{result:?}"
        );
        assert!(started.elapsed() < Duration::from_secs(10));
    }
}
