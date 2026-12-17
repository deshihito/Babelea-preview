//! Phase 17 (v0.5.0) CLI subcommands for multimodal media ingestion and retrieval:
//! - `babelea ingest-media <file> --pack <out.bpack> [--caption <text>] [--modality auto|image-rgb|png|bmp|ppm|wav|audio-pcm|vq-tokens|vq-ndjson] [--width <W>] [--height <H>] [--store-raw-bsrc] [--json]`
//! - `babelea query-media <query_file> --pack <in.bpack> [--modality auto|image-rgb|png|bmp|ppm|wav|audio-pcm|vq-tokens|vq-ndjson] [--width <W>] [--height <H>] [--top-k <N>] [--mode wand|bfmi] [--verify-proof] [--json]`
//!
//! Zero external crates; all media encoding delegates to Phase 16's deterministic,
//! pure-integer `u24` multimodal tokenizers (`encode_rgb_image_patches`,
//! `encode_pcm_stream`, and `pack_external_vq`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::atomize::bfmi::BfmiIndex;
use crate::bpack::{write_atomic_bytes, write_bpack, Bpack, BsrcStore, BuildOptions};
use crate::fact::{fact_id_for, Day, Fact, FactId, FactKind, SourceRef, TokenBlock, TokenId};
use crate::index::Index;
use crate::ingest::media_png::{png_to_visual_tokens, PNG_SIGNATURE};
use crate::ingest::media_raster::raster_to_visual_tokens;
use crate::ingest::vq_ndjson::parse_vq_ndjson_stream;
use crate::serve::bproof::{
    hex_encode_32, verify_bproof_offline, BproofCertificate, BproofIssueParams, BproofSpanInput,
    BproofVerifyContext, BsrcMerkleTree, TRUST_TIER_L2_VERIFIED,
};
use crate::serve::JsonVal;
use crate::store::Store;
use crate::tokenizer::acoustic_rvq::{
    decode_acoustic_fingerprint, encode_pcm_stream, pack_acoustic_fingerprint, AcousticFingerprint,
};
use crate::tokenizer::multimodal::{
    encode_bsrc_media_anchor, encode_rgb_image_patches, pack_external_vq, ModalityPlane,
    BSRC_MEDIA_REF, EXTERNAL_VQ_END, EXT_VQ_END, EXT_VQ_START, MULTIMODAL_PLANE_START,
};
use crate::tokenizer::{O200kTokenizer, Tokenizer};

/// Default PCM frame length (in samples) for `audio-pcm` acoustic fingerprinting.
pub const DEFAULT_PCM_FRAME_LEN: usize = 256;
/// Default PCM hop length (in samples) for `audio-pcm` acoustic fingerprinting.
pub const DEFAULT_PCM_HOP_LEN: usize = 128;
/// Default number of hits returned by `query-media`.
pub const DEFAULT_QUERY_TOP_K: usize = 5;

/// Usage string for `babelea ingest-media`.
pub const INGEST_MEDIA_USAGE: &str = "usage: babelea ingest-media <file> --pack <out.bpack> [--caption <text>] [--modality auto|image-rgb|png|bmp|ppm|wav|audio-pcm|vq-tokens|vq-ndjson] [--width <W>] [--height <H>] [--store-raw-bsrc] [--json]";

/// Usage string for `babelea query-media`.
pub const QUERY_MEDIA_USAGE: &str = "usage: babelea query-media <query_file> --pack <in.bpack> [--modality auto|image-rgb|png|bmp|ppm|wav|audio-pcm|vq-tokens|vq-ndjson] [--width <W>] [--height <H>] [--top-k <N>] [--mode wand|bfmi] [--verify-proof] [--json]";

/// Supported media modalities for `ingest-media` and `query-media`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaModality {
    /// Auto-detect modality from flags, magic bytes, file extension, or content.
    Auto,
    /// Raw 24-bit RGB pixels (`width * height * 3` bytes).
    ImageRgb,
    /// PNG image (`\x89PNG\r\n\x1a\n`, 8-bit Grayscale/RGB/RGBA).
    Png,
    /// Uncompressed Windows BMP image (`BM`, 24-bit BGR / 32-bit BGRA).
    Bmp,
    /// Netpbm PPM (`P6`) or PGM (`P5`) raster image.
    Ppm,
    /// Uncompressed RIFF/WAVE container (`RIFF...WAVE`, 8/16/24/32-bit PCM, 32-bit float, or `0xFFFE`).
    Wav,
    /// Raw little-endian signed 16-bit PCM (`s16le`) or uncompressed RIFF/WAVE PCM.
    AudioPcm,
    /// Whitespace- or comma-separated external VQ token IDs.
    VqTokens,
    /// External VQ encoder NDJSON stream (TiTok / VQGAN / EnCodec / Mimi).
    VqNdjson,
}

impl MediaModality {
    /// Parse a `--modality` flag value.
    pub fn parse(raw: &str) -> Result<Self, CliMediaError> {
        match raw {
            "auto" => Ok(Self::Auto),
            "image-rgb" => Ok(Self::ImageRgb),
            "png" => Ok(Self::Png),
            "bmp" => Ok(Self::Bmp),
            "ppm" | "pgm" => Ok(Self::Ppm),
            "wav" => Ok(Self::Wav),
            "audio-pcm" => Ok(Self::AudioPcm),
            "vq-tokens" => Ok(Self::VqTokens),
            "vq-ndjson" => Ok(Self::VqNdjson),
            other => Err(CliMediaError::Usage(format!(
                "invalid --modality '{other}': expected one of auto, image-rgb, png, bmp, ppm, wav, audio-pcm, vq-tokens, vq-ndjson"
            ))),
        }
    }

    /// Canonical CLI string name for this modality.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::ImageRgb => "image-rgb",
            Self::Png => "png",
            Self::Bmp => "bmp",
            Self::Ppm => "ppm",
            Self::Wav => "wav",
            Self::AudioPcm => "audio-pcm",
            Self::VqTokens => "vq-tokens",
            Self::VqNdjson => "vq-ndjson",
        }
    }

    /// Modality tag byte stored in `.bproof` headers.
    #[inline]
    const fn bproof_modality_byte(self) -> u8 {
        match self {
            Self::Auto => 0,
            Self::ImageRgb | Self::Png | Self::Bmp | Self::Ppm => 1,
            Self::AudioPcm | Self::Wav => 2,
            Self::VqTokens | Self::VqNdjson => 4,
        }
    }
}

/// Retrieval mode for `babelea query-media`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryMediaMode {
    /// Cross-modal Block-Max WAND search (`Bpack::search_cross_modal_wand`).
    Wand,
    /// Exact `u24` token subsequence search over `.bfmi` (`BfmiIndex::locate_u24_subsequence`).
    Bfmi,
}

impl QueryMediaMode {
    /// Parse a `--mode` flag value.
    pub fn parse(raw: &str) -> Result<Self, CliMediaError> {
        match raw {
            "wand" => Ok(Self::Wand),
            "bfmi" => Ok(Self::Bfmi),
            other => Err(CliMediaError::Usage(format!(
                "invalid --mode '{other}': expected wand or bfmi"
            ))),
        }
    }

    /// Canonical CLI string name for this search mode.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wand => "wand",
            Self::Bfmi => "bfmi",
        }
    }
}

/// Fail-closed error type for `ingest-media` and `query-media`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliMediaError {
    /// Invalid CLI flag, missing required option, or malformed argument (exit code 2).
    Usage(String),
    /// Filesystem or `.bpack`/`.bsrc` I/O error (exit code 1).
    Io(String),
    /// Malformed or incompatible media input payload (exit code 1).
    InvalidInput(String),
    /// `.bproof` Merkle verification failed or sidecar missing (exit code 1).
    ProofFailed(String),
}

impl CliMediaError {
    /// Process exit code associated with this error (`2` for CLI usage errors, `1` otherwise).
    #[inline]
    pub const fn exit_code(&self) -> i32 {
        match self {
            Self::Usage(_) => 2,
            Self::Io(_) | Self::InvalidInput(_) | Self::ProofFailed(_) => 1,
        }
    }
}

impl fmt::Display for CliMediaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage(msg)
            | Self::Io(msg)
            | Self::InvalidInput(msg)
            | Self::ProofFailed(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for CliMediaError {}

/// Parsed arguments for `babelea ingest-media`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IngestMediaArgs {
    /// Path to the input media file.
    pub input_path: PathBuf,
    /// Path to the output `.bpack` shard.
    pub pack_path: PathBuf,
    /// Optional text caption interleaved as Text BPE tokens.
    pub caption: Option<String>,
    /// Explicit or auto-detected media modality.
    pub modality: MediaModality,
    /// Optional image width (for `image-rgb`).
    pub width: Option<usize>,
    /// Optional image height (for `image-rgb`).
    pub height: Option<usize>,
    /// Persist raw input bytes in a `.bsrc` (`BSRM`) sidecar + `.bproof` Merkle certificate.
    pub store_raw_bsrc: bool,
    /// Emit structured JSON output.
    pub as_json: bool,
}

/// Parsed arguments for `babelea query-media`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryMediaArgs {
    /// Path to the query media file.
    pub query_path: PathBuf,
    /// Path to the target `.bpack` shard.
    pub pack_path: PathBuf,
    /// Explicit or auto-detected media modality.
    pub modality: MediaModality,
    /// Optional image width (for `image-rgb`).
    pub width: Option<usize>,
    /// Optional image height (for `image-rgb`).
    pub height: Option<usize>,
    /// Maximum number of hits to return.
    pub top_k: usize,
    /// Search mode (`wand` or `bfmi`).
    pub mode: QueryMediaMode,
    /// Verify `.bproof` Merkle integrity against the `.bsrc` sidecar.
    pub verify_proof: bool,
    /// Emit structured JSON output.
    pub as_json: bool,
}

/// Structured output of `babelea ingest-media`.
#[derive(Clone, Debug)]
pub struct IngestMediaReport {
    /// Input media path.
    pub input_path: String,
    /// Output `.bpack` path.
    pub pack_path: String,
    /// Resolved media modality.
    pub modality: MediaModality,
    /// Deterministic `FactId` assigned to the ingested multimodal block.
    pub fact_id: FactId,
    /// Total tokens in the compiled `TokenBlock`.
    pub token_count: usize,
    /// Number of multimodal + framing tokens.
    pub media_token_count: usize,
    /// Number of interleaved caption Text BPE tokens.
    pub caption_token_count: usize,
    /// Size in bytes of the written `.bpack` file.
    pub pack_bytes: usize,
    /// Whether the compiled `.bpack` uses the 3B/token `u24` `TokenArena`.
    pub is_u24_arena: bool,
    /// Path to the written `.bsrc` (`BSRM`) sidecar, if `--store-raw-bsrc` was enabled.
    pub bsrc_path: Option<String>,
    /// Size in bytes of the written `.bsrc` file.
    pub bsrc_bytes: Option<usize>,
    /// Path to the written `.bproof` sidecar, if generated.
    pub bproof_path: Option<String>,
    /// Hex-encoded 32-byte `.bsrc` Merkle root, if `.bproof` was generated.
    pub bproof_merkle_root: Option<String>,
}

impl IngestMediaReport {
    /// Serialize the report to a [`JsonVal`] object.
    pub fn to_json(&self) -> JsonVal {
        let mut m = BTreeMap::new();
        m.insert("input".to_string(), JsonVal::Str(self.input_path.clone()));
        m.insert("pack".to_string(), JsonVal::Str(self.pack_path.clone()));
        m.insert(
            "modality".to_string(),
            JsonVal::Str(self.modality.as_str().to_string()),
        );
        m.insert("fact_id".to_string(), JsonVal::UInt(self.fact_id));
        m.insert(
            "token_count".to_string(),
            JsonVal::UInt(self.token_count as u64),
        );
        m.insert(
            "media_token_count".to_string(),
            JsonVal::UInt(self.media_token_count as u64),
        );
        m.insert(
            "caption_token_count".to_string(),
            JsonVal::UInt(self.caption_token_count as u64),
        );
        m.insert(
            "pack_bytes".to_string(),
            JsonVal::UInt(self.pack_bytes as u64),
        );
        m.insert("u24_arena".to_string(), JsonVal::Bool(self.is_u24_arena));
        m.insert(
            "bsrc_path".to_string(),
            match &self.bsrc_path {
                Some(p) => JsonVal::Str(p.clone()),
                None => JsonVal::Null,
            },
        );
        m.insert(
            "bsrc_bytes".to_string(),
            match self.bsrc_bytes {
                Some(n) => JsonVal::UInt(n as u64),
                None => JsonVal::Null,
            },
        );
        m.insert(
            "bproof_path".to_string(),
            match &self.bproof_path {
                Some(p) => JsonVal::Str(p.clone()),
                None => JsonVal::Null,
            },
        );
        m.insert(
            "bproof_merkle_root".to_string(),
            match &self.bproof_merkle_root {
                Some(r) => JsonVal::Str(r.clone()),
                None => JsonVal::Null,
            },
        );
        JsonVal::Obj(m)
    }

    /// Format a concise human-readable summary.
    pub fn format_human(&self) -> String {
        let mut lines = Vec::new();
        lines.push(format!(
            "ingested {} -> {} (modality={} fact_id={} tokens={} media={} caption={} bytes={} u24={})",
            self.input_path,
            self.pack_path,
            self.modality.as_str(),
            self.fact_id,
            self.token_count,
            self.media_token_count,
            self.caption_token_count,
            self.pack_bytes,
            self.is_u24_arena,
        ));
        if let (Some(p), Some(n)) = (&self.bsrc_path, self.bsrc_bytes) {
            lines.push(format!("bsrc: {p} ({n} bytes, BSRM binary media)"));
        }
        if let (Some(p), Some(root)) = (&self.bproof_path, &self.bproof_merkle_root) {
            lines.push(format!("bproof: {p} (merkle_root={root})"));
        }
        lines.join("\n")
    }
}

/// Single retrieved multimodal hit returned by `babelea query-media`.
#[derive(Clone, Debug)]
pub struct QueryMediaHit {
    /// Fact dense ID inside the `.bpack` shard.
    pub dense_id: u32,
    /// Fact 64-bit `FactId`.
    pub fact_id: FactId,
    /// Retrieval score (WAND score or `1.0` for exact `.bfmi` subsequence match).
    pub score: f64,
    /// Total tokens in the matched fact's `TokenBlock`.
    pub token_count: usize,
    /// Optional 64-bit `.bsrc` byte span `(start, end)` attached to the fact.
    pub bsrc_span: Option<(usize, usize)>,
    /// Decoded indexed `.bsrc` media anchor indices present in the fact.
    pub media_anchors: Vec<u32>,
}

/// Summary of `.bproof` Merkle integrity verification run during `query-media --verify-proof`.
#[derive(Clone, Debug)]
pub struct QueryMediaProofSummary {
    /// Whether the `.bproof` certificate verified cleanly.
    pub valid: bool,
    /// Number of verified spans in the certificate.
    pub verified_spans: usize,
    /// Hex-encoded 32-byte `.bsrc` Merkle root.
    pub merkle_root: String,
    /// Verification wall time in microseconds.
    pub elapsed_us: f64,
}

/// Structured output of `babelea query-media`.
#[derive(Clone, Debug)]
pub struct QueryMediaReport {
    /// Query media file path.
    pub query_path: String,
    /// Queried `.bpack` shard path.
    pub pack_path: String,
    /// Resolved media modality of the query.
    pub modality: MediaModality,
    /// Search mode executed (`wand` or `bfmi`).
    pub mode: QueryMediaMode,
    /// Number of encoded query tokens.
    pub query_token_count: usize,
    /// Ranked hits returned by the query.
    pub hits: Vec<QueryMediaHit>,
    /// Optional `.bproof` verification summary when `--verify-proof` was requested.
    pub proof: Option<QueryMediaProofSummary>,
}

impl QueryMediaReport {
    /// Serialize the report to a [`JsonVal`] object.
    pub fn to_json(&self) -> JsonVal {
        let mut m = BTreeMap::new();
        m.insert("query".to_string(), JsonVal::Str(self.query_path.clone()));
        m.insert("pack".to_string(), JsonVal::Str(self.pack_path.clone()));
        m.insert(
            "modality".to_string(),
            JsonVal::Str(self.modality.as_str().to_string()),
        );
        m.insert(
            "mode".to_string(),
            JsonVal::Str(self.mode.as_str().to_string()),
        );
        m.insert(
            "query_token_count".to_string(),
            JsonVal::UInt(self.query_token_count as u64),
        );
        m.insert(
            "hit_count".to_string(),
            JsonVal::UInt(self.hits.len() as u64),
        );

        let hits_arr: Vec<JsonVal> = self
            .hits
            .iter()
            .map(|h| {
                let mut hm = BTreeMap::new();
                hm.insert("dense_id".to_string(), JsonVal::UInt(h.dense_id as u64));
                hm.insert("fact_id".to_string(), JsonVal::UInt(h.fact_id));
                hm.insert("score".to_string(), JsonVal::Num(h.score));
                hm.insert(
                    "token_count".to_string(),
                    JsonVal::UInt(h.token_count as u64),
                );
                hm.insert(
                    "bsrc_span".to_string(),
                    match h.bsrc_span {
                        Some((s, e)) => {
                            JsonVal::Arr(vec![JsonVal::UInt(s as u64), JsonVal::UInt(e as u64)])
                        }
                        None => JsonVal::Null,
                    },
                );
                hm.insert(
                    "media_anchors".to_string(),
                    JsonVal::Arr(
                        h.media_anchors
                            .iter()
                            .map(|&idx| JsonVal::UInt(idx as u64))
                            .collect(),
                    ),
                );
                JsonVal::Obj(hm)
            })
            .collect();
        m.insert("hits".to_string(), JsonVal::Arr(hits_arr));

        match &self.proof {
            Some(p) => {
                m.insert("proof_verified".to_string(), JsonVal::Bool(p.valid));
                m.insert(
                    "proof_verified_spans".to_string(),
                    JsonVal::UInt(p.verified_spans as u64),
                );
                m.insert(
                    "proof_merkle_root".to_string(),
                    JsonVal::Str(p.merkle_root.clone()),
                );
                m.insert("proof_elapsed_us".to_string(), JsonVal::Num(p.elapsed_us));
            }
            None => {
                m.insert("proof_verified".to_string(), JsonVal::Null);
            }
        }
        JsonVal::Obj(m)
    }

    /// Format a concise human-readable summary.
    pub fn format_human(&self) -> String {
        let mut lines = Vec::new();
        lines.push(format!(
            "query-media {} against {} (mode={} modality={} query_tokens={} hits={})",
            self.query_path,
            self.pack_path,
            self.mode.as_str(),
            self.modality.as_str(),
            self.query_token_count,
            self.hits.len(),
        ));
        for (rank, h) in self.hits.iter().enumerate() {
            let span_str = match h.bsrc_span {
                Some((s, e)) => format!(" bsrc_span={s}..{e}"),
                None => String::new(),
            };
            lines.push(format!(
                "  #{}: dense_id={} fact_id={} score={:.4} tokens={}{span_str}",
                rank + 1,
                h.dense_id,
                h.fact_id,
                h.score,
                h.token_count,
            ));
        }
        if let Some(p) = &self.proof {
            lines.push(format!(
                "proof_verified: {} (spans={} merkle_root={} elapsed_us={:.2})",
                p.valid, p.verified_spans, p.merkle_root, p.elapsed_us
            ));
        }
        lines.join("\n")
    }
}

fn expand_tilde(raw: &str) -> PathBuf {
    if raw == "~" {
        if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            return PathBuf::from(home);
        }
    } else if let Some(rest) = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\")) {
        if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(raw)
}

fn require_flag_val<'a>(args: &'a [String], i: usize, flag: &str) -> Result<&'a str, CliMediaError> {
    let Some(val) = args.get(i + 1) else {
        return Err(CliMediaError::Usage(format!(
            "missing value for flag '{flag}'"
        )));
    };
    if val.is_empty() || val.starts_with('-') {
        return Err(CliMediaError::Usage(format!(
            "invalid value '{val}' for flag '{flag}'"
        )));
    }
    Ok(val.as_str())
}

fn parse_positive_usize(raw: &str, flag: &str) -> Result<usize, CliMediaError> {
    let v = raw
        .parse::<usize>()
        .map_err(|_| CliMediaError::Usage(format!("invalid integer '{raw}' for {flag}")))?;
    if v == 0 {
        return Err(CliMediaError::Usage(format!(
            "{flag} must be greater than 0"
        )));
    }
    Ok(v)
}

/// Parse CLI arguments following the `"ingest-media"` subcommand token.
pub fn parse_ingest_media_args(args: &[String]) -> Result<IngestMediaArgs, CliMediaError> {
    if args.is_empty() {
        return Err(CliMediaError::Usage(INGEST_MEDIA_USAGE.to_string()));
    }
    let first = &args[0];
    if first.is_empty() || first.starts_with('-') {
        return Err(CliMediaError::Usage(format!(
            "expected positional <file>, got '{first}'\n{INGEST_MEDIA_USAGE}"
        )));
    }
    let input_path = expand_tilde(first);
    let mut pack_path: Option<PathBuf> = None;
    let mut caption: Option<String> = None;
    let mut modality = MediaModality::Auto;
    let mut width: Option<usize> = None;
    let mut height: Option<usize> = None;
    let mut store_raw_bsrc = false;
    let mut as_json = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--pack" => {
                let v = require_flag_val(args, i, "--pack")?;
                pack_path = Some(expand_tilde(v));
                i += 2;
            }
            "--caption" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(CliMediaError::Usage(
                        "missing value for flag '--caption'".to_string(),
                    ));
                };
                if val.starts_with('-') {
                    return Err(CliMediaError::Usage(format!(
                        "invalid value '{val}' for flag '--caption' (use --caption={val} for captions starting with '-')"
                    )));
                }
                caption = Some(val.clone());
                i += 2;
            }
            arg if arg.starts_with("--caption=") => {
                let val = &arg["--caption=".len()..];
                caption = Some(val.to_string());
                i += 1;
            }
            "--modality" => {
                let v = require_flag_val(args, i, "--modality")?;
                modality = MediaModality::parse(v)?;
                i += 2;
            }
            "--width" => {
                let v = require_flag_val(args, i, "--width")?;
                width = Some(parse_positive_usize(v, "--width")?);
                i += 2;
            }
            "--height" => {
                let v = require_flag_val(args, i, "--height")?;
                height = Some(parse_positive_usize(v, "--height")?);
                i += 2;
            }
            "--store-raw-bsrc" => {
                store_raw_bsrc = true;
                i += 1;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            unknown => {
                return Err(CliMediaError::Usage(format!(
                    "unknown flag '{unknown}'\n{INGEST_MEDIA_USAGE}"
                )));
            }
        }
    }

    let Some(pack_path) = pack_path else {
        return Err(CliMediaError::Usage(format!(
            "missing required flag --pack <out.bpack>\n{INGEST_MEDIA_USAGE}"
        )));
    };

    Ok(IngestMediaArgs {
        input_path,
        pack_path,
        caption,
        modality,
        width,
        height,
        store_raw_bsrc,
        as_json,
    })
}

/// Parse CLI arguments following the `"query-media"` subcommand token.
pub fn parse_query_media_args(args: &[String]) -> Result<QueryMediaArgs, CliMediaError> {
    if args.is_empty() {
        return Err(CliMediaError::Usage(QUERY_MEDIA_USAGE.to_string()));
    }
    let first = &args[0];
    if first.is_empty() || first.starts_with('-') {
        return Err(CliMediaError::Usage(format!(
            "expected positional <query_file>, got '{first}'\n{QUERY_MEDIA_USAGE}"
        )));
    }
    let query_path = expand_tilde(first);
    let mut pack_path: Option<PathBuf> = None;
    let mut modality = MediaModality::Auto;
    let mut width: Option<usize> = None;
    let mut height: Option<usize> = None;
    let mut top_k = DEFAULT_QUERY_TOP_K;
    let mut mode = QueryMediaMode::Wand;
    let mut verify_proof = false;
    let mut as_json = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--pack" => {
                let v = require_flag_val(args, i, "--pack")?;
                pack_path = Some(expand_tilde(v));
                i += 2;
            }
            "--modality" => {
                let v = require_flag_val(args, i, "--modality")?;
                modality = MediaModality::parse(v)?;
                i += 2;
            }
            "--width" => {
                let v = require_flag_val(args, i, "--width")?;
                width = Some(parse_positive_usize(v, "--width")?);
                i += 2;
            }
            "--height" => {
                let v = require_flag_val(args, i, "--height")?;
                height = Some(parse_positive_usize(v, "--height")?);
                i += 2;
            }
            "--top-k" => {
                let v = require_flag_val(args, i, "--top-k")?;
                top_k = parse_positive_usize(v, "--top-k")?;
                i += 2;
            }
            "--mode" => {
                let v = require_flag_val(args, i, "--mode")?;
                mode = QueryMediaMode::parse(v)?;
                i += 2;
            }
            "--verify-proof" => {
                verify_proof = true;
                i += 1;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            unknown => {
                return Err(CliMediaError::Usage(format!(
                    "unknown flag '{unknown}'\n{QUERY_MEDIA_USAGE}"
                )));
            }
        }
    }

    let Some(pack_path) = pack_path else {
        return Err(CliMediaError::Usage(format!(
            "missing required flag --pack <in.bpack>\n{QUERY_MEDIA_USAGE}"
        )));
    };

    Ok(QueryMediaArgs {
        query_path,
        pack_path,
        modality,
        width,
        height,
        top_k,
        mode,
        verify_proof,
        as_json,
    })
}

/// Exact integer square root `floor(sqrt(n))` using pure integer arithmetic.
fn isqrt_usize(n: usize) -> usize {
    if n < 2 {
        return n;
    }
    let mut x = n;
    let mut y = x.div_ceil(2);
    while y < x {
        x = y;
        y = (x + n / x) / 2;
    }
    x
}

fn parse_vq_token_id(tok_str: &str) -> Result<TokenId, CliMediaError> {
    let parsed: u32 = if let Some(hex) = tok_str
        .strip_prefix("0x")
        .or_else(|| tok_str.strip_prefix("0X"))
    {
        u32::from_str_radix(hex, 16)
            .map_err(|_| CliMediaError::InvalidInput(format!("invalid hex VQ token '{tok_str}'")))?
    } else {
        tok_str.parse::<u32>().map_err(|_| {
            CliMediaError::InvalidInput(format!("invalid integer VQ token '{tok_str}'"))
        })?
    };

    if parsed <= u16::MAX as u32 {
        pack_external_vq(0, parsed as u16).ok_or_else(|| {
            CliMediaError::InvalidInput(format!("VQ token {parsed} out of range"))
        })
    } else if (MULTIMODAL_PLANE_START..=EXTERNAL_VQ_END).contains(&parsed) {
        Ok(parsed)
    } else {
        Err(CliMediaError::InvalidInput(format!(
            "VQ token {parsed} (0x{parsed:06X}) is outside valid codebook (0..=65535) and multimodal content range (0x100000..=0xEFFFFF)"
        )))
    }
}

fn parse_vq_tokens_text(text: &str) -> Result<Vec<TokenId>, CliMediaError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(CliMediaError::InvalidInput(
            "VQ token input is empty".to_string(),
        ));
    }
    let body = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);

    let mut out = Vec::new();
    out.push(EXT_VQ_START);
    for piece in body.split(|c: char| c.is_ascii_whitespace() || c == ',') {
        let p = piece.trim();
        if p.is_empty() {
            continue;
        }
        out.push(parse_vq_token_id(p)?);
    }
    if out.len() == 1 {
        return Err(CliMediaError::InvalidInput(
            "VQ token input contained no token IDs".to_string(),
        ));
    }
    out.push(EXT_VQ_END);
    Ok(out)
}

/// RIFF/WAVE `WAVE_FORMAT_EXTENSIBLE` format tag (`0xFFFE`).
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
/// `KSDATAFORMAT_SUBTYPE_PCM` GUID (`00000001-0000-0010-8000-00aa00389b71`).
const KSDATAFORMAT_SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
/// `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT` GUID (`00000003-0000-0010-8000-00aa00389b71`).
const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Parsed RIFF/WAVE `fmt ` chunk metadata.
#[derive(Clone, Copy, Debug)]
struct WavFmt {
    audio_format: u16,
    num_channels: u16,
    block_align: u16,
    bits_per_sample: u16,
}

/// Parse a RIFF/WAVE container (validating `fmt ` and `data` chunks and declared byte lengths)
/// and convert 8/16/24-bit PCM or 32-bit IEEE float frames to mono `i16` samples.
fn decode_wav_to_mono_i16(bytes: &[u8]) -> Result<Vec<i16>, CliMediaError> {
    let mut fmt: Option<WavFmt> = None;
    let mut data_slice: Option<&[u8]> = None;

    let mut off = 12usize;
    while off < bytes.len() {
        if off + 8 > bytes.len() {
            return Err(CliMediaError::InvalidInput(format!(
                "truncated RIFF/WAVE chunk header at byte offset {off}"
            )));
        }
        let chunk_id = &bytes[off..off + 4];
        let chunk_len = u32::from_le_bytes([
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ]) as usize;
        let data_start = off + 8;
        let data_end = data_start.checked_add(chunk_len).ok_or_else(|| {
            CliMediaError::InvalidInput("RIFF/WAVE chunk length overflow".to_string())
        })?;
        if data_end > bytes.len() {
            return Err(CliMediaError::InvalidInput(format!(
                "truncated RIFF/WAVE chunk: declared {chunk_len} bytes, only {} bytes remaining",
                bytes.len() - data_start
            )));
        }
        let chunk_data = &bytes[data_start..data_end];
        if chunk_id == b"fmt " {
            if chunk_len < 16 {
                return Err(CliMediaError::InvalidInput(format!(
                    "RIFF/WAVE 'fmt ' chunk too short ({chunk_len} bytes, expected >= 16)"
                )));
            }
            let audio_format = u16::from_le_bytes([chunk_data[0], chunk_data[1]]);
            let num_channels = u16::from_le_bytes([chunk_data[2], chunk_data[3]]);
            let sample_rate = u32::from_le_bytes([
                chunk_data[4],
                chunk_data[5],
                chunk_data[6],
                chunk_data[7],
            ]);
            let byte_rate = u32::from_le_bytes([
                chunk_data[8],
                chunk_data[9],
                chunk_data[10],
                chunk_data[11],
            ]);
            let block_align = u16::from_le_bytes([chunk_data[12], chunk_data[13]]);
            let bits_per_sample = u16::from_le_bytes([chunk_data[14], chunk_data[15]]);

            if num_channels == 0 {
                return Err(CliMediaError::InvalidInput(
                    "RIFF/WAVE 'fmt ' chunk has 0 channels".to_string(),
                ));
            }
            if sample_rate == 0 {
                return Err(CliMediaError::InvalidInput(
                    "RIFF/WAVE 'fmt ' chunk has 0 sample rate".to_string(),
                ));
            }
            let effective_format = if audio_format == WAVE_FORMAT_EXTENSIBLE {
                if chunk_len < 40 {
                    return Err(CliMediaError::InvalidInput(format!(
                        "RIFF/WAVE WAVE_FORMAT_EXTENSIBLE 'fmt ' chunk too short ({chunk_len} bytes, expected >= 40)"
                    )));
                }
                let cb_size = u16::from_le_bytes([chunk_data[16], chunk_data[17]]);
                if cb_size < 22 {
                    return Err(CliMediaError::InvalidInput(format!(
                        "RIFF/WAVE WAVE_FORMAT_EXTENSIBLE cbSize too small ({cb_size}, expected >= 22)"
                    )));
                }
                let valid_bits_per_sample = u16::from_le_bytes([chunk_data[18], chunk_data[19]]);
                if valid_bits_per_sample == 0 || valid_bits_per_sample > bits_per_sample {
                    return Err(CliMediaError::InvalidInput(format!(
                        "RIFF/WAVE WAVE_FORMAT_EXTENSIBLE valid_bits_per_sample ({valid_bits_per_sample}) must be in 1..={bits_per_sample}"
                    )));
                }
                let subformat = &chunk_data[24..40];
                if subformat == KSDATAFORMAT_SUBTYPE_PCM {
                    1u16
                } else if subformat == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT {
                    3u16
                } else {
                    return Err(CliMediaError::InvalidInput(
                        "unsupported RIFF/WAVE WAVE_FORMAT_EXTENSIBLE SubFormat GUID (supported: PCM and IEEE float)".to_string(),
                    ));
                }
            } else {
                audio_format
            };
            let supported = (effective_format == 1 && matches!(bits_per_sample, 8 | 16 | 24 | 32))
                || (effective_format == 3 && bits_per_sample == 32);
            if !supported {
                return Err(CliMediaError::InvalidInput(format!(
                    "unsupported RIFF/WAVE format: audio_format={audio_format}, bits_per_sample={bits_per_sample} (supported: 8/16/24-bit PCM and 32-bit IEEE float)"
                )));
            }
            let bytes_per_sample = (bits_per_sample / 8) as usize;
            let expected_block_align = (num_channels as usize)
                .checked_mul(bytes_per_sample)
                .ok_or_else(|| {
                    CliMediaError::InvalidInput("RIFF/WAVE block_align overflow".to_string())
                })?;
            if block_align as usize != expected_block_align {
                return Err(CliMediaError::InvalidInput(format!(
                    "RIFF/WAVE block_align ({block_align}) does not match channels*bytes_per_sample ({expected_block_align})"
                )));
            }
            let expected_byte_rate = (sample_rate as u64) * (block_align as u64);
            if byte_rate as u64 != expected_byte_rate {
                return Err(CliMediaError::InvalidInput(format!(
                    "RIFF/WAVE byte_rate ({byte_rate}) does not match sample_rate*block_align ({expected_byte_rate})"
                )));
            }
            fmt = Some(WavFmt {
                audio_format: effective_format,
                num_channels,
                block_align,
                bits_per_sample,
            });
        } else if chunk_id == b"data" {
            data_slice = Some(chunk_data);
        }

        let pad = chunk_len & 1;
        off = data_end.saturating_add(pad);
        if off > bytes.len() {
            break;
        }
    }

    let Some(fmt) = fmt else {
        return Err(CliMediaError::InvalidInput(
            "RIFF/WAVE file missing 'fmt ' chunk".to_string(),
        ));
    };
    let Some(data) = data_slice else {
        return Err(CliMediaError::InvalidInput(
            "RIFF/WAVE file missing 'data' chunk".to_string(),
        ));
    };
    let frame_bytes = fmt.block_align as usize;
    if data.is_empty() || data.len() % frame_bytes != 0 {
        return Err(CliMediaError::InvalidInput(format!(
            "RIFF/WAVE 'data' chunk ({} bytes) must be a non-empty multiple of block_align ({frame_bytes})",
            data.len()
        )));
    }

    let bps = (fmt.bits_per_sample / 8) as usize;
    let channels = fmt.num_channels as usize;
    let num_frames = data.len() / frame_bytes;
    let mut samples = Vec::with_capacity(num_frames);

    for frame in data.chunks_exact(frame_bytes) {
        let mut acc: i64 = 0;
        for ch in 0..channels {
            let s_bytes = &frame[ch * bps..(ch + 1) * bps];
            let s_i32: i32 = match (fmt.audio_format, fmt.bits_per_sample) {
                (1, 8) => ((s_bytes[0] as i32) - 128) << 8,
                (1, 16) => i16::from_le_bytes([s_bytes[0], s_bytes[1]]) as i32,
                (1, 24) => i16::from_le_bytes([s_bytes[1], s_bytes[2]]) as i32,
                (1, 32) => i16::from_le_bytes([s_bytes[2], s_bytes[3]]) as i32,
                (3, 32) => {
                    let f = f32::from_le_bytes([s_bytes[0], s_bytes[1], s_bytes[2], s_bytes[3]]);
                    if !f.is_finite() {
                        return Err(CliMediaError::InvalidInput(
                            "RIFF/WAVE 32-bit IEEE float sample is non-finite".to_string(),
                        ));
                    }
                    let clamped = f.clamp(-1.0, 1.0);
                    if clamped <= -1.0 {
                        i16::MIN as i32
                    } else {
                        (clamped * 32767.0).round() as i32
                    }
                }
                _ => unreachable!("validated above"),
            };
            acc += s_i32 as i64;
        }
        let mono = (acc / (channels as i64)).clamp(i16::MIN as i64, i16::MAX as i64) as i16;
        samples.push(mono);
    }

    Ok(samples)
}

/// Decode either a RIFF/WAVE container or raw headerless little-endian `s16le` PCM into mono `i16` samples.
fn decode_pcm_samples(bytes: &[u8]) -> Result<Vec<i16>, CliMediaError> {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return decode_wav_to_mono_i16(bytes);
    }
    if bytes.len() < 2 || bytes.len() % 2 != 0 {
        return Err(CliMediaError::InvalidInput(format!(
            "raw s16le PCM payload must be a non-empty even byte count, got {} bytes",
            bytes.len()
        )));
    }
    let mut samples = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        samples.push(i16::from_le_bytes([chunk[0], chunk[1]]));
    }
    Ok(samples)
}

fn resolve_rgb_dimensions(
    byte_len: usize,
    width: Option<usize>,
    height: Option<usize>,
) -> Result<(usize, usize), CliMediaError> {
    if byte_len < 3 {
        return Err(CliMediaError::InvalidInput(format!(
            "raw RGB24 payload too short ({byte_len} bytes)"
        )));
    }
    match (width, height) {
        (Some(w), Some(h)) => {
            let required = w
                .checked_mul(h)
                .and_then(|n| n.checked_mul(3))
                .ok_or_else(|| {
                    CliMediaError::InvalidInput("RGB24 dimensions overflow usize".to_string())
                })?;
            if byte_len != required {
                return Err(CliMediaError::InvalidInput(format!(
                    "raw RGB24 payload ({byte_len} bytes) does not match {w}x{h}x3 ({required} bytes)"
                )));
            }
            Ok((w, h))
        }
        (Some(w), None) => {
            let row_bytes = w.checked_mul(3).ok_or_else(|| {
                CliMediaError::InvalidInput("RGB24 width overflow".to_string())
            })?;
            if byte_len % row_bytes != 0 {
                return Err(CliMediaError::InvalidInput(format!(
                    "raw RGB24 payload ({byte_len} bytes) is not evenly divisible by width*3 ({row_bytes})"
                )));
            }
            Ok((w, byte_len / row_bytes))
        }
        (None, Some(h)) => {
            let col_bytes = h.checked_mul(3).ok_or_else(|| {
                CliMediaError::InvalidInput("RGB24 height overflow".to_string())
            })?;
            if byte_len % col_bytes != 0 {
                return Err(CliMediaError::InvalidInput(format!(
                    "raw RGB24 payload ({byte_len} bytes) is not evenly divisible by height*3 ({col_bytes})"
                )));
            }
            Ok((byte_len / col_bytes, h))
        }
        (None, None) => {
            if byte_len % 3 != 0 {
                return Err(CliMediaError::InvalidInput(format!(
                    "raw RGB24 payload ({byte_len} bytes) is not a multiple of 3 bytes"
                )));
            }
            let pixels = byte_len / 3;
            let side = isqrt_usize(pixels);
            if side > 0 && side * side == pixels {
                Ok((side, side))
            } else {
                Err(CliMediaError::InvalidInput(format!(
                    "cannot infer non-square RGB24 dimensions from {pixels} pixels; pass --width and --height"
                )))
            }
        }
    }
}

fn is_valid_vq_ndjson(text: &str, tok: &dyn Tokenizer) -> bool {
    let trimmed = text.trim_start();
    if !trimmed.starts_with('{') {
        return false;
    }
    parse_vq_ndjson_stream(text, tok).is_ok_and(|records| !records.is_empty())
}

fn detect_modality(
    raw_bytes: &[u8],
    path_hint: Option<&Path>,
    width: Option<usize>,
    height: Option<usize>,
    tok: &dyn Tokenizer,
) -> Result<MediaModality, CliMediaError> {
    if width.is_some() || height.is_some() {
        return Ok(MediaModality::ImageRgb);
    }
    if raw_bytes.len() >= PNG_SIGNATURE.len() && raw_bytes[..8] == PNG_SIGNATURE {
        return Ok(MediaModality::Png);
    }
    if raw_bytes.len() >= 12 && &raw_bytes[0..4] == b"RIFF" && &raw_bytes[8..12] == b"WAVE" {
        return Ok(MediaModality::AudioPcm);
    }
    if raw_bytes.len() >= 2 && &raw_bytes[0..2] == b"BM" {
        return Ok(MediaModality::Bmp);
    }
    if raw_bytes.len() >= 2 && (&raw_bytes[0..2] == b"P6" || &raw_bytes[0..2] == b"P5") {
        return Ok(MediaModality::Ppm);
    }
    if let Some(p) = path_hint {
        if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
            match ext.to_ascii_lowercase().as_str() {
                "png" => return Ok(MediaModality::Png),
                "bmp" => return Ok(MediaModality::Bmp),
                "ppm" | "pgm" | "pnm" => return Ok(MediaModality::Ppm),
                "ndjson" | "jsonl" => return Ok(MediaModality::VqNdjson),
                "rgb" | "rgb24" | "rawrgb" => return Ok(MediaModality::ImageRgb),
                "pcm" | "s16le" | "s16" | "wav" => return Ok(MediaModality::AudioPcm),
                "vq" | "vqt" | "tokens" | "txt" | "csv" | "json" => {
                    if let Ok(text) = std::str::from_utf8(raw_bytes) {
                        if is_valid_vq_ndjson(text, tok) {
                            return Ok(MediaModality::VqNdjson);
                        }
                    }
                    return Ok(MediaModality::VqTokens);
                }
                _ => {}
            }
        }
    }
    if let Ok(text) = std::str::from_utf8(raw_bytes) {
        if is_valid_vq_ndjson(text, tok) {
            return Ok(MediaModality::VqNdjson);
        }
        if parse_vq_tokens_text(text).is_ok() {
            return Ok(MediaModality::VqTokens);
        }
    }
    if raw_bytes.len() >= 2 && raw_bytes.len() % 2 == 0 {
        return Ok(MediaModality::AudioPcm);
    }
    if raw_bytes.len() >= 3 && raw_bytes.len() % 3 == 0 {
        return Ok(MediaModality::ImageRgb);
    }
    Err(CliMediaError::InvalidInput(
        "could not auto-detect media modality; specify --modality image-rgb|png|bmp|ppm|wav|audio-pcm|vq-tokens|vq-ndjson"
            .to_string(),
    ))
}

fn encode_media_bytes_with_tokenizer(
    raw_bytes: &[u8],
    path_hint: Option<&Path>,
    modality: MediaModality,
    width: Option<usize>,
    height: Option<usize>,
    tok: &dyn Tokenizer,
) -> Result<(MediaModality, Vec<TokenId>), CliMediaError> {
    if raw_bytes.is_empty() {
        return Err(CliMediaError::InvalidInput(
            "input media file is empty".to_string(),
        ));
    }
    let resolved = match modality {
        MediaModality::Auto => detect_modality(raw_bytes, path_hint, width, height, tok)?,
        explicit => explicit,
    };

    let tokens = match resolved {
        MediaModality::ImageRgb => {
            let (w, h) = resolve_rgb_dimensions(raw_bytes.len(), width, height)?;
            encode_rgb_image_patches(raw_bytes, w, h)
        }
        MediaModality::Png => png_to_visual_tokens(raw_bytes)
            .map_err(|e| CliMediaError::InvalidInput(format!("PNG decode failed: {e}")))?,
        MediaModality::Bmp => {
            if raw_bytes.len() < 2 || &raw_bytes[0..2] != b"BM" {
                return Err(CliMediaError::InvalidInput(
                    "BMP input must start with 'BM' magic bytes".to_string(),
                ));
            }
            raster_to_visual_tokens(raw_bytes)
                .map_err(|e| CliMediaError::InvalidInput(format!("BMP decode failed: {e}")))?
        }
        MediaModality::Ppm => {
            if raw_bytes.len() < 2 || (&raw_bytes[0..2] != b"P6" && &raw_bytes[0..2] != b"P5") {
                return Err(CliMediaError::InvalidInput(
                    "PPM/PGM input must start with 'P6' or 'P5' magic bytes".to_string(),
                ));
            }
            raster_to_visual_tokens(raw_bytes)
                .map_err(|e| CliMediaError::InvalidInput(format!("PPM/PGM decode failed: {e}")))?
        }
        MediaModality::Wav => {
            if raw_bytes.len() < 12 || &raw_bytes[0..4] != b"RIFF" || &raw_bytes[8..12] != b"WAVE" {
                return Err(CliMediaError::InvalidInput(
                    "WAV input must start with RIFF...WAVE header".to_string(),
                ));
            }
            let samples = decode_wav_to_mono_i16(raw_bytes)?;
            encode_pcm_stream(&samples, DEFAULT_PCM_FRAME_LEN, DEFAULT_PCM_HOP_LEN)
        }
        MediaModality::AudioPcm => {
            let samples = decode_pcm_samples(raw_bytes)?;
            encode_pcm_stream(&samples, DEFAULT_PCM_FRAME_LEN, DEFAULT_PCM_HOP_LEN)
        }
        MediaModality::VqTokens => {
            let text = std::str::from_utf8(raw_bytes).map_err(|_| {
                CliMediaError::InvalidInput("vq-tokens input must be valid UTF-8 text".to_string())
            })?;
            parse_vq_tokens_text(text)?
        }
        MediaModality::VqNdjson => {
            let text = std::str::from_utf8(raw_bytes).map_err(|_| {
                CliMediaError::InvalidInput("vq-ndjson input must be valid UTF-8 text".to_string())
            })?;
            let records = parse_vq_ndjson_stream(text, tok).map_err(|e| {
                CliMediaError::InvalidInput(format!("VQ NDJSON parse failed: {e}"))
            })?;
            if records.is_empty() {
                return Err(CliMediaError::InvalidInput(
                    "vq-ndjson input contained no records".to_string(),
                ));
            }
            let mut combined = Vec::new();
            for rec in records {
                combined.extend_from_slice(&rec.block.tokens);
            }
            combined
        }
        MediaModality::Auto => unreachable!("Auto resolved above"),
    };

    Ok((resolved, tokens))
}

/// Encode raw media bytes into Phase 16 `u24` multimodal tokens.
pub fn encode_media_bytes(
    raw_bytes: &[u8],
    path_hint: Option<&Path>,
    modality: MediaModality,
    width: Option<usize>,
    height: Option<usize>,
) -> Result<(MediaModality, Vec<TokenId>), CliMediaError> {
    let tok = O200kTokenizer::new();
    encode_media_bytes_with_tokenizer(raw_bytes, path_hint, modality, width, height, &tok)
}

fn current_day() -> Day {
    (SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
        / 86_400) as Day
}

/// Default `.bsrc` sidecar path for a `.bpack` file.
pub fn sidecar_bsrc_path(pack_path: &Path) -> PathBuf {
    pack_path.with_extension("bsrc")
}

/// Default `.bproof` sidecar path for a `.bpack` file.
pub fn sidecar_bproof_path(pack_path: &Path) -> PathBuf {
    pack_path.with_extension("bproof")
}

fn locate_sidecar(pack_path: &Path, ext: &str) -> Option<PathBuf> {
    let cand1 = pack_path.with_extension(ext);
    if cand1.is_file() {
        return Some(cand1);
    }
    let cand2 = PathBuf::from(format!("{}.{ext}", pack_path.display()));
    if cand2.is_file() {
        return Some(cand2);
    }
    None
}

/// Resolve a path for collision detection, canonicalizing existing targets (following symlinks)
/// or canonicalizing the nearest existing ancestor directory when the output file does not exist yet.
fn resolve_path_for_collision_check(path: &Path) -> Result<PathBuf, CliMediaError> {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return Ok(canon);
    }
    // Handle a dangling symlink by resolving its link target relative to its parent directory.
    if let Ok(link_target) = std::fs::read_link(path) {
        let resolved_target = if link_target.is_absolute() {
            link_target
        } else if let Some(parent) = path.parent() {
            parent.join(link_target)
        } else {
            link_target
        };
        if let Ok(canon) = std::fs::canonicalize(&resolved_target) {
            return Ok(canon);
        }
        return resolve_nonexistent_path(&resolved_target);
    }
    resolve_nonexistent_path(path)
}

fn resolve_nonexistent_path(path: &Path) -> Result<PathBuf, CliMediaError> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| CliMediaError::Io(format!("cannot determine current directory: {e}")))?
            .join(path)
    };
    let mut suffix: Vec<std::ffi::OsString> = Vec::new();
    let mut cursor: &Path = abs.as_path();
    loop {
        if let Ok(canon_base) = std::fs::canonicalize(cursor) {
            let mut resolved = canon_base;
            for comp in suffix.into_iter().rev() {
                resolved.push(comp);
            }
            return Ok(resolved);
        }
        match (cursor.file_name(), cursor.parent()) {
            (Some(name), Some(parent)) => {
                suffix.push(name.to_os_string());
                cursor = parent;
            }
            _ => return Ok(abs),
        }
    }
}

/// Ensure no planned output path (`.bpack`, `.bsrc`, `.bproof`, `.bfmi`) collides with the input
/// media file or with another planned output path.
fn validate_ingest_output_paths(
    input_path: &Path,
    outputs: &[(&str, PathBuf)],
) -> Result<(), CliMediaError> {
    let resolved_input = resolve_path_for_collision_check(input_path)?;
    let mut seen: Vec<(&str, PathBuf)> = Vec::with_capacity(outputs.len());
    for (label, out_path) in outputs {
        let resolved_out = resolve_path_for_collision_check(out_path)?;
        if resolved_out == resolved_input {
            return Err(CliMediaError::InvalidInput(format!(
                "refusing to overwrite input media '{}': {label} output path '{}' resolves to the same file",
                input_path.display(),
                out_path.display()
            )));
        }
        for (prev_label, prev_resolved) in &seen {
            if &resolved_out == prev_resolved {
                return Err(CliMediaError::InvalidInput(format!(
                    "output path collision between {prev_label} and {label} ('{}')",
                    out_path.display()
                )));
            }
        }
        seen.push((label, resolved_out));
    }
    Ok(())
}

/// Execute `babelea ingest-media` and return a structured [`IngestMediaReport`].
pub fn run_ingest_media<T: Tokenizer>(
    tok: &T,
    args: &IngestMediaArgs,
) -> Result<IngestMediaReport, CliMediaError> {
    let raw_bytes = std::fs::read(&args.input_path).map_err(|e| {
        CliMediaError::Io(format!(
            "cannot read input media '{}': {e}",
            args.input_path.display()
        ))
    })?;

    let will_emit_bproof =
        args.store_raw_bsrc && !raw_bytes.is_empty() && raw_bytes.len() <= u16::MAX as usize;
    let mut planned_outputs: Vec<(&str, PathBuf)> = vec![(".bpack", args.pack_path.clone())];
    if args.store_raw_bsrc {
        planned_outputs.push((".bsrc", sidecar_bsrc_path(&args.pack_path)));
    }
    if will_emit_bproof {
        planned_outputs.push((".bproof", sidecar_bproof_path(&args.pack_path)));
    }
    validate_ingest_output_paths(&args.input_path, &planned_outputs)?;

    let (resolved_modality, media_tokens) = encode_media_bytes_with_tokenizer(
        &raw_bytes,
        Some(&args.input_path),
        args.modality,
        args.width,
        args.height,
        tok,
    )?;

    let mut tokens: Vec<TokenId> = Vec::new();
    let caption_token_count = if let Some(cap) = &args.caption {
        if !cap.trim().is_empty() {
            let cap_toks = tok.encode_text(cap);
            let n = cap_toks.len();
            tokens.extend_from_slice(&cap_toks);
            n
        } else {
            0
        }
    } else {
        0
    };

    tokens.extend_from_slice(&media_tokens);
    let mut media_token_count = media_tokens.len();

    let (span, bsrc_path_opt, bsrc_bytes_opt) = if args.store_raw_bsrc {
        let bsrc_p = sidecar_bsrc_path(&args.pack_path);
        let written = BsrcStore::write_media(&bsrc_p, &raw_bytes).map_err(|e| {
            CliMediaError::Io(format!(
                "cannot write .bsrc sidecar '{}': {e}",
                bsrc_p.display()
            ))
        })?;
        tokens.push(BSRC_MEDIA_REF);
        if let Some(anchor) = encode_bsrc_media_anchor(0) {
            tokens.push(anchor);
            media_token_count += 2;
        } else {
            media_token_count += 1;
        }
        (
            (0usize, raw_bytes.len()),
            Some(bsrc_p),
            Some(written),
        )
    } else {
        ((0usize, 0usize), None, None)
    };

    let block = TokenBlock {
        tokens: tokens.clone(),
    };
    let fact_id = fact_id_for(&block);
    let recorded_at = current_day();
    let title = args
        .input_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned());

    let fact = Fact {
        id: fact_id,
        surface_tokens: tokens,
        block,
        entities: Vec::new(),
        kind: FactKind::Event,
        valid_from: None,
        valid_to: None,
        validity_explicit: false,
        recorded_at,
        supersedes: None,
        superseded_by: None,
        subject: None,
        predicate: None,
        source: SourceRef {
            pack: format!("media:{}", resolved_modality.as_str()),
            span,
            title,
        },
        folded_tokens: Vec::new(),
        predicate_token_seqs: Vec::new(),
        predicate_ids: Vec::new(),
        relation: None,
        extra_relations: Vec::new(),
        typed_edges: Vec::new(),
        derived_from: Vec::new(),
        word_hashes: Vec::new(),
        derivation_depth: 0,
    };

    let token_count = fact.block.tokens.len();
    let mut store = Store::new();
    let mut index = Index::new();
    index.add(&fact);
    store.insert(fact);

    let pack_bytes = write_bpack(&args.pack_path, &store, &index, tok, &BuildOptions::default())
        .map_err(|e| {
            CliMediaError::Io(format!(
                "cannot write .bpack '{}': {e}",
                args.pack_path.display()
            ))
        })?;

    let opened = Bpack::open(&args.pack_path).map_err(|e| {
        CliMediaError::Io(format!(
            "cannot verify written .bpack '{}': {e}",
            args.pack_path.display()
        ))
    })?;
    let is_u24_arena = opened.is_u24_arena();

    // When raw bytes are stored in `.bsrc` and fit in a 16-bit Bproof span, also emit
    // a `.bproof` Merkle certificate sidecar so `query-media --verify-proof` works E2E.
    let (bproof_path, bproof_merkle_root) =
        if args.store_raw_bsrc && !raw_bytes.is_empty() && raw_bytes.len() <= u16::MAX as usize {
            let tree = BsrcMerkleTree::build(&raw_bytes);
            let params = BproofIssueParams {
                manifest_gen: 0,
                as_of_day: recorded_at as i32,
                modality: resolved_modality.bproof_modality_byte(),
                min_trust_tier: TRUST_TIER_L2_VERIFIED,
                ..BproofIssueParams::default()
            };
            let span_input = BproofSpanInput {
                fact_id,
                byte_start: 0,
                byte_len: raw_bytes.len(),
                trust_tier: TRUST_TIER_L2_VERIFIED,
            };
            let cert = BproofCertificate::issue(&tree, params, &[span_input]).map_err(|e| {
                CliMediaError::ProofFailed(format!("failed to issue .bproof certificate: {e:?}"))
            })?;
            let bp_path = sidecar_bproof_path(&args.pack_path);
            write_atomic_bytes(&bp_path, &cert.to_bytes()).map_err(|e| {
                CliMediaError::Io(format!(
                    "cannot write .bproof sidecar '{}': {e}",
                    bp_path.display()
                ))
            })?;
            (
                Some(bp_path.display().to_string()),
                Some(hex_encode_32(&cert.header.bsrc_merkle_root)),
            )
        } else {
            (None, None)
        };

    Ok(IngestMediaReport {
        input_path: args.input_path.display().to_string(),
        pack_path: args.pack_path.display().to_string(),
        modality: resolved_modality,
        fact_id,
        token_count,
        media_token_count,
        caption_token_count,
        pack_bytes,
        is_u24_arena,
        bsrc_path: bsrc_path_opt.map(|p| p.display().to_string()),
        bsrc_bytes: bsrc_bytes_opt,
        bproof_path,
        bproof_merkle_root,
    })
}

fn verify_pack_bproof(
    pack_path: &Path,
    pack: &Bpack,
) -> Result<(QueryMediaProofSummary, BTreeSet<FactId>), CliMediaError> {
    let Some(proof_path) = locate_sidecar(pack_path, "bproof") else {
        return Err(CliMediaError::ProofFailed(format!(
            "cannot verify proof: no .bproof sidecar found alongside '{}'",
            pack_path.display()
        )));
    };
    let Some(bsrc_path) = locate_sidecar(pack_path, "bsrc") else {
        return Err(CliMediaError::ProofFailed(format!(
            "cannot verify proof: no .bsrc sidecar found alongside '{}'",
            pack_path.display()
        )));
    };

    let proof_bytes = std::fs::read(&proof_path).map_err(|e| {
        CliMediaError::ProofFailed(format!(
            "cannot read .bproof '{}': {e}",
            proof_path.display()
        ))
    })?;
    let cert = BproofCertificate::from_bytes(&proof_bytes).map_err(|e| {
        CliMediaError::ProofFailed(format!(
            "invalid .bproof certificate '{}': {e:?}",
            proof_path.display()
        ))
    })?;

    if cert.spans.is_empty() {
        return Err(CliMediaError::ProofFailed(
            "bproof certificate contains no provenance spans".to_string(),
        ));
    }

    let bsrc = BsrcStore::open(&bsrc_path).map_err(|e| {
        CliMediaError::ProofFailed(format!(
            "corrupt or unreadable .bsrc '{}': {e}",
            bsrc_path.display()
        ))
    })?;

    let mut revoked_fact_ids = Vec::new();
    let mut expected_fact_spans = Vec::new();
    let mut attested_fact_ids = BTreeSet::new();
    for sp in &cert.spans {
        let Some(dense_id) = pack.find_dense_id(sp.fact_id) else {
            revoked_fact_ids.push(sp.fact_id);
            continue;
        };
        if pack
            .fact_meta_v2(dense_id)
            .is_some_and(|m| m.is_superseded())
        {
            revoked_fact_ids.push(sp.fact_id);
            continue;
        }
        let Some((start, end)) = pack.fact_span(dense_id) else {
            return Err(CliMediaError::ProofFailed(format!(
                "bproof span verification failed: fact {} lacks a source provenance span in .bpack",
                sp.fact_id
            )));
        };
        let len = end.saturating_sub(start);
        let start_u32 = u32::try_from(start).map_err(|_| {
            CliMediaError::ProofFailed(format!(
                "bproof span start {start} for fact {} exceeds u32 range",
                sp.fact_id
            ))
        })?;
        let len_u16 = u16::try_from(len).map_err(|_| {
            CliMediaError::ProofFailed(format!(
                "bproof span length {len} for fact {} exceeds u16 range",
                sp.fact_id
            ))
        })?;
        expected_fact_spans.push((sp.fact_id, start_u32, len_u16));
        attested_fact_ids.insert(sp.fact_id);
    }
    if !revoked_fact_ids.is_empty() {
        expected_fact_spans.clear();
    }

    let ctx = BproofVerifyContext {
        revoked_fact_ids: &revoked_fact_ids,
        expected_fact_spans: &expected_fact_spans,
        full_source_audit: true,
        ..BproofVerifyContext::default()
    };
    let report = verify_bproof_offline(&cert, bsrc.raw_bytes(), &ctx);
    if !report.valid {
        return Err(CliMediaError::ProofFailed(format!(
            "bproof verification failed: {:?}",
            report.reject_reason
        )));
    }

    Ok((
        QueryMediaProofSummary {
            valid: true,
            verified_spans: report.verified_spans,
            merkle_root: hex_encode_32(&cert.header.bsrc_merkle_root),
            elapsed_us: report.elapsed_us(),
        },
        attested_fact_ids,
    ))
}

/// Execute `babelea query-media` and return a structured [`QueryMediaReport`].
pub fn run_query_media(args: &QueryMediaArgs) -> Result<QueryMediaReport, CliMediaError> {
    let raw_bytes = std::fs::read(&args.query_path).map_err(|e| {
        CliMediaError::Io(format!(
            "cannot read query media '{}': {e}",
            args.query_path.display()
        ))
    })?;
    let (resolved_modality, query_tokens) = encode_media_bytes(
        &raw_bytes,
        Some(&args.query_path),
        args.modality,
        args.width,
        args.height,
    )?;

    let pack = Bpack::open(&args.pack_path).map_err(|e| {
        CliMediaError::Io(format!(
            "cannot open .bpack '{}': {e}",
            args.pack_path.display()
        ))
    })?;

    let (proof, attested_fact_ids) = if args.verify_proof {
        let (summary, attested) = verify_pack_bproof(&args.pack_path, &pack)?;
        (Some(summary), Some(attested))
    } else {
        (None, None)
    };

    let hits: Vec<QueryMediaHit> = match args.mode {
        QueryMediaMode::Wand => {
            let plane_filter = match resolved_modality {
                MediaModality::ImageRgb
                | MediaModality::Png
                | MediaModality::Bmp
                | MediaModality::Ppm => Some(ModalityPlane::VisualSpatial),
                MediaModality::AudioPcm | MediaModality::Wav => Some(ModalityPlane::AudioRvq),
                MediaModality::VqTokens | MediaModality::VqNdjson | MediaModality::Auto => None,
            };
            let (raw_hits, _stats) = pack.search_cross_modal_wand(
                &query_tokens,
                plane_filter,
                None,
                None,
                args.top_k,
            );
            raw_hits
                .into_iter()
                .map(|h| {
                    let token_count = pack.fact_tokens(h.dense_id).len();
                    let bsrc_span = pack.fact_span(h.dense_id);
                    let media_anchors = pack
                        .fact_media_anchors(h.dense_id)
                        .into_iter()
                        .filter_map(|a| a.media_index)
                        .collect();
                    QueryMediaHit {
                        dense_id: h.dense_id,
                        fact_id: h.fact_id,
                        score: h.score,
                        token_count,
                        bsrc_span,
                        media_anchors,
                    }
                })
                .collect()
        }
        QueryMediaMode::Bfmi => {
            let bfmi_bytes = BfmiIndex::compile_from_bpack_u24_arena(&pack);
            let bfmi = BfmiIndex::from_bytes(bfmi_bytes).map_err(|e| {
                CliMediaError::InvalidInput(format!("failed to compile .bfmi u24 index: {e:?}"))
            })?;
            // Trim only outer start/end framing tokens (preserving internal structural
            // tokens like `IMG_ROW`) so both full-media and sub-clip queries match verbatim.
            let mut slice = query_tokens.as_slice();
            while let Some(&first) = slice.first() {
                if ModalityPlane::is_framing_or_anchor(first) || ModalityPlane::is_sentinel(first) {
                    slice = &slice[1..];
                } else {
                    break;
                }
            }
            while let Some(&last) = slice.last() {
                if ModalityPlane::is_framing_or_anchor(last) || ModalityPlane::is_sentinel(last) {
                    slice = &slice[..slice.len() - 1];
                } else {
                    break;
                }
            }
            let pattern = if slice.is_empty() {
                query_tokens.as_slice()
            } else {
                slice
            };
            let mut dense_ids = bfmi.locate_u24_subsequence(pattern, args.top_k);
            // For sliced PCM audio clips, `encode_pcm_stream` computes frame 0's 5-bit `onset_q`
            // without a preceding frame (`prev_log_energy_q = None`), whereas the same frame inside
            // a longer ingested stream used the previous frame's energy. Probe the remaining 31
            // boundary `onset_q` values ONLY for interior stream positions that have a preceding
            // acoustic frame (never stream frame 0 right after `AUDIO_START`, which must match
            // `onset_q` exactly).
            if dense_ids.len() < args.top_k
                && matches!(resolved_modality, MediaModality::AudioPcm | MediaModality::Wav)
                && !pattern.is_empty()
            {
                if let Some(fp0) = decode_acoustic_fingerprint(pattern[0]) {
                    let mut cand = pattern.to_vec();
                    let mut seen: BTreeSet<u32> = dense_ids.iter().copied().collect();
                    let max_scan = (pack.num_facts() as usize).max(args.top_k);
                    for onset_q in 0u8..=31 {
                        if onset_q == fp0.onset_q {
                            continue;
                        }
                        cand[0] = pack_acoustic_fingerprint(AcousticFingerprint { onset_q, ..fp0 });
                        for did in bfmi.locate_u24_subsequence(&cand, max_scan) {
                            if seen.contains(&did) {
                                continue;
                            }
                            let fact_toks = pack.fact_tokens(did);
                            let is_interior = fact_toks.len() > cand.len()
                                && fact_toks
                                    .windows(cand.len())
                                    .enumerate()
                                    .skip(1)
                                    .any(|(pos, win)| {
                                        win == cand.as_slice()
                                            && decode_acoustic_fingerprint(fact_toks[pos - 1])
                                                .is_some()
                                    });
                            if is_interior && seen.insert(did) {
                                dense_ids.push(did);
                                if dense_ids.len() >= args.top_k {
                                    break;
                                }
                            }
                        }
                        if dense_ids.len() >= args.top_k {
                            break;
                        }
                    }
                }
            }
            dense_ids
                .into_iter()
                .map(|dense_id| {
                    let fact_id = pack
                        .fact_meta_v2(dense_id)
                        .map(|m| m.fact_id_hash)
                        .unwrap_or(0);
                    let token_count = pack.fact_tokens(dense_id).len();
                    let bsrc_span = pack.fact_span(dense_id);
                    let media_anchors = pack
                        .fact_media_anchors(dense_id)
                        .into_iter()
                        .filter_map(|a| a.media_index)
                        .collect();
                    QueryMediaHit {
                        dense_id,
                        fact_id,
                        score: 1.0,
                        token_count,
                        bsrc_span,
                        media_anchors,
                    }
                })
                .collect()
        }
    };

    if let Some(attested) = &attested_fact_ids {
        for hit in &hits {
            if hit.bsrc_span.is_none() {
                return Err(CliMediaError::ProofFailed(format!(
                    "bproof verification failed: matched fact {} lacks a source provenance span in .bpack",
                    hit.fact_id
                )));
            }
            if !attested.contains(&hit.fact_id) {
                return Err(CliMediaError::ProofFailed(format!(
                    "bproof verification failed: matched fact {} is not attested by .bproof certificate",
                    hit.fact_id
                )));
            }
        }
    }

    Ok(QueryMediaReport {
        query_path: args.query_path.display().to_string(),
        pack_path: args.pack_path.display().to_string(),
        modality: resolved_modality,
        mode: args.mode,
        query_token_count: query_tokens.len(),
        hits,
        proof,
    })
}

/// Top-level CLI entrypoint for `babelea ingest-media`.
pub fn exec_ingest_media_cli<T: Tokenizer>(
    tok: &T,
    args: &[String],
) -> Result<String, CliMediaError> {
    let parsed = parse_ingest_media_args(args)?;
    let report = run_ingest_media(tok, &parsed)?;
    if parsed.as_json {
        Ok(report.to_json().to_json_string())
    } else {
        Ok(report.format_human())
    }
}

/// Top-level CLI entrypoint for `babelea query-media`.
pub fn exec_query_media_cli(args: &[String]) -> Result<String, CliMediaError> {
    let parsed = parse_query_media_args(args)?;
    let report = run_query_media(&parsed)?;
    if parsed.as_json {
        Ok(report.to_json().to_json_string())
    } else {
        Ok(report.format_human())
    }
}
