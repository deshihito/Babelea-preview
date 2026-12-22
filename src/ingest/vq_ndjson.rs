//! Phase 17 (v0.5.0, Epic #127 / Sub-issue #130): Zero-dependency NDJSON parser
//! and validated `u24` projector for external VQ encoders (TiTok / VQGAN / EnCodec / Mimi).
//!
//! Strictly `no_std + alloc`-compatible and `wasm32-unknown-unknown`-clean, with zero
//! external crates (no `serde` / `serde_json`). Every boundary condition — line length,
//! code count, JSON syntax, duplicate/unknown fields, encoder-modality compatibility,
//! slot/codebook bounds, and code ID range — is validated fail-closed with a typed
//! [`VqNdjsonError`].
//!
//! ## Token Plane Projection
//! - **TiTok / VQGAN** (`image` / `video`) → [`ModalityPlane::ExternalVqSlots`]
//!   (`0xA0_0000..=0xEF_FFFF`) via [`pack_external_vq`], framed with [`EXT_VQ_START`] / [`EXT_VQ_END`].
//! - **EnCodec / Mimi** (`audio`) → [`ModalityPlane::AudioRvq`]
//!   (`0x50_0000..=0x6F_FFFF`) via [`pack_rvq_default`], framed with [`AUDIO_START`] / [`AUDIO_END`].
//! - Optional `caption` text is encoded with the caller's [`Tokenizer`] and interleaved
//!   ahead of the framed `u24` VQ token block for `.bpack` v2 ingestion and cross-modal WAND retrieval.

extern crate alloc;

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::error::Error;
use core::fmt;

use crate::fact::{Day, Fact, FactId, FactKind, SourceRef, TokenBlock, TokenId};
use crate::tokenizer::acoustic_rvq::{
    pack_rvq_default, RvqCodebookPacker, DEFAULT_RVQ_CODEBOOK_MAX, DEFAULT_RVQ_CODE_MAX,
};
use crate::tokenizer::multimodal::{
    pack_external_vq, ExternalVqProjector, ModalityPlane, AUDIO_END, AUDIO_START,
    EXTERNAL_VQ_DEFAULT_SLOTS, EXT_VQ_END, EXT_VQ_START,
};
use crate::tokenizer::Tokenizer;

/// Maximum permitted byte length of a single NDJSON line (`256 KiB`).
///
/// Lines exceeding this threshold are rejected fail-closed before JSON parsing
/// to prevent unbounded memory growth.
pub const MAX_NDJSON_LINE_BYTES: usize = 256 * 1024;

/// Maximum permitted number of VQ codes in a single NDJSON record (`8,192`).
///
/// Records exceeding this limit are rejected fail-closed during array parsing.
pub const MAX_VQ_CODES_PER_RECORD: usize = 8_192;

/// Maximum permitted total tokens in a single `.bpack` [`TokenBlock`] (`u16::MAX` = 65,535).
///
/// Interleaved records whose `caption_tokens + vq_tokens` (including framing tokens) exceed
/// this limit are rejected fail-closed before allocation so `.bpack` compilation never
/// silently truncates token blocks.
pub const MAX_BPACK_BLOCK_TOKENS: usize = u16::MAX as usize;

/// Supported external VQ encoder families.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VqEncoder {
    /// TiTok 1D visual tokenizer (projects to [`ModalityPlane::ExternalVqSlots`]).
    TiTok,
    /// VQGAN discrete visual tokenizer (projects to [`ModalityPlane::ExternalVqSlots`]).
    Vqgan,
    /// EnCodec multi-codebook acoustic RVQ tokenizer (projects to [`ModalityPlane::AudioRvq`]).
    EnCodec,
    /// Mimi multi-codebook acoustic RVQ tokenizer (projects to [`ModalityPlane::AudioRvq`]).
    Mimi,
}

impl VqEncoder {
    /// Parse a canonical lowercase encoder identifier.
    #[inline]
    pub fn from_str_strict(s: &str) -> Option<Self> {
        match s {
            "titok" => Some(Self::TiTok),
            "vqgan" => Some(Self::Vqgan),
            "encodec" => Some(Self::EnCodec),
            "mimi" => Some(Self::Mimi),
            _ => None,
        }
    }

    /// Canonical lowercase string identifier for this encoder.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TiTok => "titok",
            Self::Vqgan => "vqgan",
            Self::EnCodec => "encodec",
            Self::Mimi => "mimi",
        }
    }

    /// Target `u24` [`ModalityPlane`] into which this encoder's codes are projected.
    #[inline]
    pub const fn target_plane(self) -> ModalityPlane {
        match self {
            Self::TiTok | Self::Vqgan => ModalityPlane::ExternalVqSlots,
            Self::EnCodec | Self::Mimi => ModalityPlane::AudioRvq,
        }
    }

    /// Return `true` iff `modality` is valid for this encoder family.
    #[inline]
    pub const fn supports_modality(self, modality: VqModality) -> bool {
        match self {
            Self::TiTok | Self::Vqgan => {
                matches!(modality, VqModality::Image | VqModality::Video)
            }
            Self::EnCodec | Self::Mimi => matches!(modality, VqModality::Audio),
        }
    }
}

/// Modality tag carried by an external VQ NDJSON record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VqModality {
    /// Still image frames (`"image"`).
    Image,
    /// Audio frames / RVQ stages (`"audio"`).
    Audio,
    /// Video frame sequences (`"video"`).
    Video,
}

impl VqModality {
    /// Parse a canonical lowercase modality string (`"image"`, `"audio"`, `"video"`).
    #[inline]
    pub fn from_str_strict(s: &str) -> Option<Self> {
        match s {
            "image" => Some(Self::Image),
            "audio" => Some(Self::Audio),
            "video" => Some(Self::Video),
            _ => None,
        }
    }

    /// Canonical lowercase string representation.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Video => "video",
        }
    }
}

/// Parsed and schema-validated external VQ NDJSON record (prior to token projection).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VqNdjsonRecord {
    /// External VQ encoder family (`"titok"`, `"vqgan"`, `"encodec"`, `"mimi"`).
    pub encoder: VqEncoder,
    /// Media modality (`"image"`, `"audio"`, `"video"`).
    pub modality: VqModality,
    /// External VQ slot index (`0..80` for default `ExternalVqSlots` projection).
    pub slot_id: u16,
    /// Acoustic RVQ codebook stage index (`0..=127` for default `AudioRvq` projection).
    pub codebook_idx: u16,
    /// Optional presentation timestamp in milliseconds.
    pub pts_ms: Option<u64>,
    /// Optional textual caption to interleave as Text BPE tokens.
    pub caption: Option<String>,
    /// Discrete VQ code IDs emitted by the external encoder.
    pub codes: Vec<u32>,
}

/// Validated, projected VQ ingest record carrying interleaved Text BPE + framed `u24` VQ tokens
/// ready for `.bpack` v2 compilation and WAND retrieval.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VqIngestRecord {
    /// 1-based line number in the source NDJSON stream.
    pub line_number: usize,
    /// Inclusive byte offset where this NDJSON line starts in the input stream.
    pub line_start_byte: usize,
    /// Exclusive byte offset where this NDJSON line ends in the input stream (excluding `\r`/`\n`).
    pub line_end_byte: usize,
    /// External VQ encoder family.
    pub encoder: VqEncoder,
    /// Media modality.
    pub modality: VqModality,
    /// Target `u24` [`ModalityPlane`] (`ExternalVqSlots` or `AudioRvq`).
    pub plane: ModalityPlane,
    /// External VQ slot index (`0` for `AudioRvq` records if omitted).
    pub slot_id: u16,
    /// Acoustic RVQ codebook index (`0` for `ExternalVqSlots` records if omitted).
    pub codebook_idx: u16,
    /// Optional presentation timestamp in milliseconds.
    pub pts_ms: Option<u64>,
    /// Optional textual caption.
    pub caption: Option<String>,
    /// Encoded Text BPE tokens for `caption` (empty if no caption).
    pub caption_tokens: Vec<TokenId>,
    /// Framed `u24` VQ tokens (`[EXT_VQ_START, ..., EXT_VQ_END]` or `[AUDIO_START, ..., AUDIO_END]`).
    pub vq_tokens: Vec<TokenId>,
    /// Interleaved token block (`[caption_tokens..., vq_tokens...]`) ready for `.bpack` v2 ingestion.
    pub block: TokenBlock,
}

impl VqIngestRecord {
    /// Materialize this projected VQ record as a [`Fact`] suitable for insertion into
    /// [`crate::store::Store`] and [`crate::index::Index`] and compilation into `.bpack` v2.
    pub fn to_fact(&self, id: FactId, source_pack: &str, recorded_at: Day) -> Fact {
        let tokens = self.block.tokens.clone();
        Fact {
            id,
            surface_tokens: tokens.clone(),
            block: TokenBlock { tokens },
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
                pack: source_pack.to_string(),
                span: (self.line_start_byte, self.line_end_byte),
                title: self.caption.clone(),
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
        }
    }
}

/// Fail-closed error returned when parsing or projecting external VQ NDJSON input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VqNdjsonError {
    /// A single NDJSON line exceeded [`MAX_NDJSON_LINE_BYTES`].
    LineTooLong {
        /// 1-based line number.
        line: usize,
        /// Actual byte length of the line.
        bytes: usize,
        /// Configured maximum line length in bytes.
        max_bytes: usize,
    },
    /// Syntactically invalid JSON or invalid field type at `(line, column)`.
    MalformedJson {
        /// 1-based line number.
        line: usize,
        /// 1-based byte column within the line.
        column: usize,
        /// Static human-readable parse error detail.
        detail: &'static str,
    },
    /// Unrecognized JSON object key (strict schema enforcement).
    UnknownField {
        /// 1-based line number.
        line: usize,
        /// Name of the unknown field.
        field: String,
    },
    /// Duplicate JSON object key (rejected to prevent smuggling/ambiguity).
    DuplicateField {
        /// 1-based line number.
        line: usize,
        /// Name of the duplicated field.
        field: &'static str,
    },
    /// Required JSON object field was omitted.
    MissingField {
        /// 1-based line number.
        line: usize,
        /// Name of the missing required field.
        field: &'static str,
    },
    /// `encoder` value is not a supported external VQ encoder.
    UnsupportedEncoder {
        /// 1-based line number.
        line: usize,
        /// Unrecognized encoder string.
        encoder: String,
    },
    /// `modality` value is not one of `"image"`, `"audio"`, `"video"`.
    UnsupportedModality {
        /// 1-based line number.
        line: usize,
        /// Unrecognized modality string.
        modality: String,
    },
    /// `encoder` and `modality` are incompatible (e.g. `"encodec"` with `"image"`).
    EncoderModalityMismatch {
        /// 1-based line number.
        line: usize,
        /// Parsed encoder.
        encoder: VqEncoder,
        /// Parsed modality.
        modality: VqModality,
    },
    /// `codes` array was empty.
    EmptyCodes {
        /// 1-based line number.
        line: usize,
    },
    /// `codes` array exceeded [`MAX_VQ_CODES_PER_RECORD`].
    TooManyCodes {
        /// 1-based line number.
        line: usize,
        /// Observed code count (at least `max_codes + 1`).
        count: usize,
        /// Configured maximum codes per record.
        max_codes: usize,
    },
    /// `slot_id` is out of range for the target `ExternalVqSlots` projector.
    SlotIdOutOfRange {
        /// 1-based line number.
        line: usize,
        /// Invalid slot ID.
        slot_id: u16,
        /// Exclusive upper bound for valid slot IDs.
        max_slot_exclusive: u16,
    },
    /// `codebook_idx` is out of range for the target `AudioRvq` packer.
    CodebookIdxOutOfRange {
        /// 1-based line number.
        line: usize,
        /// Invalid codebook index.
        codebook_idx: u16,
        /// Inclusive upper bound for valid codebook indices.
        max_codebook_inclusive: u16,
    },
    /// A discrete code ID in `codes` is out of range for the target projector/packer.
    CodeOutOfRange {
        /// 1-based line number.
        line: usize,
        /// 0-based index within `codes`.
        index: usize,
        /// Out-of-range code value.
        code: u32,
        /// Inclusive maximum valid code value.
        max_code_inclusive: u32,
    },
    /// Interleaved token block (`caption_tokens + vq_tokens`, including framing tokens)
    /// exceeded `.bpack`'s `u16::MAX` (65,535) block length cap.
    BlockTooLong {
        /// 1-based line number.
        line: usize,
        /// Total combined token count.
        tokens: usize,
        /// Maximum permitted tokens per `.bpack` block ([`MAX_BPACK_BLOCK_TOKENS`]).
        max_tokens: usize,
    },
}

impl fmt::Display for VqNdjsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LineTooLong {
                line,
                bytes,
                max_bytes,
            } => write!(
                f,
                "line {line}: NDJSON line length {bytes} exceeds maximum {max_bytes} bytes"
            ),
            Self::MalformedJson {
                line,
                column,
                detail,
            } => write!(f, "line {line}, col {column}: malformed JSON ({detail})"),
            Self::UnknownField { line, field } => {
                write!(f, "line {line}: unknown field `{field}`")
            }
            Self::DuplicateField { line, field } => {
                write!(f, "line {line}: duplicate field `{field}`")
            }
            Self::MissingField { line, field } => {
                write!(f, "line {line}: missing required field `{field}`")
            }
            Self::UnsupportedEncoder { line, encoder } => {
                write!(f, "line {line}: unsupported VQ encoder `{encoder}`")
            }
            Self::UnsupportedModality { line, modality } => {
                write!(f, "line {line}: unsupported VQ modality `{modality}`")
            }
            Self::EncoderModalityMismatch {
                line,
                encoder,
                modality,
            } => write!(
                f,
                "line {line}: encoder `{}` is incompatible with modality `{}`",
                encoder.as_str(),
                modality.as_str()
            ),
            Self::EmptyCodes { line } => {
                write!(f, "line {line}: `codes` array must not be empty")
            }
            Self::TooManyCodes {
                line,
                count,
                max_codes,
            } => write!(
                f,
                "line {line}: `codes` count {count} exceeds maximum {max_codes}"
            ),
            Self::SlotIdOutOfRange {
                line,
                slot_id,
                max_slot_exclusive,
            } => write!(
                f,
                "line {line}: slot_id {slot_id} out of range (must be < {max_slot_exclusive})"
            ),
            Self::CodebookIdxOutOfRange {
                line,
                codebook_idx,
                max_codebook_inclusive,
            } => write!(
                f,
                "line {line}: codebook_idx {codebook_idx} out of range (must be <= {max_codebook_inclusive})"
            ),
            Self::CodeOutOfRange {
                line,
                index,
                code,
                max_code_inclusive,
            } => write!(
                f,
                "line {line}: codes[{index}] = {code} out of range (must be <= {max_code_inclusive})"
            ),
            Self::BlockTooLong {
                line,
                tokens,
                max_tokens,
            } => write!(
                f,
                "line {line}: combined token block length {tokens} exceeds .bpack maximum {max_tokens} tokens"
            ),
        }
    }
}

impl Error for VqNdjsonError {}

// ============================================================================
// Zero-Dependency Strict JSON Line Cursor (RFC 8259 subset for VQ NDJSON)
// ============================================================================

struct JsonCursor<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
}

impl<'a> JsonCursor<'a> {
    #[inline]
    const fn new(input: &'a str, line: usize) -> Self {
        Self {
            src: input,
            bytes: input.as_bytes(),
            pos: 0,
            line,
        }
    }

    #[inline]
    const fn col(&self) -> usize {
        self.pos + 1
    }

    #[inline]
    fn err(&self, detail: &'static str) -> VqNdjsonError {
        VqNdjsonError::MalformedJson {
            line: self.line,
            column: self.col(),
            detail,
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn expect_byte(&mut self, expected: u8, detail: &'static str) -> Result<(), VqNdjsonError> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            _ => Err(self.err(detail)),
        }
    }

    fn consume_null(&mut self) -> Result<bool, VqNdjsonError> {
        if self.bytes[self.pos..].starts_with(b"null") {
            self.pos += 4;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, VqNdjsonError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(self.err("truncated \\uXXXX escape"));
        }
        let mut val: u16 = 0;
        for _ in 0..4 {
            let b = self.bytes[self.pos];
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(self.err("invalid hex digit in \\uXXXX escape")),
            };
            val = (val << 4) | digit;
            self.pos += 1;
        }
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, VqNdjsonError> {
        self.expect_byte(b'"', "expected '\"' to start JSON string")?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(self.err("unescaped control character in JSON string"));
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self
                    .peek()
                    .ok_or_else(|| self.err("unterminated escape sequence"))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code_unit = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code_unit) {
                            if self.pos + 2 > self.bytes.len()
                                || self.bytes[self.pos] != b'\\'
                                || self.bytes[self.pos + 1] != b'u'
                            {
                                return Err(self.err("unpaired UTF-16 high surrogate"));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(self.err("invalid UTF-16 low surrogate"));
                            }
                            let combined = 0x10000
                                + ((((code_unit as u32) - 0xD800) << 10)
                                    | ((low as u32) - 0xDC00));
                            let ch = char::from_u32(combined)
                                .ok_or_else(|| self.err("invalid Unicode scalar"))?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code_unit) {
                            return Err(self.err("unpaired UTF-16 low surrogate"));
                        } else {
                            let ch = char::from_u32(code_unit as u32)
                                .ok_or_else(|| self.err("invalid Unicode scalar"))?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(self.err("invalid JSON escape character")),
                }
            } else {
                let ch = self.src[self.pos..]
                    .chars()
                    .next()
                    .ok_or_else(|| self.err("unexpected end of JSON string"))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(self.err("unterminated JSON string"))
    }

    fn parse_u64(&mut self) -> Result<u64, VqNdjsonError> {
        let start = self.pos;
        let first = self
            .peek()
            .ok_or_else(|| self.err("expected unsigned integer"))?;
        if !first.is_ascii_digit() {
            return Err(self.err("expected unsigned integer"));
        }
        if first == b'0' {
            self.pos += 1;
            if let Some(next) = self.peek() {
                if next.is_ascii_digit() {
                    return Err(self.err("leading zeros are not allowed in JSON numbers"));
                }
                if matches!(next, b'.' | b'e' | b'E') {
                    return Err(self.err("floating-point number not allowed for integer field"));
                }
            }
            return Ok(0);
        }

        let mut acc: u64 = 0;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                let d = (b - b'0') as u64;
                acc = acc
                    .checked_mul(10)
                    .and_then(|v| v.checked_add(d))
                    .ok_or_else(|| self.err("unsigned integer overflow"))?;
                self.pos += 1;
            } else if matches!(b, b'.' | b'e' | b'E') {
                return Err(self.err("floating-point number not allowed for integer field"));
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(self.err("expected unsigned integer"));
        }
        Ok(acc)
    }

    fn parse_u16(&mut self) -> Result<u16, VqNdjsonError> {
        let v = self.parse_u64()?;
        u16::try_from(v).map_err(|_| self.err("integer out of u16 range"))
    }

    fn parse_u32(&mut self) -> Result<u32, VqNdjsonError> {
        let v = self.parse_u64()?;
        u32::try_from(v).map_err(|_| self.err("integer out of u32 range"))
    }

    fn parse_codes_array(&mut self) -> Result<Vec<u32>, VqNdjsonError> {
        self.expect_byte(b'[', "expected '[' for `codes` array")?;
        self.skip_ws();
        let mut codes = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(codes);
        }
        loop {
            self.skip_ws();
            if codes.len() >= MAX_VQ_CODES_PER_RECORD {
                return Err(VqNdjsonError::TooManyCodes {
                    line: self.line,
                    count: codes.len() + 1,
                    max_codes: MAX_VQ_CODES_PER_RECORD,
                });
            }
            let code = self.parse_u32()?;
            codes.push(code);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(self.err("expected ',' or ']' in `codes` array")),
            }
        }
        Ok(codes)
    }
}

// ============================================================================
// Public Parsing & Projection APIs
// ============================================================================

/// Parse and strictly validate a single external VQ NDJSON line into a [`VqNdjsonRecord`].
///
/// Enforces [`MAX_NDJSON_LINE_BYTES`], [`MAX_VQ_CODES_PER_RECORD`], strict RFC 8259 JSON
/// object syntax, duplicate/unknown field rejection, encoder-modality compatibility, and
/// required field presence.
pub fn parse_vq_ndjson_line(
    line: &str,
    line_number: usize,
) -> Result<VqNdjsonRecord, VqNdjsonError> {
    if line.len() > MAX_NDJSON_LINE_BYTES {
        return Err(VqNdjsonError::LineTooLong {
            line: line_number,
            bytes: line.len(),
            max_bytes: MAX_NDJSON_LINE_BYTES,
        });
    }

    let mut cur = JsonCursor::new(line, line_number);
    cur.skip_ws();
    cur.expect_byte(b'{', "expected '{' at start of NDJSON object")?;
    cur.skip_ws();

    let mut encoder: Option<VqEncoder> = None;
    let mut modality: Option<VqModality> = None;
    let mut slot_id: Option<u16> = None;
    let mut codebook_idx: Option<u16> = None;
    let mut pts_ms: Option<Option<u64>> = None;
    let mut caption: Option<Option<String>> = None;
    let mut codes: Option<Vec<u32>> = None;

    if cur.peek() != Some(b'}') {
        loop {
            cur.skip_ws();
            let key = cur.parse_string()?;
            cur.skip_ws();
            cur.expect_byte(b':', "expected ':' after JSON object key")?;
            cur.skip_ws();

            match key.as_str() {
                "encoder" => {
                    if encoder.is_some() {
                        return Err(VqNdjsonError::DuplicateField {
                            line: line_number,
                            field: "encoder",
                        });
                    }
                    let raw = cur.parse_string()?;
                    let parsed = VqEncoder::from_str_strict(&raw).ok_or(
                        VqNdjsonError::UnsupportedEncoder {
                            line: line_number,
                            encoder: raw,
                        },
                    )?;
                    encoder = Some(parsed);
                }
                "modality" => {
                    if modality.is_some() {
                        return Err(VqNdjsonError::DuplicateField {
                            line: line_number,
                            field: "modality",
                        });
                    }
                    let raw = cur.parse_string()?;
                    let parsed = VqModality::from_str_strict(&raw).ok_or(
                        VqNdjsonError::UnsupportedModality {
                            line: line_number,
                            modality: raw,
                        },
                    )?;
                    modality = Some(parsed);
                }
                "slot_id" => {
                    if slot_id.is_some() {
                        return Err(VqNdjsonError::DuplicateField {
                            line: line_number,
                            field: "slot_id",
                        });
                    }
                    slot_id = Some(cur.parse_u16()?);
                }
                "codebook_idx" => {
                    if codebook_idx.is_some() {
                        return Err(VqNdjsonError::DuplicateField {
                            line: line_number,
                            field: "codebook_idx",
                        });
                    }
                    codebook_idx = Some(cur.parse_u16()?);
                }
                "pts_ms" => {
                    if pts_ms.is_some() {
                        return Err(VqNdjsonError::DuplicateField {
                            line: line_number,
                            field: "pts_ms",
                        });
                    }
                    if cur.consume_null()? {
                        pts_ms = Some(None);
                    } else {
                        pts_ms = Some(Some(cur.parse_u64()?));
                    }
                }
                "caption" => {
                    if caption.is_some() {
                        return Err(VqNdjsonError::DuplicateField {
                            line: line_number,
                            field: "caption",
                        });
                    }
                    if cur.consume_null()? {
                        caption = Some(None);
                    } else {
                        caption = Some(Some(cur.parse_string()?));
                    }
                }
                "codes" => {
                    if codes.is_some() {
                        return Err(VqNdjsonError::DuplicateField {
                            line: line_number,
                            field: "codes",
                        });
                    }
                    codes = Some(cur.parse_codes_array()?);
                }
                _ => {
                    return Err(VqNdjsonError::UnknownField {
                        line: line_number,
                        field: key,
                    });
                }
            }

            cur.skip_ws();
            match cur.peek() {
                Some(b',') => {
                    cur.pos += 1;
                }
                Some(b'}') => {
                    cur.pos += 1;
                    break;
                }
                _ => return Err(cur.err("expected ',' or '}' in JSON object")),
            }
        }
    } else {
        cur.pos += 1;
    }

    cur.skip_ws();
    if cur.pos != cur.bytes.len() {
        return Err(cur.err("unexpected trailing content after JSON object"));
    }

    let encoder = encoder.ok_or(VqNdjsonError::MissingField {
        line: line_number,
        field: "encoder",
    })?;
    let modality = modality.ok_or(VqNdjsonError::MissingField {
        line: line_number,
        field: "modality",
    })?;
    if !encoder.supports_modality(modality) {
        return Err(VqNdjsonError::EncoderModalityMismatch {
            line: line_number,
            encoder,
            modality,
        });
    }

    let codes = codes.ok_or(VqNdjsonError::MissingField {
        line: line_number,
        field: "codes",
    })?;
    if codes.is_empty() {
        return Err(VqNdjsonError::EmptyCodes { line: line_number });
    }

    let (resolved_slot_id, resolved_codebook_idx) = match encoder.target_plane() {
        ModalityPlane::ExternalVqSlots => {
            let sid = slot_id.ok_or(VqNdjsonError::MissingField {
                line: line_number,
                field: "slot_id",
            })?;
            (sid, codebook_idx.unwrap_or(0))
        }
        ModalityPlane::AudioRvq => {
            let cb = codebook_idx.ok_or(VqNdjsonError::MissingField {
                line: line_number,
                field: "codebook_idx",
            })?;
            (slot_id.unwrap_or(0), cb)
        }
        _ => (slot_id.unwrap_or(0), codebook_idx.unwrap_or(0)),
    };

    Ok(VqNdjsonRecord {
        encoder,
        modality,
        slot_id: resolved_slot_id,
        codebook_idx: resolved_codebook_idx,
        pts_ms: pts_ms.flatten(),
        caption: caption.flatten(),
        codes,
    })
}

/// Deterministically project a validated [`VqNdjsonRecord`] into framed `u24` tokens
/// using Phase 16's default [`pack_external_vq`] (`ExternalVqSlots`) and [`pack_rvq_default`]
/// (`AudioRvq`) layouts.
///
/// Rejects out-of-range `slot_id`, `codebook_idx`, or `codes[i]` fail-closed.
pub fn project_vq_record(
    record: &VqNdjsonRecord,
    line_number: usize,
) -> Result<Vec<TokenId>, VqNdjsonError> {
    project_vq_record_with_projectors(record, line_number, None, None)
}

/// Deterministically project a validated [`VqNdjsonRecord`] into framed `u24` tokens,
/// optionally overriding the default [`ExternalVqProjector`] or [`RvqCodebookPacker`].
pub fn project_vq_record_with_projectors(
    record: &VqNdjsonRecord,
    line_number: usize,
    ext_projector: Option<ExternalVqProjector>,
    rvq_packer: Option<RvqCodebookPacker>,
) -> Result<Vec<TokenId>, VqNdjsonError> {
    if record.codes.is_empty() {
        return Err(VqNdjsonError::EmptyCodes { line: line_number });
    }
    if record.codes.len() > MAX_VQ_CODES_PER_RECORD {
        return Err(VqNdjsonError::TooManyCodes {
            line: line_number,
            count: record.codes.len(),
            max_codes: MAX_VQ_CODES_PER_RECORD,
        });
    }

    let mut framed = Vec::with_capacity(record.codes.len() + 2);
    match record.encoder.target_plane() {
        ModalityPlane::ExternalVqSlots => {
            framed.push(EXT_VQ_START);
            if let Some(proj) = ext_projector {
                for (index, &code) in record.codes.iter().enumerate() {
                    let Some(tok) = proj.encode(record.slot_id as u32, code) else {
                        if proj.encode(record.slot_id as u32, 0).is_none() {
                            return Err(VqNdjsonError::SlotIdOutOfRange {
                                line: line_number,
                                slot_id: record.slot_id,
                                max_slot_exclusive: u16::try_from(proj.num_slots())
                                    .unwrap_or(u16::MAX),
                            });
                        }
                        return Err(VqNdjsonError::CodeOutOfRange {
                            line: line_number,
                            index,
                            code,
                            max_code_inclusive: proj.codes_per_slot() - 1,
                        });
                    };
                    framed.push(tok);
                }
            } else {
                if record.slot_id >= EXTERNAL_VQ_DEFAULT_SLOTS as u16 {
                    return Err(VqNdjsonError::SlotIdOutOfRange {
                        line: line_number,
                        slot_id: record.slot_id,
                        max_slot_exclusive: EXTERNAL_VQ_DEFAULT_SLOTS as u16,
                    });
                }
                let slot_u8 = record.slot_id as u8;
                for (index, &code) in record.codes.iter().enumerate() {
                    let Ok(code_u16) = u16::try_from(code) else {
                        return Err(VqNdjsonError::CodeOutOfRange {
                            line: line_number,
                            index,
                            code,
                            max_code_inclusive: u16::MAX as u32,
                        });
                    };
                    let tok = pack_external_vq(slot_u8, code_u16).ok_or(
                        VqNdjsonError::SlotIdOutOfRange {
                            line: line_number,
                            slot_id: record.slot_id,
                            max_slot_exclusive: EXTERNAL_VQ_DEFAULT_SLOTS as u16,
                        },
                    )?;
                    framed.push(tok);
                }
            }
            framed.push(EXT_VQ_END);
        }
        ModalityPlane::AudioRvq => {
            framed.push(AUDIO_START);
            if let Some(packer) = rvq_packer {
                if (record.codebook_idx as u32) >= packer.num_codebooks() {
                    return Err(VqNdjsonError::CodebookIdxOutOfRange {
                        line: line_number,
                        codebook_idx: record.codebook_idx,
                        max_codebook_inclusive: (packer.num_codebooks().saturating_sub(1)) as u16,
                    });
                }
                let max_code = packer.codebook_size().saturating_sub(1);
                for (index, &code) in record.codes.iter().enumerate() {
                    let tok = packer.pack(record.codebook_idx as u32, code).ok_or(
                        VqNdjsonError::CodeOutOfRange {
                            line: line_number,
                            index,
                            code,
                            max_code_inclusive: max_code,
                        },
                    )?;
                    framed.push(tok);
                }
            } else {
                if record.codebook_idx > DEFAULT_RVQ_CODEBOOK_MAX as u16 {
                    return Err(VqNdjsonError::CodebookIdxOutOfRange {
                        line: line_number,
                        codebook_idx: record.codebook_idx,
                        max_codebook_inclusive: DEFAULT_RVQ_CODEBOOK_MAX as u16,
                    });
                }
                let cb_u8 = record.codebook_idx as u8;
                for (index, &code) in record.codes.iter().enumerate() {
                    if code > DEFAULT_RVQ_CODE_MAX as u32 {
                        return Err(VqNdjsonError::CodeOutOfRange {
                            line: line_number,
                            index,
                            code,
                            max_code_inclusive: DEFAULT_RVQ_CODE_MAX as u32,
                        });
                    }
                    let tok = pack_rvq_default(cb_u8, code as u16).ok_or(
                        VqNdjsonError::CodeOutOfRange {
                            line: line_number,
                            index,
                            code,
                            max_code_inclusive: DEFAULT_RVQ_CODE_MAX as u32,
                        },
                    )?;
                    framed.push(tok);
                }
            }
            framed.push(AUDIO_END);
        }
        _ => {
            return Err(VqNdjsonError::EncoderModalityMismatch {
                line: line_number,
                encoder: record.encoder,
                modality: record.modality,
            });
        }
    }

    Ok(framed)
}

/// Parse an NDJSON stream of external VQ encoder records and project each record into an
/// interleaved caption BPE + framed `u24` VQ [`TokenBlock`] ready for `.bpack` v2 ingestion.
///
/// Blank / whitespace-only lines are skipped cleanly. Any malformed JSON, schema violation,
/// oversized line, oversized code list, or out-of-range slot/codebook/code fails closed
/// with a typed [`VqNdjsonError`] carrying the 1-based line number.
pub fn parse_vq_ndjson_stream(
    input: &str,
    tokenizer: &dyn Tokenizer,
) -> Result<Vec<VqIngestRecord>, VqNdjsonError> {
    let mut records = Vec::new();
    let mut byte_offset = 0usize;
    for (idx, raw_line) in input.split('\n').enumerate() {
        let line_number = idx + 1;
        let line_start_byte = byte_offset;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let line_end_byte = line_start_byte + line.len();
        byte_offset = byte_offset.saturating_add(raw_line.len()).saturating_add(1);
        if line.len() > MAX_NDJSON_LINE_BYTES {
            return Err(VqNdjsonError::LineTooLong {
                line: line_number,
                bytes: line.len(),
                max_bytes: MAX_NDJSON_LINE_BYTES,
            });
        }
        if line.trim().is_empty() {
            continue;
        }

        let parsed = parse_vq_ndjson_line(line, line_number)?;
        let vq_tokens = project_vq_record(&parsed, line_number)?;
        let caption_tokens = match parsed.caption.as_deref() {
            Some(text) if !text.trim().is_empty() => tokenizer.encode_text(text),
            _ => Vec::new(),
        };

        let total_tokens = caption_tokens.len().saturating_add(vq_tokens.len());
        if total_tokens > MAX_BPACK_BLOCK_TOKENS {
            return Err(VqNdjsonError::BlockTooLong {
                line: line_number,
                tokens: total_tokens,
                max_tokens: MAX_BPACK_BLOCK_TOKENS,
            });
        }

        let mut interleaved = Vec::with_capacity(total_tokens);
        interleaved.extend_from_slice(&caption_tokens);
        interleaved.extend_from_slice(&vq_tokens);

        records.push(VqIngestRecord {
            line_number,
            line_start_byte,
            line_end_byte,
            encoder: parsed.encoder,
            modality: parsed.modality,
            plane: parsed.encoder.target_plane(),
            slot_id: parsed.slot_id,
            codebook_idx: parsed.codebook_idx,
            pts_ms: parsed.pts_ms,
            caption: parsed.caption,
            caption_tokens,
            vq_tokens,
            block: TokenBlock {
                tokens: interleaved,
            },
        });
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::O200kTokenizer;

    #[test]
    fn unit_json_escapes_and_surrogate_pairs() {
        let tok = O200kTokenizer::new();
        let line = r#"{"encoder":"titok","modality":"image","slot_id":0,"caption":"Hi \"VQ\"\n\u3042\uD83D\uDE00","codes":[1,2]}"#;
        let recs = parse_vq_ndjson_stream(line, &tok).expect("valid escaped json");
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].caption.as_deref(), Some("Hi \"VQ\"\nあ😀"));
    }

    #[test]
    fn unit_rejects_lone_surrogate_and_leading_zero() {
        let err1 = parse_vq_ndjson_line(
            r#"{"encoder":"titok","modality":"image","slot_id":0,"caption":"\uD800","codes":[1]}"#,
            1,
        )
        .unwrap_err();
        assert!(matches!(err1, VqNdjsonError::MalformedJson { line: 1, .. }));

        let err2 = parse_vq_ndjson_line(
            r#"{"encoder":"titok","modality":"image","slot_id":01,"codes":[1]}"#,
            2,
        )
        .unwrap_err();
        assert!(matches!(err2, VqNdjsonError::MalformedJson { line: 2, .. }));
    }
}
