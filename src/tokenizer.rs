//! Tokenizer interface.
//!
//! The store is token space: facts are stored as token blocks produced by
//! the paired tokenizer. The tokenizer's identity (`id`, name + version)
//! is part of the store's identity; a different tokenizer means a
//! different derived store.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::fact::{fnv1a, TokenBlock, TokenId};

pub trait Tokenizer {
    /// Tokenizer identity, e.g. `"qwen3-bpe:2026-01"`.
    fn id(&self) -> &str;

    /// Tokenize one fact independently. The result must not depend on any
    /// surrounding text, so a fact's token sequence is position-invariant.
    fn encode_fact(&self, text: &str) -> TokenBlock;

    /// Tokenize free text (queries, index surfaces).
    fn encode_text(&self, text: &str) -> Vec<TokenId>;

    /// Decode a token sequence back to text, for inspection only
    /// (e.g. the CLI's `--show-pack`). Decoding is not part of the
    /// pipeline: the store stays in token space. A binding whose
    /// encoding is not invertible (the naive test tokenizer, whose
    /// tokens are word hashes) returns a placeholder representation
    /// of the token ids instead of the original text.
    fn decode(&self, tokens: &[TokenId]) -> String;

    /// The pack delimiter token for this tokenizer binding.
    ///
    /// The delimiter is declared by the binding, not by the serializer,
    /// because only the binding can guarantee the two properties the
    /// format needs: the delimiter never occurs inside a fact block,
    /// and tokenization never merges across it.
    fn delimiter(&self) -> TokenId;

    /// Returns `true` when this tokenizer produces exact target-model BPE token IDs
    /// (as opposed to word-hash [`NaiveTokenizer`] or `.bvocab`-less pre-tokenization fallbacks).
    fn is_exact_model_bpe(&self) -> bool {
        let id = self.id();
        !id.starts_with("naive-") && !id.ends_with(":bvocab-fallback")
    }
}

/// o200k_base's `<|endoftext|>` special token, used as the pack
/// delimiter for the o200k binding.
pub const O200K_DELIMITER: TokenId = 199_999;

/// cl100k_base's `<|endoftext|>` special token.
pub const CL100K_DELIMITER: TokenId = 100_257;

/// Environment variable pointing to an explicit `.bvocab` file or a directory
/// containing standard `.bvocab` vocabularies (`o200k_base.bvocab`, `cl100k_base.bvocab`).
pub const BVOCAB_ENV_VAR: &str = "BABELEA_BVOCAB_PATH";

/// Standard filename for the zero-dependency `o200k_base` `.bvocab` artifact.
pub const DEFAULT_O200K_BVOCAB_FILENAME: &str = "o200k_base.bvocab";

/// Standard filename for the zero-dependency `cl100k_base` `.bvocab` artifact.
pub const DEFAULT_CL100K_BVOCAB_FILENAME: &str = "cl100k_base.bvocab";

/// Return candidate filesystem paths checked when discovering a `.bvocab` file
/// by standard filename (e.g. `"o200k_base.bvocab"` or `"cl100k_base.bvocab"`).
///
/// Search order:
/// 1. `$BABELEA_BVOCAB_PATH` (if set: direct file path, or `<dir>/<filename>` if a directory)
/// 2. `$XDG_DATA_HOME/babelea/<filename>`
/// 3. `$HOME/.local/share/babelea/<filename>` and `$HOME/.babelea/<filename>`
/// 4. `<exe_dir>/<filename>` and `<exe_dir>/bvocab/<filename>`
///
/// Current working directory paths are intentionally excluded from implicit
/// discovery so an untrusted project directory cannot override the active
/// tokenizer (set `$BABELEA_BVOCAB_PATH` explicitly to opt in).
pub fn standard_bvocab_search_paths(filename: &str) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !paths.contains(&p) {
            paths.push(p);
        }
    };

    if let Ok(env_val) = std::env::var(BVOCAB_ENV_VAR) {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            let env_path = PathBuf::from(trimmed);
            if env_path.is_dir() {
                push_unique(env_path.join(filename));
            } else {
                push_unique(env_path);
            }
        }
    }

    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            push_unique(PathBuf::from(trimmed).join("babelea").join(filename));
        }
    }

    if let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            let home_path = PathBuf::from(trimmed);
            push_unique(
                home_path
                    .join(".local")
                    .join("share")
                    .join("babelea")
                    .join(filename),
            );
            push_unique(home_path.join(".babelea").join(filename));
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            push_unique(dir.join(filename));
            push_unique(dir.join("bvocab").join(filename));
        }
    }

    paths
}

/// Pure-Rust, zero-external-crate BPE tokenizer backed by a `.bvocab` binary artifact.
///
/// Supports `o200k_base`, `cl100k_base`, and custom byte-level BPE vocabularies with
/// exact bit-for-bit parity against `tiktoken-rs` without any external crate dependency.
#[derive(Clone, Debug)]
pub struct BvocabTokenizer {
    codec: bvocab::BvocabCodec,
}

impl BvocabTokenizer {
    /// Wrap an already-constructed [`bvocab::BvocabCodec`].
    pub fn from_codec(codec: bvocab::BvocabCodec) -> Self {
        Self { codec }
    }

    /// Parse a `.bvocab` binary image from an in-memory byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, bvocab::BvocabError> {
        bvocab::BvocabCodec::from_bvocab_bytes(bytes).map(|codec| Self { codec })
    }

    /// Load a `.bvocab` binary file from disk.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed to read .bvocab file '{}': {e}", path.display()))?;
        Self::from_bytes(&bytes)
            .map_err(|e| format!("failed to parse .bvocab file '{}': {e}", path.display()))
    }

    /// Load a `.tiktoken` text vocabulary string (`<base64_piece> <rank>` per line)
    /// directly into a zero-dependency [`BvocabTokenizer`].
    pub fn from_tiktoken_str(
        id: impl Into<String>,
        contents: &str,
        delimiter: TokenId,
        delimiter_text: impl Into<String>,
        mode: bvocab::PreTokenizerMode,
    ) -> Result<Self, bvocab::BvocabError> {
        let codec = bvocab::BvocabCodec::from_tiktoken_str(id, contents, delimiter)?
            .with_delimiter_text(delimiter_text)
            .with_pre_tokenizer(mode);
        Ok(Self { codec })
    }

    /// Load a `.tiktoken` text vocabulary file from disk into a zero-dependency [`BvocabTokenizer`].
    pub fn from_tiktoken_file(
        id: impl Into<String>,
        path: &Path,
        delimiter: TokenId,
        delimiter_text: impl Into<String>,
        mode: bvocab::PreTokenizerMode,
    ) -> Result<Self, String> {
        let contents = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read .tiktoken file '{}': {e}", path.display()))?;
        Self::from_tiktoken_str(id, &contents, delimiter, delimiter_text, mode)
            .map_err(|e| format!("failed to parse .tiktoken file '{}': {e}", path.display()))
    }

    /// Load a `.bvocab` file explicitly referenced by `$BABELEA_BVOCAB_PATH`.
    ///
    /// Returns `Ok(None)` when `$BABELEA_BVOCAB_PATH` is unset or empty,
    /// `Ok(Some(_))` when a valid `.bvocab` file is loaded, and `Err(_)` if
    /// `$BABELEA_BVOCAB_PATH` is set to an unreadable or malformed file.
    pub fn load_from_env() -> Result<Option<Self>, String> {
        let env_val = match std::env::var(BVOCAB_ENV_VAR) {
            Ok(v) if !v.trim().is_empty() => v,
            _ => return Ok(None),
        };
        let path = PathBuf::from(env_val.trim());
        let resolved = if path.is_dir() {
            path.join(DEFAULT_O200K_BVOCAB_FILENAME)
        } else {
            path
        };
        Self::from_file(&resolved).map(Some)
    }

    /// Returns `true` if this `.bvocab` tokenizer matches the `o200k_base` model profile
    /// (delimiter `199_999`, `PreTokenizerMode::O200k`, and not tagged as `cl100k`).
    pub fn matches_o200k(&self) -> bool {
        self.delimiter() == O200K_DELIMITER
            && self.codec.pre_tokenizer_mode() == bvocab::PreTokenizerMode::O200k
            && !self.id().to_ascii_lowercase().starts_with("cl100k")
    }

    /// Returns `true` if this `.bvocab` tokenizer matches the `cl100k_base` model profile
    /// (delimiter `100_257`, `PreTokenizerMode::Cl100k`, and not tagged as `o200k`).
    pub fn matches_cl100k(&self) -> bool {
        self.delimiter() == CL100K_DELIMITER
            && self.codec.pre_tokenizer_mode() == bvocab::PreTokenizerMode::Cl100k
            && !self.id().to_ascii_lowercase().starts_with("o200k")
    }

    /// Discover and load the first valid `.bvocab` file matching `filename`
    /// across [`standard_bvocab_search_paths`].
    pub fn discover(filename: &str) -> Option<Self> {
        Self::discover_matching(filename, |_| true)
    }

    /// Discover and load the first valid `.bvocab` file matching `filename` and `predicate`
    /// across [`standard_bvocab_search_paths`].
    pub fn discover_matching<F>(filename: &str, predicate: F) -> Option<Self>
    where
        F: Fn(&Self) -> bool,
    {
        for candidate in standard_bvocab_search_paths(filename) {
            if candidate.is_file() {
                if let Ok(tok) = Self::from_file(&candidate) {
                    if predicate(&tok) {
                        return Some(tok);
                    }
                }
            }
        }
        None
    }

    /// Discover and load an `o200k_base`-compatible `.bvocab` file from
    /// `$BABELEA_BVOCAB_PATH` or standard search paths, skipping vocabularies
    /// built for other models (such as `cl100k_base`).
    pub fn discover_o200k() -> Option<Self> {
        Self::discover_matching(DEFAULT_O200K_BVOCAB_FILENAME, Self::matches_o200k)
    }

    /// Discover and load a `cl100k_base`-compatible `.bvocab` file from
    /// `$BABELEA_BVOCAB_PATH` or standard search paths, skipping vocabularies
    /// built for other models (such as `o200k_base`).
    pub fn discover_cl100k() -> Option<Self> {
        Self::discover_matching(DEFAULT_CL100K_BVOCAB_FILENAME, Self::matches_cl100k)
    }

    /// Process-wide cached `o200k_base` `.bvocab` tokenizer discovered on first call.
    pub fn cached_o200k() -> Option<&'static Self> {
        static CACHE: OnceLock<Option<BvocabTokenizer>> = OnceLock::new();
        CACHE.get_or_init(Self::discover_o200k).as_ref()
    }

    /// Borrow the underlying [`bvocab::BvocabCodec`].
    pub fn codec(&self) -> &bvocab::BvocabCodec {
        &self.codec
    }

    /// Consume the wrapper and return the underlying [`bvocab::BvocabCodec`].
    pub fn into_codec(self) -> bvocab::BvocabCodec {
        self.codec
    }
}

impl Tokenizer for BvocabTokenizer {
    fn id(&self) -> &str {
        self.codec.id()
    }

    fn encode_fact(&self, text: &str) -> TokenBlock {
        self.codec.encode_fact(text)
    }

    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        self.codec.encode_text(text)
    }

    fn decode(&self, tokens: &[TokenId]) -> String {
        self.codec.decode(tokens)
    }

    fn delimiter(&self) -> TokenId {
        self.codec.delimiter()
    }
}

/// Default runtime tokenizer resolver supporting zero-dependency `.bvocab` loading,
/// optional `tiktoken-rs` fallback (when `--features tiktoken` is enabled), and
/// graceful fallback to [`NaiveTokenizer`] when no vocabulary file is supplied.
pub enum DefaultTokenizer {
    /// Zero-dependency `.bvocab` BPE tokenizer loaded from disk or memory.
    Bvocab(Box<BvocabTokenizer>),
    /// Optional `tiktoken-rs` `o200k_base` tokenizer (only when `feature = "tiktoken"`).
    #[cfg(feature = "tiktoken")]
    O200k(O200kTokenizer),
    /// Deterministic zero-dependency whitespace/FNV fallback when no `.bvocab` is supplied.
    Naive(NaiveTokenizer),
}

impl DefaultTokenizer {
    /// Resolve the best available tokenizer:
    /// 1. `.bvocab` discovered via `$BABELEA_BVOCAB_PATH` or standard paths
    /// 2. `O200kTokenizer` via `tiktoken-rs` (when compiled with `--features tiktoken`)
    /// 3. [`NaiveTokenizer`] graceful zero-dependency fallback
    pub fn resolve() -> Self {
        if let Some(tok) = BvocabTokenizer::discover_o200k() {
            return Self::Bvocab(Box::new(tok));
        }
        #[cfg(feature = "tiktoken")]
        if let Some(tok) = O200kTokenizer::try_new() {
            return Self::O200k(tok);
        }
        Self::Naive(NaiveTokenizer)
    }

    /// Load an explicit `.bvocab` file as the active [`DefaultTokenizer`].
    pub fn from_bvocab_path(path: &Path) -> Result<Self, String> {
        BvocabTokenizer::from_file(path).map(|t| Self::Bvocab(Box::new(t)))
    }

    /// Returns `true` if backed by a `.bvocab` tokenizer.
    pub fn is_bvocab(&self) -> bool {
        matches!(self, Self::Bvocab(_))
    }

    /// Returns `true` if using the [`NaiveTokenizer`] fallback.
    pub fn is_naive(&self) -> bool {
        matches!(self, Self::Naive(_))
    }
}

impl Default for DefaultTokenizer {
    fn default() -> Self {
        Self::resolve()
    }
}

impl Tokenizer for DefaultTokenizer {
    fn id(&self) -> &str {
        match self {
            Self::Bvocab(t) => t.id(),
            #[cfg(feature = "tiktoken")]
            Self::O200k(t) => t.id(),
            Self::Naive(t) => t.id(),
        }
    }

    fn encode_fact(&self, text: &str) -> TokenBlock {
        match self {
            Self::Bvocab(t) => t.encode_fact(text),
            #[cfg(feature = "tiktoken")]
            Self::O200k(t) => t.encode_fact(text),
            Self::Naive(t) => t.encode_fact(text),
        }
    }

    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        match self {
            Self::Bvocab(t) => t.encode_text(text),
            #[cfg(feature = "tiktoken")]
            Self::O200k(t) => t.encode_text(text),
            Self::Naive(t) => t.encode_text(text),
        }
    }

    fn decode(&self, tokens: &[TokenId]) -> String {
        match self {
            Self::Bvocab(t) => t.decode(tokens),
            #[cfg(feature = "tiktoken")]
            Self::O200k(t) => t.decode(tokens),
            Self::Naive(t) => t.decode(tokens),
        }
    }

    fn delimiter(&self) -> TokenId {
        match self {
            Self::Bvocab(t) => t.delimiter(),
            #[cfg(feature = "tiktoken")]
            Self::O200k(t) => t.delimiter(),
            Self::Naive(t) => t.delimiter(),
        }
    }
}

#[cfg(not(feature = "tiktoken"))]
pub(crate) mod zero_dep_bijective {
    use super::{bvocab, O200K_DELIMITER};
    use crate::fact::TokenId;

    const NUM3_BASE: u32 = 256; // 256..1256 (1,000)
    const NUM2_BASE: u32 = NUM3_BASE + 1_000; // 1256..1356 (100)
    const ALPHA3_BASE: u32 = NUM2_BASE + 100; // 1356..21039 (27^3 = 19,683)
    const ASCII2_BASE: u32 = ALPHA3_BASE + 19_683; // 21039..30255 (96^2 = 9,216)
                                                   // Bijective single-token mapping for all non-ASCII BMP characters
                                                   // (Cyrillic, Hangul, CJK, Greek, Arabic, Hebrew, Latin Extended, etc.),
                                                   // excluding UTF-16 surrogate range U+D800..=U+DFFF.
    const BMP_LOW_BASE: u32 = ASCII2_BASE + 9_216; // 30255..85423 (U+0080..=U+D7FF)
    const BMP_LOW_START: u32 = 0x0080;
    const BMP_LOW_END: u32 = 0xD7FF;
    const BMP_LOW_COUNT: u32 = BMP_LOW_END - BMP_LOW_START + 1;
    const BMP_HIGH_BASE: u32 = BMP_LOW_BASE + BMP_LOW_COUNT; // 85423..93615 (U+E000..=U+FFFF)
    const BMP_HIGH_START: u32 = 0xE000;
    const BMP_HIGH_END: u32 = 0xFFFF;
    const BMP_HIGH_COUNT: u32 = BMP_HIGH_END - BMP_HIGH_START + 1;
    const BMP_HIGH_LIMIT: u32 = BMP_HIGH_BASE + BMP_HIGH_COUNT;

    #[inline]
    fn alpha27(b: u8) -> Option<u32> {
        match b {
            b' ' => Some(0),
            b'a'..=b'z' => Some((b - b'a') as u32 + 1),
            _ => None,
        }
    }

    #[inline]
    fn unalpha27(v: u32) -> u8 {
        if v == 0 {
            b' '
        } else {
            b'a' + (v - 1) as u8
        }
    }

    #[inline]
    fn encode_ascii_chunk(bytes: &[u8], out: &mut Vec<TokenId>) {
        let mut i = 0usize;
        while i < bytes.len() {
            let rem = bytes.len() - i;
            if rem >= 3
                && bytes[i].is_ascii_digit()
                && bytes[i + 1].is_ascii_digit()
                && bytes[i + 2].is_ascii_digit()
            {
                let v = (bytes[i] - b'0') as u32 * 100
                    + (bytes[i + 1] - b'0') as u32 * 10
                    + (bytes[i + 2] - b'0') as u32;
                out.push(NUM3_BASE + v);
                i += 3;
                continue;
            }
            if rem >= 2 && bytes[i].is_ascii_digit() && bytes[i + 1].is_ascii_digit() {
                let v = (bytes[i] - b'0') as u32 * 10 + (bytes[i + 1] - b'0') as u32;
                out.push(NUM2_BASE + v);
                i += 2;
                continue;
            }
            if rem >= 3 {
                if let (Some(a), Some(b), Some(c)) = (
                    alpha27(bytes[i]),
                    alpha27(bytes[i + 1]),
                    alpha27(bytes[i + 2]),
                ) {
                    out.push(ALPHA3_BASE + a * 729 + b * 27 + c);
                    i += 3;
                    continue;
                }
            }
            if rem >= 2
                && (0x20..=0x7F).contains(&bytes[i])
                && (0x20..=0x7F).contains(&bytes[i + 1])
            {
                let a = (bytes[i] - 0x20) as u32;
                let b = (bytes[i + 1] - 0x20) as u32;
                out.push(ASCII2_BASE + a * 96 + b);
                i += 2;
                continue;
            }
            out.push(bytes[i] as TokenId);
            i += 1;
        }
    }

    pub(super) fn encode(text: &str) -> Vec<TokenId> {
        encode_with_pretok(text, bvocab::next_o200k_piece_end)
    }

    pub(crate) fn encode_cl100k(text: &str) -> Vec<TokenId> {
        encode_with_pretok(text, bvocab::next_cl100k_piece_end)
    }

    fn encode_with_pretok(text: &str, next_end: fn(&str, usize) -> usize) -> Vec<TokenId> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(text.len() / 2 + 1);
        let mut pos = 0usize;
        while pos < text.len() {
            let end = next_end(text, pos);
            let piece = &text[pos..end];
            if piece.is_ascii() {
                encode_ascii_chunk(piece.as_bytes(), &mut out);
            } else {
                let mut ascii_start: Option<usize> = None;
                for (offset, ch) in piece.char_indices() {
                    if ch.is_ascii() {
                        if ascii_start.is_none() {
                            ascii_start = Some(offset);
                        }
                    } else {
                        if let Some(s) = ascii_start.take() {
                            encode_ascii_chunk(&piece.as_bytes()[s..offset], &mut out);
                        }
                        let cp = ch as u32;
                        if (BMP_LOW_START..=BMP_LOW_END).contains(&cp) {
                            out.push(BMP_LOW_BASE + (cp - BMP_LOW_START));
                        } else if (BMP_HIGH_START..=BMP_HIGH_END).contains(&cp) {
                            out.push(BMP_HIGH_BASE + (cp - BMP_HIGH_START));
                        } else {
                            let mut buf = [0u8; 4];
                            for &b in ch.encode_utf8(&mut buf).as_bytes() {
                                out.push(b as TokenId);
                            }
                        }
                    }
                }
                if let Some(s) = ascii_start {
                    encode_ascii_chunk(&piece.as_bytes()[s..], &mut out);
                }
            }
            pos = end;
        }
        out
    }

    pub(super) fn decode(tokens: &[TokenId]) -> String {
        decode_with_delimiter(tokens, O200K_DELIMITER)
    }

    pub(crate) fn decode_cl100k(tokens: &[TokenId]) -> String {
        decode_with_delimiter(tokens, super::CL100K_DELIMITER)
    }

    fn decode_with_delimiter(tokens: &[TokenId], delimiter: TokenId) -> String {
        let mut raw = Vec::with_capacity(tokens.len() * 3);
        for &t in tokens {
            if t == delimiter {
                raw.extend_from_slice(b"<|endoftext|>");
            } else if (bvocab::DENSE_RANK_CAP..=super::multimodal::U24_TOKEN_MAX).contains(&t) {
                super::multimodal::ModalityTokenCodec::write_inspection_tag(t, &mut raw);
            } else if t < NUM3_BASE {
                raw.push(t as u8);
            } else if t < NUM2_BASE {
                let v = t - NUM3_BASE;
                raw.push(b'0' + (v / 100) as u8);
                raw.push(b'0' + ((v / 10) % 10) as u8);
                raw.push(b'0' + (v % 10) as u8);
            } else if t < ALPHA3_BASE {
                let v = t - NUM2_BASE;
                raw.push(b'0' + (v / 10) as u8);
                raw.push(b'0' + (v % 10) as u8);
            } else if t < ASCII2_BASE {
                let v = t - ALPHA3_BASE;
                raw.push(unalpha27(v / 729));
                raw.push(unalpha27((v / 27) % 27));
                raw.push(unalpha27(v % 27));
            } else if t < BMP_LOW_BASE {
                let v = t - ASCII2_BASE;
                raw.push(0x20 + (v / 96) as u8);
                raw.push(0x20 + (v % 96) as u8);
            } else if t < BMP_HIGH_BASE {
                let cp = BMP_LOW_START + (t - BMP_LOW_BASE);
                if let Some(ch) = char::from_u32(cp) {
                    let mut buf = [0u8; 4];
                    raw.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            } else if t < BMP_HIGH_LIMIT {
                let cp = BMP_HIGH_START + (t - BMP_HIGH_BASE);
                if let Some(ch) = char::from_u32(cp) {
                    let mut buf = [0u8; 4];
                    raw.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}

#[cfg(not(feature = "tiktoken"))]
enum ZeroDepO200kBackend {
    Bvocab(Box<bvocab::BvocabCodec>),
    PreTokFallback,
}

/// Real BPE tokenizer: OpenAI's `o200k_base`.
///
/// When compiled with `--features tiktoken`, this wraps `tiktoken-rs`'s `CoreBPE`
/// directly. In the default zero-dependency build (`--no-default-features`), it
/// loads an `o200k_base.bvocab` file discovered via `$BABELEA_BVOCAB_PATH` or
/// [`standard_bvocab_search_paths`], falling back to a lossless pure-Rust
/// `o200k_base` pre-tokenizer with [`O200K_DELIMITER`] when no `.bvocab` file is present.
pub struct O200kTokenizer {
    #[cfg(feature = "tiktoken")]
    bpe: std::sync::Arc<tiktoken_rs::CoreBPE>,
    #[cfg(not(feature = "tiktoken"))]
    backend: ZeroDepO200kBackend,
}

impl O200kTokenizer {
    /// Load the `o200k_base` BPE ranks. Returns `None` if loading fails.
    pub fn try_new() -> Option<Self> {
        #[cfg(feature = "tiktoken")]
        {
            static CACHED_O200K: OnceLock<Option<std::sync::Arc<tiktoken_rs::CoreBPE>>> =
                OnceLock::new();
            CACHED_O200K
                .get_or_init(|| tiktoken_rs::o200k_base().ok().map(std::sync::Arc::new))
                .as_ref()
                .map(|bpe| Self {
                    bpe: std::sync::Arc::clone(bpe),
                })
        }
        #[cfg(not(feature = "tiktoken"))]
        {
            if let Some(tok) = BvocabTokenizer::discover_o200k() {
                return Some(Self {
                    backend: ZeroDepO200kBackend::Bvocab(Box::new(tok.into_codec())),
                });
            }
            Some(Self {
                backend: ZeroDepO200kBackend::PreTokFallback,
            })
        }
    }

    /// Load the `o200k_base` BPE ranks, panicking on failure.
    pub fn new() -> Self {
        Self::try_new().expect("o200k_base BPE ranks load")
    }

    /// Returns `true` when backed by full `o200k_base` BPE ranks (either via
    /// `--features tiktoken` or a loaded `.bvocab` file).
    pub fn is_full_bpe(&self) -> bool {
        #[cfg(feature = "tiktoken")]
        {
            true
        }
        #[cfg(not(feature = "tiktoken"))]
        {
            matches!(self.backend, ZeroDepO200kBackend::Bvocab(_))
        }
    }
}

impl Default for O200kTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Tokenizer for O200kTokenizer {
    fn id(&self) -> &str {
        #[cfg(feature = "tiktoken")]
        {
            "o200k_base:1"
        }
        #[cfg(not(feature = "tiktoken"))]
        {
            match &self.backend {
                ZeroDepO200kBackend::Bvocab(c) => c.id(),
                ZeroDepO200kBackend::PreTokFallback => "o200k_base:bvocab-fallback",
            }
        }
    }

    fn encode_fact(&self, text: &str) -> TokenBlock {
        TokenBlock {
            tokens: self.encode_text(text),
        }
    }

    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        #[cfg(feature = "tiktoken")]
        {
            self.bpe.encode_ordinary(text)
        }
        #[cfg(not(feature = "tiktoken"))]
        {
            match &self.backend {
                ZeroDepO200kBackend::Bvocab(c) => c.encode_text(text),
                ZeroDepO200kBackend::PreTokFallback => zero_dep_bijective::encode(text),
            }
        }
    }

    /// Decode via the BPE ranks. The delimiter is a special token,
    /// and `CoreBPE::decode` resolves special tokens through its
    /// special-token decoder, so a serialized pack decodes with the
    /// literal text `<|endoftext|>` between fact blocks. If the whole
    /// sequence fails UTF-8 validation, fall back to decoding token
    /// by token and skipping the ones that fail on their own.
    fn decode(&self, tokens: &[TokenId]) -> String {
        #[cfg(feature = "tiktoken")]
        {
            decode_bpe_lossy(&self.bpe, tokens.to_vec())
        }
        #[cfg(not(feature = "tiktoken"))]
        {
            match &self.backend {
                ZeroDepO200kBackend::Bvocab(c) => c.decode(tokens),
                ZeroDepO200kBackend::PreTokFallback => zero_dep_bijective::decode(tokens),
            }
        }
    }

    /// `<|endoftext|>` (199999). Collision is structurally impossible:
    /// fact text goes through `encode_ordinary`, which never emits
    /// special tokens — not even when the literal text `<|endoftext|>`
    /// appears in a fact. And because the delimiter is a special token,
    /// BPE never merges across it, so concatenating independently
    /// tokenized blocks around it cannot create boundary merges either.
    fn delimiter(&self) -> TokenId {
        #[cfg(feature = "tiktoken")]
        {
            O200K_DELIMITER
        }
        #[cfg(not(feature = "tiktoken"))]
        {
            match &self.backend {
                ZeroDepO200kBackend::Bvocab(c) => c.delimiter(),
                ZeroDepO200kBackend::PreTokFallback => O200K_DELIMITER,
            }
        }
    }
}

#[cfg(feature = "tiktoken")]
fn decode_bpe_lossy(bpe: &tiktoken_rs::CoreBPE, ranks: Vec<tiktoken_rs::Rank>) -> String {
    match bpe.decode(ranks.clone()) {
        Ok(text) => text,
        Err(err) => {
            if err
                .to_string()
                .starts_with("Unable to decode into a valid UTF-8")
            {
                let mut raw = Vec::with_capacity(ranks.len() * 2);
                for bytes in bpe._decode_native_and_split(ranks) {
                    raw.extend_from_slice(&bytes);
                }
                return String::from_utf8_lossy(&raw).into_owned();
            }
            let mut raw = Vec::with_capacity(ranks.len() * 2);
            for t in ranks {
                match bpe.decode(vec![t]) {
                    Ok(s) => raw.extend_from_slice(s.as_bytes()),
                    Err(e)
                        if e.to_string()
                            .starts_with("Unable to decode into a valid UTF-8") =>
                    {
                        for bytes in bpe._decode_native_and_split(vec![t]) {
                            raw.extend_from_slice(&bytes);
                        }
                    }
                    Err(_) => {}
                }
            }
            String::from_utf8_lossy(&raw).into_owned()
        }
    }
}

/// Deterministic whitespace/hash tokenizer for tests and bring-up.
///
/// NOT a real BPE tokenizer: each whitespace-separated word maps to one
/// token id via FNV-1a. It exists so the pipeline structure can be
/// exercised end to end before a real tokenizer is bound.
pub struct NaiveTokenizer;

impl Tokenizer for NaiveTokenizer {
    fn id(&self) -> &str {
        "naive-fnv:0"
    }

    fn encode_fact(&self, text: &str) -> TokenBlock {
        TokenBlock {
            tokens: self.encode_text(text),
        }
    }

    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        text.split_whitespace()
            .map(|w| {
                // +1 keeps every real token off the reserved delimiter id 0.
                (fnv1a(w.as_bytes()) % (u32::MAX as u64 - 1)) as TokenId + 1
            })
            .collect()
    }

    /// Not invertible: tokens are word hashes, so the original text
    /// cannot be recovered. Returns one placeholder per token
    /// (`<tok:N>`, `<delimiter>` for the delimiter id), space-joined,
    /// so a pack's token structure stays inspectable.
    fn decode(&self, tokens: &[TokenId]) -> String {
        tokens
            .iter()
            .map(|&t| {
                if t == self.delimiter() {
                    "<delimiter>".to_string()
                } else {
                    format!("<tok:{t}>")
                }
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn delimiter(&self) -> TokenId {
        0
    }
}

/// Pluggable BPE tokenizer supporting any `.tiktoken`-format vocabulary file
/// (e.g., Qwen, Llama-3, cl100k_base, or custom domain BPE tables).
///
/// When `--features tiktoken` is enabled, this uses `tiktoken-rs::CoreBPE`.
/// In the default zero-dependency build, `.tiktoken` vocabularies are parsed
/// directly by the pure-Rust [`bvocab::BvocabCodec`].
pub struct PluggableBpeTokenizer {
    #[cfg(feature = "tiktoken")]
    id_str: String,
    #[cfg(feature = "tiktoken")]
    bpe: tiktoken_rs::CoreBPE,
    #[cfg(feature = "tiktoken")]
    delim: TokenId,
    #[cfg(not(feature = "tiktoken"))]
    inner: BvocabTokenizer,
}

impl PluggableBpeTokenizer {
    /// Convenience constructor for OpenAI's `cl100k_base` BPE vocabulary.
    ///
    /// With `--features tiktoken`, loads the embedded `tiktoken-rs` table.
    /// In zero-dependency mode, discovers `cl100k_base.bvocab` via
    /// [`BvocabTokenizer::discover_cl100k`].
    pub fn cl100k_base() -> Result<Self, String> {
        #[cfg(feature = "tiktoken")]
        {
            let bpe = tiktoken_rs::cl100k_base().map_err(|e| e.to_string())?;
            Ok(Self {
                id_str: "cl100k_base:tiktoken-rs".to_string(),
                bpe,
                delim: CL100K_DELIMITER,
            })
        }
        #[cfg(not(feature = "tiktoken"))]
        {
            BvocabTokenizer::discover_cl100k()
                .map(|inner| Self { inner })
                .ok_or_else(|| {
                    "cl100k_base requires either `--features tiktoken` or a `cl100k_base.bvocab` file"
                        .to_string()
                })
        }
    }

    /// Load a `.tiktoken`-formatted vocabulary string (`<base64_token> <rank>` per line).
    /// `delimiter_token` is registered as a dedicated special token at `max_rank + 1`.
    pub fn from_tiktoken_str(
        id: impl Into<String>,
        contents: &str,
        delimiter_token: &str,
        pattern: &str,
    ) -> Result<Self, String> {
        #[cfg(feature = "tiktoken")]
        {
            let mut encoder = std::collections::HashMap::new();
            let mut max_rank: tiktoken_rs::Rank = 0;
            for (lineno, line) in contents.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let mut parts = trimmed.split_whitespace();
                let b64 = parts
                    .next()
                    .ok_or_else(|| format!("line {}: missing base64 token", lineno + 1))?;
                let rank_str = parts
                    .next()
                    .ok_or_else(|| format!("line {}: missing rank", lineno + 1))?;
                let bytes = decode_base64(b64)
                    .ok_or_else(|| format!("line {}: invalid base64", lineno + 1))?;
                let rank: tiktoken_rs::Rank = rank_str
                    .parse()
                    .map_err(|_| format!("line {}: invalid rank '{rank_str}'", lineno + 1))?;
                if rank >= max_rank {
                    max_rank = rank
                        .checked_add(1)
                        .ok_or_else(|| format!("line {}: rank overflow ({rank})", lineno + 1))?;
                }
                encoder.insert(bytes, rank);
            }
            if encoder.is_empty() {
                return Err("empty .tiktoken vocabulary".to_string());
            }
            let mut special = std::collections::HashMap::new();
            special.insert(delimiter_token.to_string(), max_rank);
            let bpe = tiktoken_rs::CoreBPE::new(
                encoder.into_iter().collect(),
                special.into_iter().collect(),
                pattern,
            )
            .map_err(|e| format!("CoreBPE::new failed: {e}"))?;
            Ok(Self {
                id_str: id.into(),
                bpe,
                delim: max_rank as TokenId,
            })
        }
        #[cfg(not(feature = "tiktoken"))]
        {
            let _ = pattern;
            let mut entries = Vec::new();
            let mut max_rank: u32 = 0;
            for (lineno, line) in contents.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let mut parts = trimmed.split_whitespace();
                let b64 = parts
                    .next()
                    .ok_or_else(|| format!("line {}: missing base64 token", lineno + 1))?;
                let rank_str = parts
                    .next()
                    .ok_or_else(|| format!("line {}: missing rank", lineno + 1))?;
                let bytes = decode_base64(b64)
                    .ok_or_else(|| format!("line {}: invalid base64", lineno + 1))?;
                let rank: u32 = rank_str
                    .parse()
                    .map_err(|_| format!("line {}: invalid rank '{rank_str}'", lineno + 1))?;
                if rank >= max_rank {
                    max_rank = rank
                        .checked_add(1)
                        .ok_or_else(|| format!("line {}: rank overflow ({rank})", lineno + 1))?;
                }
                entries.push((bytes, rank));
            }
            if entries.is_empty() {
                return Err("empty .tiktoken vocabulary".to_string());
            }
            // Ensure full 256-byte fallback coverage if a minimal custom vocab only covers ASCII.
            let mut covered = [false; 256];
            for (piece, _) in &entries {
                if piece.len() == 1 {
                    covered[piece[0] as usize] = true;
                }
            }
            for (b, &is_covered) in covered.iter().enumerate() {
                if !is_covered {
                    entries.push((vec![b as u8], max_rank));
                    max_rank = max_rank
                        .checked_add(1)
                        .ok_or_else(|| "rank overflow adding single-byte fallback".to_string())?;
                }
            }
            let codec = bvocab::BvocabCodec::try_from_rank_entries(&entries, max_rank)
                .map_err(|e| e.to_string())?
                .with_id(id)
                .with_delimiter_text(delimiter_token)
                .with_pre_tokenizer(bvocab::PreTokenizerMode::RawBytes);
            Ok(Self {
                inner: BvocabTokenizer::from_codec(codec),
            })
        }
    }

    /// Load a `.tiktoken` vocabulary file from disk.
    pub fn from_tiktoken_file(
        id: impl Into<String>,
        path: &Path,
        delimiter_token: &str,
        pattern: &str,
    ) -> Result<Self, String> {
        let contents = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        Self::from_tiktoken_str(id, &contents, delimiter_token, pattern)
    }
}

impl Tokenizer for PluggableBpeTokenizer {
    fn id(&self) -> &str {
        #[cfg(feature = "tiktoken")]
        {
            &self.id_str
        }
        #[cfg(not(feature = "tiktoken"))]
        {
            self.inner.id()
        }
    }

    fn encode_fact(&self, text: &str) -> TokenBlock {
        TokenBlock {
            tokens: self.encode_text(text),
        }
    }

    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        #[cfg(feature = "tiktoken")]
        {
            self.bpe
                .encode_ordinary(text)
                .into_iter()
                .map(|t| t as TokenId)
                .collect()
        }
        #[cfg(not(feature = "tiktoken"))]
        {
            self.inner.encode_text(text)
        }
    }

    fn decode(&self, tokens: &[TokenId]) -> String {
        #[cfg(feature = "tiktoken")]
        {
            let ranks: Vec<tiktoken_rs::Rank> =
                tokens.iter().map(|&t| t as tiktoken_rs::Rank).collect();
            decode_bpe_lossy(&self.bpe, ranks)
        }
        #[cfg(not(feature = "tiktoken"))]
        {
            self.inner.decode(tokens)
        }
    }

    fn delimiter(&self) -> TokenId {
        #[cfg(feature = "tiktoken")]
        {
            self.delim
        }
        #[cfg(not(feature = "tiktoken"))]
        {
            self.inner.delimiter()
        }
    }
}

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let mut vals = Vec::with_capacity(input.len());
    let mut pad_count = 0usize;
    for b in input.bytes() {
        match b {
            b' ' | b'\t' | b'\r' | b'\n' => continue,
            b'=' => {
                pad_count += 1;
                if pad_count > 2 {
                    return None;
                }
            }
            _ => {
                if pad_count > 0 {
                    // Non-padding character after '=' is invalid Base64.
                    return None;
                }
                match b {
                    b'A'..=b'Z' => vals.push(b - b'A'),
                    b'a'..=b'z' => vals.push(b - b'a' + 26),
                    b'0'..=b'9' => vals.push(b - b'0' + 52),
                    b'+' => vals.push(62),
                    b'/' => vals.push(63),
                    _ => return None,
                }
            }
        }
    }
    if vals.len() % 4 == 1 {
        return None;
    }
    if pad_count > 0 && (vals.len() + pad_count) % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(vals.len() * 3 / 4);
    let mut i = 0;
    while i + 1 < vals.len() {
        let a = vals[i];
        let b = vals[i + 1];
        out.push((a << 2) | (b >> 4));
        if i + 2 < vals.len() {
            let c = vals[i + 2];
            out.push((b << 4) | (c >> 2));
            if i + 3 < vals.len() {
                let d = vals[i + 3];
                out.push((c << 6) | d);
            }
        }
        i += 4;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn o200k_delimiter_is_endoftext() {
        let tok = O200kTokenizer::new();
        assert_eq!(tok.delimiter(), 199_999);
    }

    #[test]
    fn o200k_delimiter_never_appears_inside_fact_blocks() {
        let tok = O200kTokenizer::new();
        // "!" is o200k token id 0 — the old delimiter — and the literal
        // text "<|endoftext|>" must also stay ordinary text: neither
        // may produce the delimiter inside a block.
        for text in [
            "Hello! World!",
            "the literal text <|endoftext|> appears in this fact",
            "Wow!!! <|endoftext|> !!!",
            "an ordinary fact with no specials at all",
        ] {
            let block = tok.encode_fact(text);
            assert!(
                !block.tokens.contains(&tok.delimiter()),
                "delimiter leaked into block for {text:?}: {:?}",
                block.tokens
            );
        }
    }

    #[test]
    fn o200k_decode_roundtrips_fact_text() {
        let tok = O200kTokenizer::new();
        let text = "Ent0 likes Bev0 daily special";
        let block = tok.encode_fact(text);
        assert_eq!(tok.decode(&block.tokens), text);
    }

    #[test]
    fn o200k_decode_renders_delimiter_as_endoftext() {
        let tok = O200kTokenizer::new();
        let mut tokens = tok.encode_text("first fact");
        tokens.push(tok.delimiter());
        tokens.extend(tok.encode_text("second fact"));
        assert_eq!(tok.decode(&tokens), "first fact<|endoftext|>second fact");
    }

    #[test]
    fn naive_decode_is_placeholder_per_token() {
        let tok = NaiveTokenizer;
        let block = tok.encode_fact("some fact");
        let decoded = tok.decode(&block.tokens);
        assert_eq!(decoded.split(' ').count(), block.tokens.len());
        assert!(decoded.starts_with("<tok:"));
        let with_delim = tok.decode(&[block.tokens[0], tok.delimiter(), block.tokens[1]]);
        assert!(with_delim.contains("<delimiter>"));
    }

    #[test]
    fn naive_delimiter_is_zero_and_unreachable() {
        let tok = NaiveTokenizer;
        assert_eq!(tok.delimiter(), 0);
        let block = tok.encode_fact("some fact text here");
        assert!(!block.tokens.contains(&tok.delimiter()));
    }

    #[test]
    fn pluggable_bpe_loads_custom_tiktoken_vocab() {
        #[cfg(feature = "tiktoken")]
        {
            let cl = PluggableBpeTokenizer::cl100k_base().unwrap();
            let toks = cl.encode_text("Babelea token-space pack");
            assert!(!toks.is_empty());
            assert_eq!(cl.decode(&toks), "Babelea token-space pack");
            assert!(!toks.contains(&cl.delimiter()));
        }

        // Minimal custom .tiktoken vocab (single ASCII bytes 'a'..'z' + space + 'ab' merge).
        let mut vocab = String::new();
        let b64_chars = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let b64_enc = |bytes: &[u8]| -> String {
            let mut s = String::new();
            let mut i = 0;
            while i < bytes.len() {
                let b0 = bytes[i];
                let b1 = if i + 1 < bytes.len() { bytes[i + 1] } else { 0 };
                let b2 = if i + 2 < bytes.len() { bytes[i + 2] } else { 0 };
                s.push(b64_chars[(b0 >> 2) as usize] as char);
                s.push(b64_chars[(((b0 & 3) << 4) | (b1 >> 4)) as usize] as char);
                if i + 1 < bytes.len() {
                    s.push(b64_chars[(((b1 & 0xf) << 2) | (b2 >> 6)) as usize] as char);
                } else {
                    s.push('=');
                }
                if i + 2 < bytes.len() {
                    s.push(b64_chars[(b2 & 0x3f) as usize] as char);
                } else {
                    s.push('=');
                }
                i += 3;
            }
            s
        };
        for byte in 0u8..=127u8 {
            vocab.push_str(&format!("{} {}\n", b64_enc(&[byte]), byte));
        }
        vocab.push_str(&format!("{} 128\n", b64_enc(b"ab")));
        let custom = PluggableBpeTokenizer::from_tiktoken_str(
            "custom-mini:1",
            &vocab,
            "<|sep|>",
            r"\S+|\s+",
        )
        .unwrap();
        let enc = custom.encode_text("ab c");
        assert_eq!(custom.decode(&enc), "ab c");
        assert!(enc.contains(&128));
    }

    #[test]
    fn bvocab_tokenizer_roundtrips_bytes_and_search_paths() {
        let mut entries: Vec<(Vec<u8>, u32)> =
            (0u32..=255u32).map(|b| (vec![b as u8], b)).collect();
        entries.push((b"Babelea".to_vec(), 256));
        let codec = bvocab::BvocabCodec::from_rank_entries(&entries, O200K_DELIMITER)
            .with_id("test-bvocab:1")
            .with_delimiter_text("<|endoftext|>");
        let raw = codec.to_bvocab_bytes();
        let tok = BvocabTokenizer::from_bytes(&raw).expect("parse bvocab bytes");
        assert_eq!(tok.id(), "test-bvocab:1");
        assert_eq!(tok.delimiter(), O200K_DELIMITER);
        let ids = tok.encode_text("Babelea zero-dep!");
        assert!(ids.contains(&256));
        assert_eq!(tok.decode(&ids), "Babelea zero-dep!");

        let paths = standard_bvocab_search_paths(DEFAULT_O200K_BVOCAB_FILENAME);
        assert!(!paths.is_empty());
        assert!(paths
            .iter()
            .any(|p| p.ends_with(DEFAULT_O200K_BVOCAB_FILENAME)));
        // CWD relative paths must not appear in implicit search paths.
        assert!(!paths.contains(&PathBuf::from(DEFAULT_O200K_BVOCAB_FILENAME)));
        assert!(!paths.contains(&PathBuf::from(".babelea").join(DEFAULT_O200K_BVOCAB_FILENAME)));
    }

    #[test]
    fn discover_o200k_and_cl100k_reject_cross_model_bvocab() {
        let dir =
            std::env::temp_dir().join(format!("babelea_tok_cross_model_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let base_entries: Vec<(Vec<u8>, u32)> =
            (0u32..=255u32).map(|b| (vec![b as u8], b)).collect();
        let o200k_codec = bvocab::BvocabCodec::from_rank_entries(&base_entries, O200K_DELIMITER)
            .with_id("o200k_base:test")
            .with_delimiter_text("<|endoftext|>")
            .with_pre_tokenizer(bvocab::PreTokenizerMode::O200k);
        let cl100k_codec = bvocab::BvocabCodec::from_rank_entries(&base_entries, CL100K_DELIMITER)
            .with_id("cl100k_base:test")
            .with_delimiter_text("<|endoftext|>")
            .with_pre_tokenizer(bvocab::PreTokenizerMode::Cl100k);

        let o200k_tok = BvocabTokenizer::from_codec(o200k_codec.clone());
        let cl100k_tok = BvocabTokenizer::from_codec(cl100k_codec.clone());
        assert!(o200k_tok.matches_o200k());
        assert!(!o200k_tok.matches_cl100k());
        assert!(cl100k_tok.matches_cl100k());
        assert!(!cl100k_tok.matches_o200k());

        let cl_path = dir.join("cl100k_base.bvocab");
        let o2_path = dir.join("o200k_base.bvocab");
        std::fs::write(&cl_path, cl100k_codec.to_bvocab_bytes()).unwrap();
        std::fs::write(&o2_path, o200k_codec.to_bvocab_bytes()).unwrap();

        let prev = std::env::var_os(BVOCAB_ENV_VAR);
        std::env::set_var(BVOCAB_ENV_VAR, &cl_path);
        assert!(
            BvocabTokenizer::discover_o200k()
                .map(|t| t.matches_o200k())
                .unwrap_or(true),
            "discover_o200k must never return a cl100k vocabulary"
        );
        let got_cl = BvocabTokenizer::discover_cl100k().expect("discover cl100k from env");
        assert!(got_cl.matches_cl100k());

        std::env::set_var(BVOCAB_ENV_VAR, &o2_path);
        assert!(
            BvocabTokenizer::discover_cl100k()
                .map(|t| t.matches_cl100k())
                .unwrap_or(true),
            "discover_cl100k must never return an o200k vocabulary"
        );
        let got_o2 = BvocabTokenizer::discover_o200k().expect("discover o200k from env");
        assert!(got_o2.matches_o200k());

        if let Some(v) = prev {
            std::env::set_var(BVOCAB_ENV_VAR, v);
        } else {
            std::env::remove_var(BVOCAB_ENV_VAR);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn o200k_roundtrips_hangul_cyrillic_greek_and_emoji() {
        let tok = O200kTokenizer::new();
        for sample in [
            "서울은 대한민국의 수도입니다.",
            "Москва является столицей России.",
            "Αθήνα είναι η πρωτεύουσα της Ελλάδας.",
            "Café résumé naïve 🚀✨",
        ] {
            let ids = tok.encode_text(sample);
            assert!(!ids.contains(&tok.delimiter()));
            assert_eq!(tok.decode(&ids), sample);
        }
    }
}

pub mod acoustic_rvq;
pub mod bvocab;
pub mod multimodal;
pub mod paged_backing;
pub mod simd_kernels;
pub mod spatial_morton;
pub mod video_motion;
pub mod video_pts;

pub use bvocab::DENSE_RANK_CAP;
pub use multimodal::{ModalityPlane, ModalityTokenCodec};
pub mod suffix_drafter;
