//! Phase 14 (Sub-Issue #94): Zero-allocation C-ABI / FFI bridge for real LLM decoders.
//!
//! Exposes `extern "C"` handles and sampling-loop functions for `llama.cpp`, `vLLM`,
//! and `Babelea-Minidora`:
//! - [`babelea_draft_propose`]: sub-microsecond model-free speculative continuation draft
//!   tree builder backed by [`crate::serialize::draft_tree`].
//! - [`babelea_dfa_vocab_mask`]: 25,000-byte (`3,125 x u64`) allowed-vocabulary bitmask
//!   DFA backed by [`crate::serialize::dfa_mask`].
//!
//! All FFI entry points enforce strict fail-closed null-pointer, zero-length, and
//! buffer-capacity checks, write directly into caller-owned fixed buffers without
//! heap allocation on the hot path, and wrap execution in [`std::panic::catch_unwind`]
//! so no Rust panic can ever unwind across the C ABI boundary.

use crate::serialize::dfa_mask::{
    DfaState, GroundedDecodingDfa, GroundedSpanInput, VocabBitmask200k, VOCAB_200K_BYTES,
    VOCAB_200K_SIZE, VOCAB_200K_WORDS,
};
use crate::serialize::draft_tree::{
    build_continuation_draft_tree_into, build_projected_continuation_draft_tree_into,
    ContinuationDraftTree, DraftTreeArena, DraftTreeConfig, ModalityProjectionRule,
    ModalityVocabProjection, MAX_PROJECTION_RULES, MAX_TREE_NODES,
};
use crate::fact::{TokenBlock, TokenId};
use crate::tokenizer::{
    O200kTokenizer, PluggableBpeTokenizer, Tokenizer, CL100K_DELIMITER, O200K_DELIMITER,
};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::OnceLock;

/// Operation succeeded.
pub const BABELEA_OK: i32 = 0;
/// A required pointer argument was null.
pub const BABELEA_ERR_NULL_PTR: i32 = -1;
/// A required length or capacity argument was zero or invalid.
pub const BABELEA_ERR_INVALID_LEN: i32 = -2;
/// Caller-provided output buffer is too small for the result (fail-closed, zero partial writes).
pub const BABELEA_ERR_BUFFER_TOO_SMALL: i32 = -3;
/// Invalid [`DfaState`] discriminant passed across FFI.
pub const BABELEA_ERR_INVALID_STATE: i32 = -4;
/// Invalid UTF-8 byte sequence in span metadata.
pub const BABELEA_ERR_INVALID_UTF8: i32 = -5;
/// Internal arena or handle capacity limit exceeded.
pub const BABELEA_ERR_CAPACITY_EXCEEDED: i32 = -6;
/// An unexpected panic was caught at the FFI boundary.
pub const BABELEA_ERR_INTERNAL_PANIC: i32 = -7;
/// A token ID was unmapped by the active [`BabeleaProjectionHandle`] (fail-closed).
pub const BABELEA_ERR_UNMAPPED_TOKEN: i32 = -8;

/// Maximum number of contiguous modality projection rules per [`BabeleaProjectionHandle`].
pub const BABELEA_MAX_PROJECTION_RULES: usize = MAX_PROJECTION_RULES;

/// Number of `u64` words in a 200k vocabulary bitmask (`3125`).
pub const BABELEA_VOCAB_200K_WORDS: usize = VOCAB_200K_WORDS;
/// Vocabulary size covered by the bitmask (`200,000`).
pub const BABELEA_VOCAB_200K_SIZE: usize = VOCAB_200K_SIZE;
/// Byte size of the 200k vocabulary bitmask (`25,000`).
pub const BABELEA_VOCAB_200K_BYTES: usize = VOCAB_200K_BYTES;
/// Maximum number of nodes emitted in a single continuation draft tree (`128`).
pub const BABELEA_MAX_TREE_NODES: usize = MAX_TREE_NODES;

/// DFA state: unconstrained prose outside factual slots.
pub const BABELEA_DFA_FREE_PROSE: u32 = 0;
/// DFA state: constrained span citation tag slot (`#s0`, `[#s1]`, ...).
pub const BABELEA_DFA_SPAN_TAG_CITATION: u32 = 1;
/// DFA state: verbatim evidence quote slot.
pub const BABELEA_DFA_VERBATIM_QUOTE: u32 = 2;
/// DFA state: grounded numeric, unit, date, or technical identifier slot.
pub const BABELEA_DFA_GROUNDED_NUMERIC_OR_IDENTIFIER: u32 = 3;

/// Tokenizer profile for [`babelea_dfa_handle_new_bounded`]: OpenAI `o200k_base`
/// (delimiter `199_999`; requires `decoder_vocab_size >= 200_000`).
pub const BABELEA_TOKENIZER_O200K: u32 = 0;
/// Tokenizer profile for [`babelea_dfa_handle_new_bounded`]: OpenAI `cl100k_base`
/// (delimiter `100_257`; requires `100_258 <= decoder_vocab_size <= 199_999`).
pub const BABELEA_TOKENIZER_CL100K: u32 = 1;

/// C-ABI configuration for [`babelea_draft_propose`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BabeleaDraftConfig {
    /// Minimum suffix length (`2..=8`).
    pub min_suffix_len: u32,
    /// Maximum suffix length (`min_suffix_len..=8`).
    pub max_suffix_len: u32,
    /// Maximum continuation depth (`1..=16`).
    pub max_depth: u32,
    /// Maximum branching factor per node (`1..=4`).
    pub max_branch: u32,
    /// Maximum total nodes emitted (`1..=128`).
    pub max_nodes: u32,
}

impl Default for BabeleaDraftConfig {
    fn default() -> Self {
        let d = DraftTreeConfig::default();
        Self {
            min_suffix_len: d.min_suffix_len as u32,
            max_suffix_len: d.max_suffix_len as u32,
            max_depth: d.max_depth as u32,
            max_branch: d.max_branch as u32,
            max_nodes: d.max_nodes as u32,
        }
    }
}

impl From<BabeleaDraftConfig> for DraftTreeConfig {
    #[inline]
    fn from(c: BabeleaDraftConfig) -> Self {
        DraftTreeConfig::default()
            .with_suffix_window(c.min_suffix_len as usize, c.max_suffix_len as usize)
            .with_max_depth(c.max_depth as usize)
            .with_max_branch(c.max_branch as usize)
            .with_max_nodes(c.max_nodes as usize)
    }
}

/// C-ABI representation of one candidate draft continuation tree node.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BabeleaDraftNode {
    /// Candidate BPE token ID.
    pub token: u32,
    /// Parent index in the output array, or `-1` for depth-1 root children.
    pub parent: i16,
    /// 1-based continuation depth (`1..=16`).
    pub depth: u8,
    /// Reserved alignment padding (always `0`).
    pub reserved: u8,
    /// Number of matching evidence occurrences supporting this prefix path.
    pub support_count: u16,
    /// 0-based ordinal of the primary supporting evidence fact.
    pub source_fact_ord: u16,
}

/// C-ABI descriptor for one grounded evidence span passed to [`babelea_dfa_handle_new`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BabeleaSpanInput {
    /// Pointer to UTF-8 span identifier bytes (e.g. `"#s0"`).
    pub span_id_ptr: *const u8,
    /// Byte length of `span_id_ptr`.
    pub span_id_len: usize,
    /// Pointer to pre-encoded BPE `u32` token IDs for this span.
    pub tokens_ptr: *const u32,
    /// Number of `u32` tokens in `tokens_ptr`.
    pub tokens_len: usize,
    /// Pointer to UTF-8 verbatim text bytes for this span.
    pub verbatim_ptr: *const u8,
    /// Byte length of `verbatim_ptr`.
    pub verbatim_len: usize,
}

/// Opaque FFI handle owning a [`DraftTreeArena`] for speculative draft tree proposals.
pub struct BabeleaDraftHandle {
    arena: DraftTreeArena,
}

impl BabeleaDraftHandle {
    /// Construct a handle directly from an existing [`DraftTreeArena`].
    pub fn from_arena(arena: DraftTreeArena) -> Self {
        Self { arena }
    }

    /// Borrow the inner [`DraftTreeArena`].
    pub fn arena(&self) -> &DraftTreeArena {
        &self.arena
    }
}

/// Opaque FFI handle owning a pre-indexed [`GroundedDecodingDfa`].
pub struct BabeleaDfaHandle {
    dfa: GroundedDecodingDfa,
}

impl BabeleaDfaHandle {
    /// Construct a handle directly from an existing [`GroundedDecodingDfa`].
    pub fn from_dfa(dfa: GroundedDecodingDfa) -> Self {
        Self { dfa }
    }

    /// Borrow the inner [`GroundedDecodingDfa`].
    pub fn dfa(&self) -> &GroundedDecodingDfa {
        &self.dfa
    }
}

fn shared_o200k_tokenizer() -> Option<&'static O200kTokenizer> {
    static TOK: OnceLock<Option<O200kTokenizer>> = OnceLock::new();
    TOK.get_or_init(O200kTokenizer::try_new).as_ref()
}

enum FfiCl100kTokenizer {
    Pluggable(Box<PluggableBpeTokenizer>),
    #[cfg(not(feature = "tiktoken"))]
    Fallback,
}

impl Tokenizer for FfiCl100kTokenizer {
    fn id(&self) -> &str {
        match self {
            Self::Pluggable(t) => t.id(),
            #[cfg(not(feature = "tiktoken"))]
            Self::Fallback => "cl100k_base:bvocab-fallback",
        }
    }

    fn encode_fact(&self, text: &str) -> TokenBlock {
        TokenBlock {
            tokens: self.encode_text(text),
        }
    }

    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        match self {
            Self::Pluggable(t) => t.encode_text(text),
            #[cfg(not(feature = "tiktoken"))]
            Self::Fallback => crate::tokenizer::zero_dep_bijective::encode_cl100k(text),
        }
    }

    fn decode(&self, tokens: &[TokenId]) -> String {
        match self {
            Self::Pluggable(t) => t.decode(tokens),
            #[cfg(not(feature = "tiktoken"))]
            Self::Fallback => crate::tokenizer::zero_dep_bijective::decode_cl100k(tokens),
        }
    }

    fn delimiter(&self) -> TokenId {
        match self {
            Self::Pluggable(t) => t.delimiter(),
            #[cfg(not(feature = "tiktoken"))]
            Self::Fallback => CL100K_DELIMITER,
        }
    }
}

fn shared_cl100k_tokenizer() -> Option<&'static FfiCl100kTokenizer> {
    static TOK: OnceLock<Option<FfiCl100kTokenizer>> = OnceLock::new();
    TOK.get_or_init(|| {
        if let Ok(t) = PluggableBpeTokenizer::cl100k_base() {
            return Some(FfiCl100kTokenizer::Pluggable(Box::new(t)));
        }
        #[cfg(not(feature = "tiktoken"))]
        {
            Some(FfiCl100kTokenizer::Fallback)
        }
        #[cfg(feature = "tiktoken")]
        {
            None
        }
    })
    .as_ref()
}

unsafe fn parse_ffi_spans(
    spans: *const BabeleaSpanInput,
    spans_len: usize,
) -> Option<Vec<GroundedSpanInput>> {
    if spans.is_null() || spans_len == 0 || exceeds_max_slice_len::<BabeleaSpanInput>(spans_len) {
        return None;
    }
    let raw_spans = unsafe { slice::from_raw_parts(spans, spans_len) };
    let mut rust_spans = Vec::with_capacity(spans_len);
    for s in raw_spans {
        if s.span_id_ptr.is_null()
            || s.tokens_ptr.is_null()
            || s.verbatim_ptr.is_null()
            || s.span_id_len == 0
            || s.tokens_len == 0
            || s.verbatim_len == 0
            || exceeds_max_slice_len::<u8>(s.span_id_len)
            || exceeds_max_slice_len::<u32>(s.tokens_len)
            || exceeds_max_slice_len::<u8>(s.verbatim_len)
        {
            return None;
        }
        let sid_bytes = unsafe { slice::from_raw_parts(s.span_id_ptr, s.span_id_len) };
        let tok_slice = unsafe { slice::from_raw_parts(s.tokens_ptr, s.tokens_len) };
        let text_bytes = unsafe { slice::from_raw_parts(s.verbatim_ptr, s.verbatim_len) };

        let sid_str = std::str::from_utf8(sid_bytes).ok()?;
        let text_str = std::str::from_utf8(text_bytes).ok()?;
        rust_spans.push(GroundedSpanInput::new(sid_str, tok_slice.to_vec(), text_str));
    }
    Some(rust_spans)
}

#[inline]
fn decode_dfa_state(raw: u32) -> Option<DfaState> {
    match raw {
        BABELEA_DFA_FREE_PROSE => Some(DfaState::FreeProse),
        BABELEA_DFA_SPAN_TAG_CITATION => Some(DfaState::SpanTagCitation),
        BABELEA_DFA_VERBATIM_QUOTE => Some(DfaState::VerbatimQuote),
        BABELEA_DFA_GROUNDED_NUMERIC_OR_IDENTIFIER => Some(DfaState::GroundedNumericOrIdentifier),
        _ => None,
    }
}

#[inline]
fn exceeds_max_slice_len<T>(len: usize) -> bool {
    len > (isize::MAX as usize) / std::mem::size_of::<T>()
}

/// Allocate a new empty [`BabeleaDraftHandle`].
///
/// The caller owns the returned pointer and must release it with [`babelea_draft_handle_free`].
/// Returns null if an unexpected internal panic occurs.
#[no_mangle]
pub extern "C" fn babelea_draft_handle_new() -> *mut BabeleaDraftHandle {
    catch_unwind(|| Box::into_raw(Box::new(BabeleaDraftHandle { arena: DraftTreeArena::new() })))
        .unwrap_or(std::ptr::null_mut())
}

/// Free a [`BabeleaDraftHandle`] previously returned by [`babelea_draft_handle_new`].
///
/// Passing a null pointer is a safe no-op.
///
/// # Safety
/// `handle` must be either null or a valid, non-freed pointer returned by
/// [`babelea_draft_handle_new`], and must not be accessed concurrently or used after freeing.
#[no_mangle]
pub unsafe extern "C" fn babelea_draft_handle_free(handle: *mut BabeleaDraftHandle) {
    if handle.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `handle` came from `Box::into_raw` and is uniquely owned.
        drop(unsafe { Box::from_raw(handle) });
    }));
}

/// Clear all indexed facts from a [`BabeleaDraftHandle`] without deallocating internal tables.
///
/// # Safety
/// `handle` must be null or a valid, uniquely-accessible pointer returned by
/// [`babelea_draft_handle_new`].
#[no_mangle]
pub unsafe extern "C" fn babelea_draft_handle_clear(handle: *mut BabeleaDraftHandle) -> i32 {
    if handle.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Non-null handle guaranteed valid and uniquely borrowed by caller.
        let h = unsafe { &mut *handle };
        h.arena.clear();
        BABELEA_OK
    }))
    .unwrap_or(BABELEA_ERR_INTERNAL_PANIC)
}

/// Index a pre-tokenized evidence fact slice into a [`BabeleaDraftHandle`].
///
/// Returns [`BABELEA_OK`] on success, or a negative error code on null pointers,
/// zero length, or capacity overflow.
///
/// # Safety
/// - `handle` must be null or a valid, uniquely-accessible pointer returned by
///   [`babelea_draft_handle_new`].
/// - When `tokens` is non-null and `len > 0`, `tokens` must point to at least `len`
///   properly aligned, initialized `u32` values.
#[no_mangle]
pub unsafe extern "C" fn babelea_draft_handle_push_fact(
    handle: *mut BabeleaDraftHandle,
    tokens: *const u32,
    len: usize,
) -> i32 {
    if handle.is_null() || tokens.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    if len == 0 || exceeds_max_slice_len::<u32>(len) {
        return BABELEA_ERR_INVALID_LEN;
    }
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Non-null pointers and valid `len` guaranteed by caller contract.
        let h = unsafe { &mut *handle };
        let toks = unsafe { slice::from_raw_parts(tokens, len) };
        match h.arena.push_fact_tokens(toks) {
            Some(_) => BABELEA_OK,
            None => BABELEA_ERR_CAPACITY_EXCEEDED,
        }
    }))
    .unwrap_or(BABELEA_ERR_INTERNAL_PANIC)
}

/// Propose a speculative continuation draft tree directly into a caller-owned fixed buffer
/// with zero heap allocations.
///
/// If `cfg` is null, [`DraftTreeConfig::default`] is used.
/// If the generated tree exceeds `out_capacity`, this function fails closed with
/// [`BABELEA_ERR_BUFFER_TOO_SMALL`] and writes `*out_written = 0` without writing past
/// `out_nodes`.
///
/// # Safety
/// - `handle` must be null or a valid pointer to a [`BabeleaDraftHandle`].
/// - `prefix_tokens` must be null or point to `prefix_len` initialized `u32` values.
/// - `cfg` must be null or point to a valid [`BabeleaDraftConfig`].
/// - `out_nodes` must be null or point to writable storage for `out_capacity`
///   [`BabeleaDraftNode`] elements.
/// - `out_written` must be null or point to a valid writable `usize`.
#[no_mangle]
pub unsafe extern "C" fn babelea_draft_propose(
    handle: *const BabeleaDraftHandle,
    prefix_tokens: *const u32,
    prefix_len: usize,
    cfg: *const BabeleaDraftConfig,
    out_nodes: *mut BabeleaDraftNode,
    out_capacity: usize,
    out_written: *mut usize,
) -> i32 {
    if out_written.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    // Fail-closed initialization before validating remaining arguments.
    // SAFETY: `out_written` was just verified non-null and is writable per caller contract.
    unsafe {
        *out_written = 0;
    }
    if handle.is_null() || prefix_tokens.is_null() || out_nodes.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    if prefix_len == 0
        || out_capacity == 0
        || exceeds_max_slice_len::<u32>(prefix_len)
        || exceeds_max_slice_len::<BabeleaDraftNode>(out_capacity)
    {
        return BABELEA_ERR_INVALID_LEN;
    }

    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: All pointers have been checked non-null and bounded by caller lengths.
        let h = unsafe { &*handle };
        let prefix = unsafe { slice::from_raw_parts(prefix_tokens, prefix_len) };
        let rust_cfg = if cfg.is_null() {
            DraftTreeConfig::default()
        } else {
            DraftTreeConfig::from(unsafe { *cfg })
        };

        let mut tree = ContinuationDraftTree::empty();
        build_continuation_draft_tree_into(&h.arena, prefix, &rust_cfg, &mut tree);

        let count = tree.len();
        if count > out_capacity {
            return BABELEA_ERR_BUFFER_TOO_SMALL;
        }

        for (i, src) in tree.nodes().iter().enumerate() {
            let node = BabeleaDraftNode {
                token: src.token,
                parent: src.parent,
                depth: src.depth,
                reserved: 0,
                support_count: src.support_count,
                source_fact_ord: src.source_fact_ord,
            };
            // SAFETY: `i < count <= out_capacity` and `out_nodes` points to writable storage
            // for `out_capacity` elements. Writing via raw pointer avoids creating a `&mut`
            // slice over uninitialized caller memory.
            unsafe {
                out_nodes.add(i).write_unaligned(node);
            }
        }
        unsafe {
            *out_written = count;
        }
        BABELEA_OK
    }))
    .unwrap_or(BABELEA_ERR_INTERNAL_PANIC)
}

/// Build a [`BabeleaDfaHandle`] from an array of [`BabeleaSpanInput`] descriptors using
/// the built-in `o200k_base` BPE tokenizer.
///
/// Fails closed and returns null if `spans` is null, `spans_len == 0`, any span has null
/// pointers or zero length, or any UTF-8 string is invalid.
///
/// # Safety
/// - When `spans` is non-null and `spans_len > 0`, `spans` must point to `spans_len`
///   initialized [`BabeleaSpanInput`] structs whose inner pointers are valid for their
///   respective lengths.
#[no_mangle]
pub unsafe extern "C" fn babelea_dfa_handle_new(
    spans: *const BabeleaSpanInput,
    spans_len: usize,
) -> *mut BabeleaDfaHandle {
    if spans.is_null() || spans_len == 0 || exceeds_max_slice_len::<BabeleaSpanInput>(spans_len) {
        return std::ptr::null_mut();
    }
    catch_unwind(AssertUnwindSafe(|| {
        let Some(tok) = shared_o200k_tokenizer() else {
            return std::ptr::null_mut();
        };
        // SAFETY: `spans` is non-null and valid for `spans_len` items per caller contract.
        let raw_spans = unsafe { slice::from_raw_parts(spans, spans_len) };
        let mut rust_spans = Vec::with_capacity(spans_len);
        for s in raw_spans {
            if s.span_id_ptr.is_null()
                || s.tokens_ptr.is_null()
                || s.verbatim_ptr.is_null()
                || s.span_id_len == 0
                || s.tokens_len == 0
                || s.verbatim_len == 0
                || exceeds_max_slice_len::<u8>(s.span_id_len)
                || exceeds_max_slice_len::<u32>(s.tokens_len)
                || exceeds_max_slice_len::<u8>(s.verbatim_len)
            {
                return std::ptr::null_mut();
            }
            // SAFETY: Non-null pointers and lengths verified above.
            let sid_bytes = unsafe { slice::from_raw_parts(s.span_id_ptr, s.span_id_len) };
            let tok_slice = unsafe { slice::from_raw_parts(s.tokens_ptr, s.tokens_len) };
            let text_bytes = unsafe { slice::from_raw_parts(s.verbatim_ptr, s.verbatim_len) };

            let Ok(sid_str) = std::str::from_utf8(sid_bytes) else {
                return std::ptr::null_mut();
            };
            let Ok(text_str) = std::str::from_utf8(text_bytes) else {
                return std::ptr::null_mut();
            };
            rust_spans.push(GroundedSpanInput::new(sid_str, tok_slice.to_vec(), text_str));
        }

        let dfa = GroundedDecodingDfa::build(tok, &rust_spans);
        Box::into_raw(Box::new(BabeleaDfaHandle { dfa }))
    }))
    .unwrap_or(std::ptr::null_mut())
}

/// Free a [`BabeleaDfaHandle`] previously returned by [`babelea_dfa_handle_new`].
///
/// Passing a null pointer is a safe no-op.
///
/// # Safety
/// `handle` must be either null or a valid, non-freed pointer returned by
/// [`babelea_dfa_handle_new`], and must not be accessed concurrently or used after freeing.
#[no_mangle]
pub unsafe extern "C" fn babelea_dfa_handle_free(handle: *mut BabeleaDfaHandle) {
    if handle.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `handle` came from `Box::into_raw` and is uniquely owned.
        drop(unsafe { Box::from_raw(handle) });
    }));
}

/// Populate a caller-owned 25,000-byte (`3,125 x u64`) allowed-vocabulary bitmask for the
/// given DFA `state` and `recent_tokens` with zero heap allocations.
///
/// `out_words_len` must be at least [`BABELEA_VOCAB_200K_WORDS`] (`3,125`); otherwise this
/// function fails closed with [`BABELEA_ERR_BUFFER_TOO_SMALL`] without touching
/// `out_mask_words`.
///
/// # Safety
/// - `handle` must be null or a valid pointer to a [`BabeleaDfaHandle`].
/// - When `recent_len > 0`, `recent_tokens` must be non-null and point to `recent_len`
///   initialized `u32` values.
/// - `out_mask_words` must be null or point to writable storage for at least `out_words_len`
///   `u64` words.
#[no_mangle]
pub unsafe extern "C" fn babelea_dfa_vocab_mask(
    handle: *const BabeleaDfaHandle,
    state: u32,
    recent_tokens: *const u32,
    recent_len: usize,
    out_mask_words: *mut u64,
    out_words_len: usize,
) -> i32 {
    if handle.is_null() || out_mask_words.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    if recent_len > 0 && recent_tokens.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    if exceeds_max_slice_len::<u32>(recent_len) || exceeds_max_slice_len::<u64>(out_words_len) {
        return BABELEA_ERR_INVALID_LEN;
    }
    if out_words_len < VOCAB_200K_WORDS {
        return BABELEA_ERR_BUFFER_TOO_SMALL;
    }
    let Some(dfa_state) = decode_dfa_state(state) else {
        return BABELEA_ERR_INVALID_STATE;
    };

    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Non-null pointers and lengths verified above.
        let h = unsafe { &*handle };
        let recent = if recent_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(recent_tokens, recent_len) }
        };

        // Zero-copy, zero-allocation fast path when `out_mask_words` is 8-byte aligned.
        if (out_mask_words as usize) % std::mem::align_of::<VocabBitmask200k>() == 0 {
            // SAFETY: `VocabBitmask200k` is `#[repr(C)]` containing solely `[u64; 3125]`,
            // `out_words_len >= 3125`, and alignment was verified above. Zero-initializing via
            // `write_bytes` before forming `&mut VocabBitmask200k` ensures no Rust reference
            // ever observes uninitialized caller memory.
            unsafe {
                std::ptr::write_bytes(out_mask_words, 0, VOCAB_200K_WORDS);
                let out_mask = &mut *(out_mask_words as *mut VocabBitmask200k);
                h.dfa
                    .compute_allowed_vocab_bitmask(dfa_state, recent, out_mask);
            }
        } else {
            let mut stack_mask = VocabBitmask200k::new_empty();
            h.dfa
                .compute_allowed_vocab_bitmask(dfa_state, recent, &mut stack_mask);
            // SAFETY: `out_mask_words` is non-null and writable for >= VOCAB_200K_BYTES bytes;
            // copying as `u8` avoids the `u64` alignment precondition of `copy_nonoverlapping::<u64>`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    stack_mask.words.as_ptr().cast::<u8>(),
                    out_mask_words.cast::<u8>(),
                    VOCAB_200K_BYTES,
                );
            }
        }
        BABELEA_OK
    }))
    .unwrap_or(BABELEA_ERR_INTERNAL_PANIC)
}


/// C-ABI contiguous range mapping rule between Babelea `u24` modality IDs and native
/// multimodal decoder VQ token IDs.
pub type BabeleaProjectionRule = ModalityProjectionRule;

/// Opaque FFI handle owning a [`ModalityVocabProjection`] for `< 10µs` multimodal
/// speculative continuation draft tree projection.
pub struct BabeleaProjectionHandle {
    projection: ModalityVocabProjection,
}

impl BabeleaProjectionHandle {
    /// Borrow the inner [`ModalityVocabProjection`].
    pub fn projection(&self) -> &ModalityVocabProjection {
        &self.projection
    }
}

/// Allocate a [`BabeleaProjectionHandle`] with identity text passthrough `< text_passthrough_limit`
/// and `rules_len` (`0..=16`) validated non-overlapping [`BabeleaProjectionRule`] entries.
///
/// Fails closed and returns null if `rules_len > BABELEA_MAX_PROJECTION_RULES`, `rules` is null
/// when `rules_len > 0`, or any rule is invalid or overlapping.
///
/// # Safety
/// - When `rules_len > 0`, `rules` must be non-null and point to `rules_len` initialized
///   [`BabeleaProjectionRule`] structs.
#[no_mangle]
pub unsafe extern "C" fn babelea_projection_handle_new(
    text_passthrough_limit: u32,
    rules: *const BabeleaProjectionRule,
    rules_len: usize,
) -> *mut BabeleaProjectionHandle {
    if rules_len > MAX_PROJECTION_RULES {
        return std::ptr::null_mut();
    }
    if rules_len > 0 && rules.is_null() {
        return std::ptr::null_mut();
    }
    catch_unwind(AssertUnwindSafe(|| {
        let mut proj = ModalityVocabProjection::new(text_passthrough_limit);
        if rules_len > 0 {
            // SAFETY: Non-null pointer and bounded `rules_len <= MAX_PROJECTION_RULES` verified above.
            let slice = unsafe { slice::from_raw_parts(rules, rules_len) };
            for &r in slice {
                if !proj.add_rule(r) {
                    return std::ptr::null_mut();
                }
            }
        }
        Box::into_raw(Box::new(BabeleaProjectionHandle { projection: proj }))
    }))
    .unwrap_or(std::ptr::null_mut())
}

/// Free a [`BabeleaProjectionHandle`] previously returned by [`babelea_projection_handle_new`].
///
/// # Safety
/// `handle` must be null or a valid, non-freed pointer returned by
/// [`babelea_projection_handle_new`].
#[no_mangle]
pub unsafe extern "C" fn babelea_projection_handle_free(handle: *mut BabeleaProjectionHandle) {
    if handle.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `handle` came from `Box::into_raw` and is uniquely owned.
        drop(unsafe { Box::from_raw(handle) });
    }));
}

/// Project one Babelea `u24` token ID to a native multimodal decoder token ID in O(1).
///
/// Returns [`BABELEA_OK`] on success or [`BABELEA_ERR_UNMAPPED_TOKEN`] if unmapped.
///
/// # Safety
/// - `handle` must be null or a valid pointer to a [`BabeleaProjectionHandle`].
/// - `out_decoder_token` must be null or a valid writable pointer to `u32`.
#[no_mangle]
pub unsafe extern "C" fn babelea_projection_to_decoder(
    handle: *const BabeleaProjectionHandle,
    babelea_token: u32,
    out_decoder_token: *mut u32,
) -> i32 {
    if handle.is_null() || out_decoder_token.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let h = unsafe { &*handle };
        match h.projection.to_decoder(babelea_token) {
            Some(tok) => {
                unsafe {
                    *out_decoder_token = tok;
                }
                BABELEA_OK
            }
            None => BABELEA_ERR_UNMAPPED_TOKEN,
        }
    }))
    .unwrap_or(BABELEA_ERR_INTERNAL_PANIC)
}

/// Inverse-project one native multimodal decoder token ID to a Babelea `u24` token ID in O(1).
///
/// Returns [`BABELEA_OK`] on success or [`BABELEA_ERR_UNMAPPED_TOKEN`] if unmapped.
///
/// # Safety
/// - `handle` must be null or a valid pointer to a [`BabeleaProjectionHandle`].
/// - `out_babelea_token` must be null or a valid writable pointer to `u32`.
#[no_mangle]
pub unsafe extern "C" fn babelea_projection_from_decoder(
    handle: *const BabeleaProjectionHandle,
    decoder_token: u32,
    out_babelea_token: *mut u32,
) -> i32 {
    if handle.is_null() || out_babelea_token.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let h = unsafe { &*handle };
        match h.projection.from_decoder(decoder_token) {
            Some(tok) => {
                unsafe {
                    *out_babelea_token = tok;
                }
                BABELEA_OK
            }
            None => BABELEA_ERR_UNMAPPED_TOKEN,
        }
    }))
    .unwrap_or(BABELEA_ERR_INTERNAL_PANIC)
}

/// Propose a projected multimodal speculative continuation draft tree directly into a
/// caller-owned fixed buffer with zero heap allocations (`< 10µs`).
///
/// Incoming `decoder_prefix_tokens` are inverse-projected via `projection`, matched against
/// `handle`'s `u24` arena, and projected back to native decoder token IDs (pruning unmapped
/// subtrees fail-closed).
///
/// # Safety
/// - `handle` must be null or a valid [`BabeleaDraftHandle`].
/// - `projection` must be null or a valid [`BabeleaProjectionHandle`].
/// - `decoder_prefix_tokens` must be null or point to `prefix_len` initialized `u32` values.
/// - `cfg` must be null or point to a valid [`BabeleaDraftConfig`].
/// - `out_nodes` must be null or point to writable storage for `out_capacity` [`BabeleaDraftNode`]s.
/// - `out_written` must be null or point to a valid writable `usize`.
#[no_mangle]
pub unsafe extern "C" fn babelea_draft_propose_projected(
    handle: *const BabeleaDraftHandle,
    projection: *const BabeleaProjectionHandle,
    decoder_prefix_tokens: *const u32,
    prefix_len: usize,
    cfg: *const BabeleaDraftConfig,
    out_nodes: *mut BabeleaDraftNode,
    out_capacity: usize,
    out_written: *mut usize,
) -> i32 {
    if out_written.is_null() {
        return BABELEA_ERR_NULL_PTR;
    }
    unsafe {
        *out_written = 0;
    }
    if handle.is_null()
        || projection.is_null()
        || decoder_prefix_tokens.is_null()
        || out_nodes.is_null()
    {
        return BABELEA_ERR_NULL_PTR;
    }
    if prefix_len == 0
        || out_capacity == 0
        || exceeds_max_slice_len::<u32>(prefix_len)
        || exceeds_max_slice_len::<BabeleaDraftNode>(out_capacity)
    {
        return BABELEA_ERR_INVALID_LEN;
    }

    catch_unwind(AssertUnwindSafe(|| {
        let h = unsafe { &*handle };
        let p = unsafe { &*projection };
        let prefix = unsafe { slice::from_raw_parts(decoder_prefix_tokens, prefix_len) };
        let rust_cfg = if cfg.is_null() {
            DraftTreeConfig::default()
        } else {
            DraftTreeConfig::from(unsafe { *cfg })
        };

        let mut tree = ContinuationDraftTree::empty();
        build_projected_continuation_draft_tree_into(
            &h.arena,
            prefix,
            &p.projection,
            &rust_cfg,
            &mut tree,
        );

        let count = tree.len();
        if count > out_capacity {
            return BABELEA_ERR_BUFFER_TOO_SMALL;
        }

        for (i, src) in tree.nodes().iter().enumerate() {
            let node = BabeleaDraftNode {
                token: src.token,
                parent: src.parent,
                depth: src.depth,
                reserved: 0,
                support_count: src.support_count,
                source_fact_ord: src.source_fact_ord,
            };
            unsafe {
                out_nodes.add(i).write_unaligned(node);
            }
        }
        unsafe {
            *out_written = count;
        }
        BABELEA_OK
    }))
    .unwrap_or(BABELEA_ERR_INTERNAL_PANIC)
}

/// Build a [`BabeleaDfaHandle`] with an explicit `tokenizer_profile`
/// ([`BABELEA_TOKENIZER_O200K`] or [`BABELEA_TOKENIZER_CL100K`]) and matching
/// `decoder_vocab_size` ceiling (e.g., `200_019` for `o200k_base` or `100_277` for
/// `cl100k_base`), enforcing fail-closed suppression for any token ID `>= decoder_vocab_size`
/// (including upper `u24` multimodal tokens) and matching delimiter suppression.
///
/// Fails closed and returns null if `tokenizer_profile` is unknown or `decoder_vocab_size`
/// does not match the selected tokenizer profile.
///
/// # Safety
/// Same safety contract as [`babelea_dfa_handle_new`].
#[no_mangle]
pub unsafe extern "C" fn babelea_dfa_handle_new_bounded(
    spans: *const BabeleaSpanInput,
    spans_len: usize,
    tokenizer_profile: u32,
    decoder_vocab_size: usize,
) -> *mut BabeleaDfaHandle {
    catch_unwind(AssertUnwindSafe(|| {
        let rust_spans = match unsafe { parse_ffi_spans(spans, spans_len) } {
            Some(v) => v,
            None => return std::ptr::null_mut(),
        };
        let dfa = match tokenizer_profile {
            BABELEA_TOKENIZER_O200K => {
                if decoder_vocab_size <= (O200K_DELIMITER as usize) {
                    return std::ptr::null_mut();
                }
                let Some(tok) = shared_o200k_tokenizer() else {
                    return std::ptr::null_mut();
                };
                GroundedDecodingDfa::build(tok, &rust_spans)
                    .with_decoder_vocab_size(decoder_vocab_size)
            }
            BABELEA_TOKENIZER_CL100K => {
                if decoder_vocab_size <= (CL100K_DELIMITER as usize)
                    || decoder_vocab_size > (O200K_DELIMITER as usize)
                {
                    return std::ptr::null_mut();
                }
                let Some(tok) = shared_cl100k_tokenizer() else {
                    return std::ptr::null_mut();
                };
                GroundedDecodingDfa::build(tok, &rust_spans)
                    .with_decoder_vocab_size(decoder_vocab_size)
            }
            _ => return std::ptr::null_mut(),
        };
        Box::into_raw(Box::new(BabeleaDfaHandle { dfa }))
    }))
    .unwrap_or(std::ptr::null_mut())
}
