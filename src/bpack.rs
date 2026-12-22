//! `.bpack` v1 & v2 — zero-copy `mmap`-backed binary knowledge pack with
//! O(1) cold-open header verification, 64B cache-line-aligned `FactMetaV2`,
//! packed `u24` `TokenArena`, separated `BlockSkipEntry` $O(\log B)$ Block-Max
//! WAND pruning, write-time precompiled cross-script phonetic index, facet-mask
//! isolation, CSR relation graphs, and sidecar `.btomb` tombstones.
//!
//! Layout (all little-endian, 64-byte aligned sections):
//! - Header (64B): magic `BPACK\0\x02\0` (or legacy `BPACK\0\x01\0`), version,
//!   flags, tokenizer hash, counts, section directory count, O(1) header+dir CRC
//!   (v2) or full-file FNV-1a (v1), and v2 payload checksum (`pad`).
//! - Section directory: `num_sections * SectionEntry(24B)`.
//! - Sections:
//!   1. `FactMeta[]` (`56B` in v1; `64B` `FactMetaV2` in v2, indexed by dense `u32` id)
//!   2. `TokenArena` (`[u24]` 3B packed when `BPACK_FLAG_ARENA_U24`, else `[u32]`)
//!   3. `TokenDict` + `TokenPostings` (128-doc blocks; separated `BlockSkipEntry[]` in v2)
//!   4. `WordDict` + `WordPostings` (same Block-Max format for ASCII word hashes)
//!   5. `EntityDict` + `EntityPostings` (same Block-Max format for entity surface hashes)
//!   6. `AliasCsr` (per-fact alias & predicate token sequences; `u32` or `u64` offsets)
//!   7. `RelationCsr` (entity -> outgoing/incoming typed relation edges)
//!   8. `StringPool` (UTF-8 titles)
//!   9. `FacetTable` (`(bit, pack_name)` entries indexed by 32-bit `source_pack_id`)
//!  10. `PhoneticIndex` (v2 write-time Katakana & ASCII consonant-skeleton CSR + postings)

use crate::atomize::span_scope::{
    build_scope_record_from_decoded_fact, decode_scope_record_at, encode_scope_section,
    extract_span_scopes_batch, parse_heading_line_rel, SpanScopeRecord, SPAN_SCOPE_RECORD_BYTES,
    TAG_SPAN_SCOPE,
};
use crate::fact::{
    fnv1a, CodeEdgeKind, Day, EdgeFilterMask, EdgeNamespace, EpistemicProofEdgeKind, Fact, FactId,
    FactKind, RelationKind, TokenId, TypedEdgeKind, EDGE_FLAG_IS_TEST_ORIGIN,
};
use crate::index::Index;
use crate::reasoning::PhoneticToken;
use crate::retrieve::kind_weight;
use crate::store::Store;
use crate::tokenizer::Tokenizer;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

pub const BPACK_MAGIC_V1: [u8; 8] = *b"BPACK\x00\x01\x00";
pub const BPACK_MAGIC: [u8; 8] = *b"BPACK\x00\x02\x00";
pub const BPACK_VERSION_V1: u32 = 1;
pub const BPACK_VERSION: u32 = 2;
pub const BLOCK_SIZE: usize = 128;

/// `.bpack` v2 header flags (`BpackHeader::flags`).
pub const BPACK_FLAG_ARENA_U24: u32 = 1 << 0;
pub const BPACK_FLAG_SEPARATED_SKIP: u32 = 1 << 1;
pub const BPACK_FLAG_HEADER_CRC_O1: u32 = 1 << 2;
pub const BPACK_FLAG_ALIAS_U64: u32 = 1 << 3;

const SECTION_ALIGN: usize = 64;
const U24_MAX: u32 = 0x00ff_ffff;
const U48_MAX: u64 = (1u64 << 48) - 1;

const TAG_FACT_META: u32 = 1;
const TAG_TOKEN_ARENA: u32 = 2;
const TAG_TOKEN_DICT: u32 = 3;
const TAG_TOKEN_POSTINGS: u32 = 4;
const TAG_WORD_DICT: u32 = 5;
const TAG_WORD_POSTINGS: u32 = 6;
const TAG_ENTITY_DICT: u32 = 7;
const TAG_ENTITY_POSTINGS: u32 = 8;
const TAG_ALIAS_CSR: u32 = 9;
const TAG_RELATION_CSR: u32 = 10;
const TAG_STRING_POOL: u32 = 11;
const TAG_FACET_TABLE: u32 = 12;
const TAG_PHONETIC_INDEX: u32 = 13;
const TAG_SHARD_BLOOM: u32 = 14;
// Tags 15..=18 are reserved by TAG_SPAN_SCOPE (15), TAG_PPMI_CSR (16),
// TAG_CONCEPT_CSR (17), and TAG_CONSTRAINT_ATOMS (18).
const TAG_EXT_SPAN_LEN: u32 = 19;
const EXT_SPAN_LEN_RECORD_BYTES: usize = 12;

// Phase 21 (#162): Optional Infinite Context `.bpack` v2 extension sections (`Tag 21..=24`).
pub use crate::bpack_infinite_wire::{
    attach_framed_infinite_sections_to_bpack, attach_infinite_sections_to_bpack,
    encode_infinite_section, is_opaque_infinite_section_tag,
    validate_infinite_section_envelope_for_pack, validate_infinite_section_header,
    BitemporalEpochSectionView, BitemporalEpochView, BitemporalEpochWindow,
    InfiniteSectionBuilder, InfiniteSectionHeader, InfiniteSectionTag, InfiniteSectionView,
    PolarQjlSectionView, SuffixAutomatonSectionView, SummaryDagSectionView,
    ALL_INFINITE_SECTION_TAGS, BITEMPORAL_EPOCH_RECORD_BYTES, INFINITE_SECTION_HEADER_BYTES,
    OPAQUE_INFINITE_SECTION_TAGS, TAG_BITEMPORAL_EPOCH, TAG_POLAR_QJL_INDEX,
    TAG_SUFFIX_AUTOMATON, TAG_SUMMARY_DAG,
};

/// Policy governing non-remappable opaque shard-global Infinite Context extension sections
/// (`Tag 21, 23, 24`) during zero-retokenize binary `.bpack` merges when fact `dense_id`s change.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OpaqueExtensionMergePolicy {
    /// Default fail-closed contract:
    /// - Always remap `TAG_BITEMPORAL_EPOCH (22)` losslessly across surviving `dense_id`s.
    /// - Preserve `Tag 21, 23, 24` verbatim when a single shard is compacted with zero deleted
    ///   or remapped facts (identity bijection).
    /// - Return [`io::ErrorKind::Unsupported`] before overwriting any output file whenever
    ///   multi-shard merge, partitioning, or tombstone deletion would invalidate `Tag 21, 23, 24`.
    #[default]
    FailClosed,
    /// Explicitly drop non-remappable opaque shard-global sections (`Tag 21, 23, 24`) when
    /// `dense_id`s change (e.g. when rebuilding those indexes post-merge), while still
    /// losslessly remapping `TAG_BITEMPORAL_EPOCH (22)`.
    DropOpaqueWhenRemapped,
}
const SHARD_BLOOM_BYTES: usize = 8192; // 65,536-bit 2-hash shard Bloom filter
const MAX_KIND_WEIGHT_F32: f32 = 1.25;

/// Bit flags packed into `FactMeta::kind_flags` / `FactMetaV2::kind_flags`.
pub const FLAG_KIND_MASK: u16 = 0b11;
pub const FLAG_DERIVED: u16 = 1 << 2;
pub const FLAG_EXPLICIT_VALIDITY: u16 = 1 << 3;
pub const FLAG_SUPERSEDED: u16 = 1 << 4;
/// Set when a fact's `.bsrc` byte span exceeds 24 bits (`> 0xFF_FFFF` / `>= 16 MiB`);
/// exact 64-bit byte length is stored in optional section `TAG_EXT_SPAN_LEN`.
pub const FLAG_SPAN_LEN_OVERFLOW: u16 = 1 << 5;

fn encode_ext_span_len_section(entries: &[(u32, u64)]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(entries.len() * EXT_SPAN_LEN_RECORD_BYTES);
    for &(dense_id, len) in entries {
        buf.extend_from_slice(&dense_id.to_le_bytes());
        buf.extend_from_slice(&len.to_le_bytes());
    }
    buf
}

fn lookup_ext_span_len(sec: &[u8], target_dense_id: u32) -> Option<u64> {
    let count = sec.len() / EXT_SPAN_LEN_RECORD_BYTES;
    if count == 0 {
        return None;
    }
    let mut lo = 0usize;
    let mut hi = count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let base = mid * EXT_SPAN_LEN_RECORD_BYTES;
        let id = read_u32_le(sec, base);
        if id == target_dense_id {
            return Some(read_u64_le(sec, base + 4));
        } else if id < target_dense_id {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    None
}

const DAY_NONE: i32 = i32::MIN;

/// Fixed 64-byte header at offset 0 of every `.bpack` file.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BpackHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub tokenizer_hash: u64,
    pub num_facts: u32,
    pub num_entities: u32,
    pub num_sections: u32,
    pub reserved: u32,
    pub doc_count: u64,
    pub checksum: u64,
    pub pad: u64,
}

/// Fixed 24-byte section directory entry.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SectionEntry {
    pub tag: u32,
    pub reserved: u32,
    pub offset: u64,
    pub length: u64,
}

/// Fixed 56-byte per-fact metadata record (`.bpack` v1 wire layout & legacy API view).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FactMeta {
    pub fact_id_hash: u64,
    pub facet_mask: u64,
    pub block_off: u32,
    pub block_len: u16,
    pub kind_flags: u16,
    pub valid_from: i32,
    pub valid_to: i32,
    pub recorded_at: i32,
    pub title_off: u32,
    pub title_len: u16,
    pub source_pack_id: u16,
    pub span_start: u32,
    pub span_end: u32,
    pub pad: u32,
}

impl FactMeta {
    pub fn kind(&self) -> FactKind {
        match self.kind_flags & FLAG_KIND_MASK {
            0 => FactKind::Assertion,
            1 => FactKind::Event,
            2 => FactKind::Preference,
            _ => FactKind::Instruction,
        }
    }

    pub fn is_derived(&self) -> bool {
        (self.kind_flags & FLAG_DERIVED) != 0
    }

    pub fn is_superseded(&self) -> bool {
        (self.kind_flags & FLAG_SUPERSEDED) != 0
    }

    pub fn valid_from_day(&self) -> Option<Day> {
        if self.valid_from == DAY_NONE {
            None
        } else {
            Some(self.valid_from as Day)
        }
    }

    pub fn valid_to_day(&self) -> Option<Day> {
        if self.valid_to == DAY_NONE {
            None
        } else {
            Some(self.valid_to as Day)
        }
    }
}

/// Fixed 64-byte (1 CPU cache line) per-fact metadata record in `.bpack` v2.
///
/// Expands `.bpack` v1 (`56B`) to support:
/// - 48-bit token arena offset (`281.47T` tokens per shard vs `4.29B` in v1)
/// - 32-bit `source_pack_id` (`4.29B` distinct source files/packs vs `65,535` in v1)
/// - 64-bit verbatim `.bsrc` byte offset (`16 EiB` vs `4 GiB` in v1) + 24-bit span length
/// - 40-bit zero-false-negative content-feature Bloom mask (`content_bloom40()`)
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FactMetaV2 {
    pub fact_id_hash: u64,
    pub facet_mask: u64,
    pub block_off_lo: u32,
    pub block_off_hi: u16,
    pub block_len: u16,
    pub kind_flags: u16,
    pub title_len: u16,
    pub source_pack_id: u32,
    pub valid_from: i32,
    pub valid_to: i32,
    pub recorded_at: i32,
    pub title_off: u32,
    pub span_start: u64,
    pub content_bloom_and_span_len: u64,
}

impl FactMetaV2 {
    #[inline]
    pub fn block_offset(&self) -> u64 {
        ((self.block_off_hi as u64) << 32) | (self.block_off_lo as u64)
    }

    #[inline]
    pub fn span_len(&self) -> u32 {
        (self.content_bloom_and_span_len & (U24_MAX as u64)) as u32
    }

    #[inline]
    pub fn content_bloom40(&self) -> u64 {
        self.content_bloom_and_span_len >> 24
    }

    #[inline]
    pub fn kind(&self) -> FactKind {
        match self.kind_flags & FLAG_KIND_MASK {
            0 => FactKind::Assertion,
            1 => FactKind::Event,
            2 => FactKind::Preference,
            _ => FactKind::Instruction,
        }
    }

    #[inline]
    pub fn is_derived(&self) -> bool {
        (self.kind_flags & FLAG_DERIVED) != 0
    }

    #[inline]
    pub fn is_superseded(&self) -> bool {
        (self.kind_flags & FLAG_SUPERSEDED) != 0
    }

    #[inline]
    pub fn to_v1_compat(&self) -> FactMeta {
        let off64 = self.block_offset();
        let s_start = self.span_start.min(u32::MAX as u64) as u32;
        let s_end = self
            .span_start
            .saturating_add(self.span_len() as u64)
            .min(u32::MAX as u64) as u32;
        FactMeta {
            fact_id_hash: self.fact_id_hash,
            facet_mask: self.facet_mask,
            block_off: off64.min(u32::MAX as u64) as u32,
            block_len: self.block_len,
            kind_flags: self.kind_flags,
            valid_from: self.valid_from,
            valid_to: self.valid_to,
            recorded_at: self.recorded_at,
            title_off: self.title_off,
            title_len: self.title_len,
            source_pack_id: self.source_pack_id.min(u16::MAX as u32) as u16,
            span_start: s_start,
            span_end: s_end,
            pad: 0,
        }
    }
}

/// Fixed 32-byte posting dictionary entry (`.bpack` v1 wire layout), sorted by `key` ascending.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PostingDictEntry {
    pub key: u64,
    pub offset: u64,
    pub byte_len: u32,
    pub df: u32,
    pub num_blocks: u32,
    pub max_score_bits: u32,
}

impl PostingDictEntry {
    pub fn max_score(&self) -> f32 {
        f32::from_bits(self.max_score_bits)
    }
}

/// Fixed 40-byte posting dictionary entry in `.bpack` v2 (`64-bit` `byte_len`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PostingDictEntryV2 {
    pub key: u64,
    pub offset: u64,
    pub byte_len: u64,
    pub df: u32,
    pub num_blocks: u32,
    pub max_score_bits: u32,
    pub reserved: u32,
}

impl PostingDictEntryV2 {
    #[inline]
    pub fn max_score(&self) -> f32 {
        f32::from_bits(self.max_score_bits)
    }
}

/// Fixed 12-byte contiguous block-skip record at the head of each `.bpack` v2 posting list,
/// enabling $O(\log B)$ galloping/binary block jumps without touching varint payload pages.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockSkipEntry {
    pub last_doc: u32,
    pub block_max_bits: u32,
    pub rel_payload_end: u32,
}

/// Fixed 24-byte relation edge in `RelationCsr` (`TAG_RELATION_CSR = 10`).
///
/// Phase 15 (#117) partitions `rel_kind: u8` into 3 namespaces (`0..=31` Prose,
/// `32..=95` Code, `96..=159` Epistemic) and repurposes the trailing 2 bytes
/// (legacy `pad: u16 = 0`) as `edge_flags: u16` while keeping exact 24-byte wire layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactRelationEdge {
    pub src_entity_hash: u64,
    pub dst_entity_hash: u64,
    pub fact_dense_id: u32,
    pub rel_kind: u8,
    pub direction: u8, // 0 = forward (src -> dst), 1 = reverse (dst -> src)
    pub edge_flags: u16,
}

impl CompactRelationEdge {
    /// Namespace of `self.rel_kind`.
    #[inline]
    pub const fn namespace(&self) -> EdgeNamespace {
        EdgeNamespace::from_rel_kind(self.rel_kind)
    }

    /// Decode `self.rel_kind` into a [`TypedEdgeKind`].
    #[inline]
    pub const fn typed_kind(&self) -> Option<TypedEdgeKind> {
        TypedEdgeKind::from_u8(self.rel_kind)
    }

    /// Decode `self.rel_kind` as a prose [`RelationKind`] if in `0..=31`.
    #[inline]
    pub const fn prose_kind(&self) -> Option<RelationKind> {
        RelationKind::from_u8(self.rel_kind)
    }

    /// Decode `self.rel_kind` as a [`CodeEdgeKind`] if in `32..=95`.
    #[inline]
    pub const fn code_kind(&self) -> Option<CodeEdgeKind> {
        CodeEdgeKind::from_u8(self.rel_kind)
    }

    /// Decode `self.rel_kind` as an [`EpistemicProofEdgeKind`] if in `96..=159`.
    #[inline]
    pub const fn epistemic_kind(&self) -> Option<EpistemicProofEdgeKind> {
        EpistemicProofEdgeKind::from_u8(self.rel_kind)
    }

    /// Whether this edge is a forward edge (`direction == 0`, `src -> dst`).
    #[inline]
    pub const fn is_forward(&self) -> bool {
        self.direction == 0
    }

    /// Whether this edge is a reverse edge (`direction == 1`, `dst -> src`).
    #[inline]
    pub const fn is_reverse(&self) -> bool {
        self.direction == 1
    }

    /// Whether `EDGE_FLAG_IS_TEST_ORIGIN` is set on this edge.
    #[inline]
    pub const fn is_test_origin(&self) -> bool {
        (self.edge_flags & EDGE_FLAG_IS_TEST_ORIGIN) != 0
    }

    /// Returns `true` iff this edge passes the zero-allocation [`EdgeFilterMask`].
    #[inline]
    pub const fn matches_filter(&self, mask: &EdgeFilterMask) -> bool {
        mask.matches_raw(self.rel_kind, self.direction, self.edge_flags)
    }
}

// Compile-time size assertions for binary stability.
const _: () = assert!(std::mem::size_of::<BpackHeader>() == 64);
const _: () = assert!(std::mem::size_of::<SectionEntry>() == 24);
const _: () = assert!(std::mem::size_of::<FactMeta>() == 56);
const _: () = assert!(std::mem::size_of::<FactMetaV2>() == 64);
const _: () = assert!(std::mem::size_of::<PostingDictEntry>() == 32);
const _: () = assert!(std::mem::size_of::<PostingDictEntryV2>() == 40);
const _: () = assert!(std::mem::size_of::<BlockSkipEntry>() == 12);
const _: () = assert!(std::mem::size_of::<CompactRelationEdge>() == 24);

/// Diagnostics returned by Block-Max WAND search.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SearchStats {
    pub docs_scored: usize,
    pub blocks_skipped: usize,
    pub blocks_decoded: usize,
}

/// One search hit from `Bpack`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BpackHit {
    pub dense_id: u32,
    pub fact_id: FactId,
    pub score: f64,
}

/// One search hit from [`search_multi_shard_block_max_wand`] or [`search_multi_shard_phonetic_cross_script`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiShardHit {
    pub shard_idx: usize,
    pub dense_id: u32,
    pub fact_id: FactId,
    pub score: f64,
}

/// Diagnostics returned by [`search_multi_shard_block_max_wand`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MultiShardSearchStats {
    pub stats: SearchStats,
    pub shards_bloom_pruned: usize,
    pub shards_theta_pruned: usize,
    pub shards_evaluated: usize,
}

#[inline]
fn shard_bloom_hashes(domain: u8, key: u64) -> (usize, usize) {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    h1 ^= domain as u64;
    h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
    for &b in &key.to_le_bytes() {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let h2 = h1.rotate_right(17).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    ((h1 & 0xffff) as usize, (h2 & 0xffff) as usize)
}

#[inline]
fn shard_bloom_insert(bloom: &mut [u8], domain: u8, key: u64) {
    let (b1, b2) = shard_bloom_hashes(domain, key);
    bloom[b1 >> 3] |= 1u8 << (b1 & 7);
    bloom[b2 >> 3] |= 1u8 << (b2 & 7);
}

#[inline]
fn shard_bloom_test(bloom: &[u8], domain: u8, key: u64) -> bool {
    if bloom.len() < SHARD_BLOOM_BYTES {
        return true;
    }
    let (b1, b2) = shard_bloom_hashes(domain, key);
    ((bloom[b1 >> 3] >> (b1 & 7)) & 1) != 0 && ((bloom[b2 >> 3] >> (b2 & 7)) & 1) != 0
}

fn build_shard_bloom_from_maps(
    tok_keys: impl Iterator<Item = u64>,
    kata_skels: impl Iterator<Item = impl AsRef<str>>,
    ascii_skels: impl Iterator<Item = impl AsRef<str>>,
) -> Vec<u8> {
    let mut bloom = vec![0u8; SHARD_BLOOM_BYTES];
    for tk in tok_keys {
        shard_bloom_insert(&mut bloom, 1, tk);
    }
    for sk in kata_skels {
        let sb = sk.as_ref().as_bytes();
        if sb.len() >= 2 {
            let pre2 = u16::from_le_bytes([sb[0], sb[1]]) as u64;
            let suf2 = (u16::from_le_bytes([sb[sb.len() - 2], sb[sb.len() - 1]]) as u64) | 0x1_0000;
            shard_bloom_insert(&mut bloom, 2, pre2);
            shard_bloom_insert(&mut bloom, 2, suf2);
        }
    }
    for sk in ascii_skels {
        let sb = sk.as_ref().as_bytes();
        if sb.len() >= 2 {
            let pre2 = u16::from_le_bytes([sb[0], sb[1]]) as u64;
            let suf2 = (u16::from_le_bytes([sb[sb.len() - 2], sb[sb.len() - 1]]) as u64) | 0x1_0000;
            shard_bloom_insert(&mut bloom, 3, pre2);
            shard_bloom_insert(&mut bloom, 3, suf2);
        }
    }
    bloom
}

/// Sidecar `.btomb` tombstone bitmap for non-destructive patch removal
/// and supersession without mutating an immutable `.bpack` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tombstone {
    pub num_facts: u32,
    bits: Vec<u64>,
}

const BTOMB_MAGIC: [u8; 8] = *b"BTOMB\x00\x01\x00";

impl Tombstone {
    pub fn new(num_facts: u32) -> Self {
        let words = (num_facts as usize).div_ceil(64);
        Self {
            num_facts,
            bits: vec![0u64; words],
        }
    }

    #[inline]
    pub fn is_dead(&self, dense_id: u32) -> bool {
        if dense_id >= self.num_facts {
            return false;
        }
        let idx = dense_id as usize;
        let word = idx / 64;
        if word >= self.bits.len() {
            return false;
        }
        (self.bits[word] & (1u64 << (idx % 64))) != 0
    }

    #[inline]
    pub fn mark_dead(&mut self, dense_id: u32) {
        if dense_id >= self.num_facts {
            return;
        }
        let idx = dense_id as usize;
        let word = idx / 64;
        if word < self.bits.len() {
            self.bits[word] |= 1u64 << (idx % 64);
        }
    }

    #[inline]
    pub fn revive(&mut self, dense_id: u32) {
        if dense_id >= self.num_facts {
            return;
        }
        let idx = dense_id as usize;
        let word = idx / 64;
        if word < self.bits.len() {
            self.bits[word] &= !(1u64 << (idx % 64));
        }
    }

    pub fn dead_count(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Mark all facts belonging to `facet_mask` bits as dead (reversible
    /// equivalent of `remove_patch` on an immutable `.bpack`).
    pub fn mask_out_facet(&mut self, pack: &Bpack, facet_bit: u64) -> usize {
        let mut count = 0usize;
        for dense_id in 0..pack.num_facts() {
            if let Some(meta) = pack.fact_meta_v2(dense_id) {
                if (meta.facet_mask & facet_bit) != 0 && !self.is_dead(dense_id) {
                    self.mark_dead(dense_id);
                    count += 1;
                }
            }
        }
        count
    }

    pub fn save_to_path(&self, path: &Path) -> io::Result<()> {
        let mut out = Vec::with_capacity(12 + self.bits.len() * 8);
        out.extend_from_slice(&BTOMB_MAGIC);
        out.extend_from_slice(&self.num_facts.to_le_bytes());
        for &w in &self.bits {
            out.extend_from_slice(&w.to_le_bytes());
        }
        write_atomic_bytes(path, &out)
    }

    pub fn load_from_path(path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        if bytes.len() < 12 || bytes[0..8] != BTOMB_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid .btomb header",
            ));
        }
        let num_facts = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let expected_words = (num_facts as usize)
            .checked_add(63)
            .map(|n| n / 64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid .btomb fact count"))?;
        let expected_len = expected_words
            .checked_mul(8)
            .and_then(|n| n.checked_add(12))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "overflow in .btomb size"))?;
        if bytes.len() != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated .btomb payload",
            ));
        }
        let mut bits = Vec::with_capacity(expected_words);
        for chunk in bytes[12..].chunks_exact(8) {
            bits.push(u64::from_le_bytes(chunk.try_into().unwrap()));
        }
        let rem = (num_facts as usize) % 64;
        if rem != 0 {
            if let Some(last) = bits.last_mut() {
                *last &= (1u64 << rem) - 1;
            }
        }
        Ok(Self { num_facts, bits })
    }
}

/// Backing buffer for `Bpack`: read-only POSIX `mmap` on Unix, or owned bytes.
pub(crate) enum Backing {
    #[cfg(unix)]
    Mmap {
        ptr: *mut u8,
        len: usize,
    },
    Owned(Vec<u8>),
}

// Safety: Mmap is read-only (`PROT_READ | MAP_PRIVATE`) and immutable for its lifetime.
#[cfg(unix)]
unsafe impl Send for Backing {}
#[cfg(unix)]
unsafe impl Sync for Backing {}

impl Backing {
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            #[cfg(unix)]
            Backing::Mmap { ptr, len } => {
                if *len == 0 {
                    &[]
                } else {
                    // Safety: ptr was mapped for `len` bytes (validated `1..=isize::MAX as usize`
                    // in `validate_mmap_len`) and stays valid until Drop.
                    unsafe { std::slice::from_raw_parts(*ptr as *const u8, *len) }
                }
            }
            Backing::Owned(v) => v.as_slice(),
        }
    }

    pub(crate) fn into_owned_vec(mut self) -> Vec<u8> {
        match &mut self {
            #[cfg(unix)]
            Backing::Mmap { .. } => self.as_slice().to_vec(),
            Backing::Owned(v) => std::mem::take(v),
        }
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Backing::Mmap { ptr, len } = self {
            if *len > 0 {
                extern "C" {
                    fn munmap(addr: *mut core::ffi::c_void, length: usize) -> core::ffi::c_int;
                }
                // Safety: ptr/len came directly from mmap.
                unsafe {
                    let _ = munmap(*ptr as *mut core::ffi::c_void, *len);
                }
            }
        }
    }
}

/// Atomically persist pre-serialized `.bpack` bytes to `path` via a unique
/// same-directory temporary file, `sync_all()`, and `rename`.
///
/// Preserves existing `mmap`ped inodes so concurrent readers never observe
/// truncated or torn `.bpack` files.
pub fn write_bpack_bytes_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_atomic_bytes(path, bytes)
}

/// `path` with `suffix` after its file name.
pub(crate) fn path_with_suffix(path: &Path, suffix: &str) -> std::path::PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    name.into()
}

/// Create a new file next to `path`. An existing file or link of the same name is never opened.
/// With `private`, only the owner can read it on Unix.
pub(crate) fn create_temp_beside(
    path: &Path,
    private: bool,
) -> io::Result<(File, std::path::PathBuf)> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    if private {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    #[cfg(not(unix))]
    let _ = private;
    let mut attempts = 0;
    loop {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = path_with_suffix(path, &format!(".tmp.{}.{seq}", std::process::id()));
        match options.open(&tmp_path) {
            Ok(f) => return Ok((f, tmp_path)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists && attempts < 1024 => attempts += 1,
            Err(e) => return Err(e),
        }
    }
}

pub(crate) fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let (mut f, tmp_path) = create_temp_beside(path, false)?;
    let write_res = f.write_all(bytes).and_then(|()| f.sync_all());
    drop(f);
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    sync_parent_dir(path)?;
    Ok(())
}

pub(crate) fn sync_parent_dir(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        let dir = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        if let Ok(df) = File::open(dir) {
            match df.sync_all() {
                Ok(()) => {}
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::InvalidInput
                            | io::ErrorKind::PermissionDenied
                            | io::ErrorKind::Unsupported
                    ) => {}
                Err(e) => return Err(e),
            }
        }
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

/// Truncate a UTF-8 string to at most `max_bytes` bytes without splitting a scalar value.
#[inline]
fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &[u8] {
    if s.len() <= max_bytes {
        return s.as_bytes();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s.as_bytes()[..end]
}

#[cfg(any(unix, test))]
fn validate_mmap_len(raw_len: u64) -> io::Result<usize> {
    let len = usize::try_from(raw_len).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            ".bpack file too large for address space",
        )
    })?;
    if len == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "empty .bpack file",
        ));
    }
    if len > isize::MAX as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            ".bpack file exceeds isize::MAX slice limit",
        ));
    }
    Ok(len)
}

#[cfg(unix)]
pub(crate) fn mmap_readonly(path: &Path) -> io::Result<Backing> {
    use core::ffi::{c_int, c_void};
    use std::os::unix::io::AsRawFd;
    const PROT_READ: c_int = 1;
    const MAP_PRIVATE: c_int = 2;

    let file = File::open(path)?;
    let raw_len = file.metadata()?.len();
    let len = validate_mmap_len(raw_len)?;

    // Use the exact target ABI 64-bit `off_t` (`i64`) for `mmap`:
    // - 32-bit Linux (non-musl, e.g. glibc) and 32-bit Android expose `mmap64(..., i64)`.
    // - 64-bit Unix, 32-bit BSD/Darwin, and 32-bit musl all use 64-bit `off_t` (`i64`) in `mmap`.
    #[cfg(all(
        target_pointer_width = "32",
        any(all(target_os = "linux", not(target_env = "musl")), target_os = "android")
    ))]
    let ptr: *mut u8 = {
        extern "C" {
            fn mmap64(
                addr: *mut c_void,
                length: usize,
                prot: c_int,
                flags: c_int,
                fd: c_int,
                offset: i64,
            ) -> *mut c_void;
        }
        unsafe {
            mmap64(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            ) as *mut u8
        }
    };

    #[cfg(not(all(
        target_pointer_width = "32",
        any(all(target_os = "linux", not(target_env = "musl")), target_os = "android")
    )))]
    let ptr: *mut u8 = {
        extern "C" {
            fn mmap(
                addr: *mut c_void,
                length: usize,
                prot: c_int,
                flags: c_int,
                fd: c_int,
                offset: i64,
            ) -> *mut c_void;
        }
        unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            ) as *mut u8
        }
    };

    if ptr == (!0usize as *mut u8) {
        return Err(io::Error::last_os_error());
    }

    // Advise random access (MADV_RANDOM = 1 on Linux/macOS/BSD) for Block-Max WAND jumps.
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))]
    {
        extern "C" {
            fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
        }
        unsafe {
            let _ = madvise(ptr as *mut c_void, len, 1);
        }
    }

    Ok(Backing::Mmap { ptr, len })
}

#[cfg(all(not(unix), not(all(target_arch = "wasm32", target_os = "unknown"))))]
pub(crate) fn mmap_readonly(path: &Path) -> io::Result<Backing> {
    Ok(Backing::Owned(std::fs::read(path)?))
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
pub(crate) fn mmap_readonly(_path: &Path) -> io::Result<Backing> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "filesystem mmap is not available on wasm32-unknown-unknown; use PagedBpackEdgeView or Bpack::from_bytes",
    ))
}

/// Options controlling `.bpack` compilation.
#[derive(Clone, Debug, Default)]
pub struct BuildOptions {
    /// Explicit mapping from `fact.source.pack` to facet bit index (0..64).
    /// Any pack not listed here receives an automatic bit index in sorted
    /// pack-name order (modulo 64).
    pub pack_facets: HashMap<String, u8>,
}

impl BuildOptions {
    /// Lift these base `.bpack` options into [`InfiniteBuildOptions`] so optional Phase 21
    /// extension sections (`Tag 21..=24`) can be compiled and validated in one pass.
    #[inline]
    #[must_use]
    pub fn with_infinite_sections(self) -> InfiniteBuildOptions {
        InfiniteBuildOptions::from_base(self)
    }

    /// Stage an optional `TAG_SUMMARY_DAG` (`21`) payload or pre-framed `BINF` section.
    #[inline]
    #[must_use]
    pub fn with_summary_dag(self, section_or_payload: Vec<u8>) -> InfiniteBuildOptions {
        InfiniteBuildOptions::from_base(self).with_summary_dag(section_or_payload)
    }

    /// Stage an optional `TAG_BITEMPORAL_EPOCH` (`22`) payload or pre-framed `BINF` section.
    #[inline]
    #[must_use]
    pub fn with_bitemporal_epoch(self, section_or_payload: Vec<u8>) -> InfiniteBuildOptions {
        InfiniteBuildOptions::from_base(self).with_bitemporal_epoch(section_or_payload)
    }

    /// Stage an optional `TAG_POLAR_QJL_INDEX` (`23`) payload or pre-framed `BINF` section.
    #[inline]
    #[must_use]
    pub fn with_polar_qjl_index(self, section_or_payload: Vec<u8>) -> InfiniteBuildOptions {
        InfiniteBuildOptions::from_base(self).with_polar_qjl_index(section_or_payload)
    }

    /// Stage an optional `TAG_SUFFIX_AUTOMATON` (`24`) payload or pre-framed `BINF` section.
    #[inline]
    #[must_use]
    pub fn with_suffix_automaton(self, section_or_payload: Vec<u8>) -> InfiniteBuildOptions {
        InfiniteBuildOptions::from_base(self).with_suffix_automaton(section_or_payload)
    }

    /// Compile `store` + `index` into `.bpack` v2 bytes and atomically attach validated
    /// Infinite Context sections (`Tag 21..=24`).
    pub fn compile_with_infinite_sections<T: Tokenizer>(
        &self,
        store: &Store,
        index: &Index,
        tokenizer: &T,
        sections: &[(u32, &[u8])],
    ) -> io::Result<Vec<u8>> {
        let base = compile_to_bytes(store, index, tokenizer, self);
        if sections.is_empty() {
            return Ok(base);
        }
        attach_infinite_sections_to_bpack(&base, sections)
    }
}

/// Extended `.bpack` v2 compilation options pairing [`BuildOptions`] with optional
/// Phase 21 Infinite Context extension payloads (`Tag 21..=24`).
///
/// Keeps [`BuildOptions`] single-field struct-literal initialization 100% source-compatible
/// across existing callers while allowing atomic compile-time emission of `Tag 21..=24`.
#[derive(Clone, Debug, Default)]
pub struct InfiniteBuildOptions {
    /// Base `.bpack` compilation options (`pack_facets`).
    pub base: BuildOptions,
    /// Optional `TAG_SUMMARY_DAG` (`21`) payload or pre-framed `BINF` section bytes.
    pub summary_dag: Option<Vec<u8>>,
    /// Optional `TAG_BITEMPORAL_EPOCH` (`22`) payload or pre-framed `BINF` section bytes.
    pub bitemporal_epoch: Option<Vec<u8>>,
    /// Optional `TAG_POLAR_QJL_INDEX` (`23`) payload or pre-framed `BINF` section bytes.
    pub polar_qjl_index: Option<Vec<u8>>,
    /// Optional `TAG_SUFFIX_AUTOMATON` (`24`) payload or pre-framed `BINF` section bytes.
    pub suffix_automaton: Option<Vec<u8>>,
}

impl InfiniteBuildOptions {
    /// Create empty [`InfiniteBuildOptions`] with default base options and no extension sections.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct [`InfiniteBuildOptions`] wrapping an existing [`BuildOptions`].
    #[inline]
    #[must_use]
    pub fn from_base(base: BuildOptions) -> Self {
        Self {
            base,
            ..Self::default()
        }
    }

    /// Override explicit `pack_facets` bit assignments on `self.base`.
    #[inline]
    #[must_use]
    pub fn with_pack_facets(mut self, pack_facets: HashMap<String, u8>) -> Self {
        self.base.pack_facets = pack_facets;
        self
    }

    /// Attach an optional `TAG_SUMMARY_DAG` (`21`) payload or pre-framed `BINF` section.
    #[inline]
    #[must_use]
    pub fn with_summary_dag(mut self, bytes: Vec<u8>) -> Self {
        self.summary_dag = Some(bytes);
        self
    }

    /// Attach an optional `TAG_BITEMPORAL_EPOCH` (`22`) payload or pre-framed `BINF` section.
    #[inline]
    #[must_use]
    pub fn with_bitemporal_epoch(mut self, bytes: Vec<u8>) -> Self {
        self.bitemporal_epoch = Some(bytes);
        self
    }

    /// Attach an optional `TAG_POLAR_QJL_INDEX` (`23`) payload or pre-framed `BINF` section.
    #[inline]
    #[must_use]
    pub fn with_polar_qjl_index(mut self, bytes: Vec<u8>) -> Self {
        self.polar_qjl_index = Some(bytes);
        self
    }

    /// Attach an optional `TAG_SUFFIX_AUTOMATON` (`24`) payload or pre-framed `BINF` section.
    #[inline]
    #[must_use]
    pub fn with_suffix_automaton(mut self, bytes: Vec<u8>) -> Self {
        self.suffix_automaton = Some(bytes);
        self
    }

    /// Returns `true` if at least one `Tag 21..=24` section is configured.
    #[inline]
    #[must_use]
    pub fn has_any_infinite_sections(&self) -> bool {
        self.summary_dag.is_some()
            || self.bitemporal_epoch.is_some()
            || self.polar_qjl_index.is_some()
            || self.suffix_automaton.is_some()
    }

    fn collect_sections(&self) -> Vec<(u32, &[u8])> {
        let mut out = Vec::with_capacity(4);
        if let Some(ref b) = self.summary_dag {
            out.push((TAG_SUMMARY_DAG, b.as_slice()));
        }
        if let Some(ref b) = self.bitemporal_epoch {
            out.push((TAG_BITEMPORAL_EPOCH, b.as_slice()));
        }
        if let Some(ref b) = self.polar_qjl_index {
            out.push((TAG_POLAR_QJL_INDEX, b.as_slice()));
        }
        if let Some(ref b) = self.suffix_automaton {
            out.push((TAG_SUFFIX_AUTOMATON, b.as_slice()));
        }
        out
    }
}

/// Immutable, zero-copy `mmap`-backed knowledge pack (`.bpack` v1 and v2).
pub struct Bpack {
    backing: Backing,
    header: BpackHeader,
    sections: HashMap<u32, (usize, usize)>,
    facet_names: Vec<(u8, String)>,
    infinite_crc_status: [std::sync::OnceLock<Result<(), String>>; 4],
}

/// Alias for [`Bpack`] zero-copy view.
pub type BpackView = Bpack;

/// Encode a `u32` using unsigned LEB128 varint.
#[inline]
fn write_varint(mut v: u32, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7f) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Decode a `u32` unsigned LEB128 varint, advancing `pos`.
#[inline]
fn read_varint(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let mut result = 0u32;
    let mut shift = 0u32;
    while *pos < buf.len() {
        let byte = buf[*pos];
        *pos += 1;
        result |= ((byte & 0x7f) as u32) << shift;
        if (byte & 0x80) == 0 {
            return Some(result);
        }
        shift += 7;
        if shift >= 35 {
            return None;
        }
    }
    None
}

fn pad_to_align(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
}

fn fact_kind_code(k: FactKind) -> u16 {
    match k {
        FactKind::Assertion => 0,
        FactKind::Event => 1,
        FactKind::Preference => 2,
        FactKind::Instruction => 3,
    }
}



fn encode_day(d: Option<Day>) -> i32 {
    match d {
        None => DAY_NONE,
        Some(v) => v.clamp((DAY_NONE + 1) as i64, i32::MAX as i64) as i32,
    }
}

#[inline]
fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(b[off..off + 2].try_into().unwrap())
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

#[inline]
fn read_i32_le(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

#[inline]
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

fn write_header(h: &BpackHeader, out: &mut [u8]) {
    out[0..8].copy_from_slice(&h.magic);
    out[8..12].copy_from_slice(&h.version.to_le_bytes());
    out[12..16].copy_from_slice(&h.flags.to_le_bytes());
    out[16..24].copy_from_slice(&h.tokenizer_hash.to_le_bytes());
    out[24..28].copy_from_slice(&h.num_facts.to_le_bytes());
    out[28..32].copy_from_slice(&h.num_entities.to_le_bytes());
    out[32..36].copy_from_slice(&h.num_sections.to_le_bytes());
    out[36..40].copy_from_slice(&h.reserved.to_le_bytes());
    out[40..48].copy_from_slice(&h.doc_count.to_le_bytes());
    out[48..56].copy_from_slice(&h.checksum.to_le_bytes());
    out[56..64].copy_from_slice(&h.pad.to_le_bytes());
}

fn parse_header(b: &[u8]) -> io::Result<BpackHeader> {
    if b.len() < 64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "file smaller than 64B header",
        ));
    }
    let mut magic = [0u8; 8];
    magic.copy_from_slice(&b[0..8]);
    let version = read_u32_le(b, 8);
    let valid_magic_ver = (magic == BPACK_MAGIC_V1 && version == BPACK_VERSION_V1)
        || ((magic == BPACK_MAGIC || magic == BPACK_MAGIC_V1) && version == BPACK_VERSION);
    if !valid_magic_ver {
        if magic != BPACK_MAGIC && magic != BPACK_MAGIC_V1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid .bpack magic",
            ));
        }
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported .bpack version {version}"),
        ));
    }
    Ok(BpackHeader {
        magic,
        version,
        flags: read_u32_le(b, 12),
        tokenizer_hash: read_u64_le(b, 16),
        num_facts: read_u32_le(b, 24),
        num_entities: read_u32_le(b, 28),
        num_sections: read_u32_le(b, 32),
        reserved: read_u32_le(b, 36),
        doc_count: read_u64_le(b, 40),
        checksum: read_u64_le(b, 48),
        pad: read_u64_le(b, 56),
    })
}

/// Legacy `.bpack` v1 full-file FNV-1a checksum (`header[0..48] + body[64..]`).
fn compute_v1_checksum(buf: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in &buf[0..48] {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &byte in &buf[64..] {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// $O(1)$ `.bpack` v2 header + file-size + section-directory checksum (`< 1 µs` on `mmap` open,
/// touching only the first 4 KiB page regardless of total `.bpack` size).
fn compute_v2_header_checksum_with_total_len(buf: &[u8], dir_end: usize, total_len: usize) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in &buf[0..48] {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &byte in &(total_len as u64).to_le_bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &byte in &buf[64..dir_end] {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn reject_overlapping_sections(spans: impl Iterator<Item = (usize, usize)>) -> io::Result<()> {
    let mut spans: Vec<(usize, usize)> = spans.filter(|&(_, len)| len > 0).collect();
    spans.sort_unstable();
    if spans.windows(2).any(|w| w[0].0 + w[0].1 > w[1].0) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "overlapping sections"));
    }
    Ok(())
}

fn compute_v2_header_checksum(buf: &[u8], dir_end: usize) -> u64 {
    compute_v2_header_checksum_with_total_len(buf, dir_end, buf.len())
}

/// Full-payload FNV-1a stored in `BpackHeader::pad` for `.bpack` v2 (`verify_integrity()`).
fn compute_v2_payload_checksum(buf: &[u8], dir_end: usize) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in &buf[dir_end..] {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn encode_fact_meta_v1(m: &FactMeta, out: &mut Vec<u8>) {
    out.extend_from_slice(&m.fact_id_hash.to_le_bytes());
    out.extend_from_slice(&m.facet_mask.to_le_bytes());
    out.extend_from_slice(&m.block_off.to_le_bytes());
    out.extend_from_slice(&m.block_len.to_le_bytes());
    out.extend_from_slice(&m.kind_flags.to_le_bytes());
    out.extend_from_slice(&m.valid_from.to_le_bytes());
    out.extend_from_slice(&m.valid_to.to_le_bytes());
    out.extend_from_slice(&m.recorded_at.to_le_bytes());
    out.extend_from_slice(&m.title_off.to_le_bytes());
    out.extend_from_slice(&m.title_len.to_le_bytes());
    out.extend_from_slice(&m.source_pack_id.to_le_bytes());
    out.extend_from_slice(&m.span_start.to_le_bytes());
    out.extend_from_slice(&m.span_end.to_le_bytes());
    out.extend_from_slice(&m.pad.to_le_bytes());
}

fn decode_fact_meta_v1(b: &[u8]) -> FactMeta {
    FactMeta {
        fact_id_hash: read_u64_le(b, 0),
        facet_mask: read_u64_le(b, 8),
        block_off: read_u32_le(b, 16),
        block_len: read_u16_le(b, 20),
        kind_flags: read_u16_le(b, 22),
        valid_from: read_i32_le(b, 24),
        valid_to: read_i32_le(b, 28),
        recorded_at: read_i32_le(b, 32),
        title_off: read_u32_le(b, 36),
        title_len: read_u16_le(b, 40),
        source_pack_id: read_u16_le(b, 42),
        span_start: read_u32_le(b, 44),
        span_end: read_u32_le(b, 48),
        pad: read_u32_le(b, 52),
    }
}

fn encode_fact_meta_v2(m: &FactMetaV2, out: &mut Vec<u8>) {
    out.extend_from_slice(&m.fact_id_hash.to_le_bytes());
    out.extend_from_slice(&m.facet_mask.to_le_bytes());
    out.extend_from_slice(&m.block_off_lo.to_le_bytes());
    out.extend_from_slice(&m.block_off_hi.to_le_bytes());
    out.extend_from_slice(&m.block_len.to_le_bytes());
    out.extend_from_slice(&m.kind_flags.to_le_bytes());
    out.extend_from_slice(&m.title_len.to_le_bytes());
    out.extend_from_slice(&m.source_pack_id.to_le_bytes());
    out.extend_from_slice(&m.valid_from.to_le_bytes());
    out.extend_from_slice(&m.valid_to.to_le_bytes());
    out.extend_from_slice(&m.recorded_at.to_le_bytes());
    out.extend_from_slice(&m.title_off.to_le_bytes());
    out.extend_from_slice(&m.span_start.to_le_bytes());
    out.extend_from_slice(&m.content_bloom_and_span_len.to_le_bytes());
}

#[inline]
fn decode_fact_meta_v2(b: &[u8]) -> FactMetaV2 {
    FactMetaV2 {
        fact_id_hash: read_u64_le(b, 0),
        facet_mask: read_u64_le(b, 8),
        block_off_lo: read_u32_le(b, 16),
        block_off_hi: read_u16_le(b, 20),
        block_len: read_u16_le(b, 22),
        kind_flags: read_u16_le(b, 24),
        title_len: read_u16_le(b, 26),
        source_pack_id: read_u32_le(b, 28),
        valid_from: read_i32_le(b, 32),
        valid_to: read_i32_le(b, 36),
        recorded_at: read_i32_le(b, 40),
        title_off: read_u32_le(b, 44),
        span_start: read_u64_le(b, 48),
        content_bloom_and_span_len: read_u64_le(b, 56),
    }
}

fn encode_dict_entry_v1(e: &PostingDictEntry, out: &mut Vec<u8>) {
    out.extend_from_slice(&e.key.to_le_bytes());
    out.extend_from_slice(&e.offset.to_le_bytes());
    out.extend_from_slice(&e.byte_len.to_le_bytes());
    out.extend_from_slice(&e.df.to_le_bytes());
    out.extend_from_slice(&e.num_blocks.to_le_bytes());
    out.extend_from_slice(&e.max_score_bits.to_le_bytes());
}

fn decode_dict_entry_v1_as_v2(b: &[u8]) -> PostingDictEntryV2 {
    PostingDictEntryV2 {
        key: read_u64_le(b, 0),
        offset: read_u64_le(b, 8),
        byte_len: read_u32_le(b, 16) as u64,
        df: read_u32_le(b, 20),
        num_blocks: read_u32_le(b, 24),
        max_score_bits: read_u32_le(b, 28),
        reserved: 0,
    }
}

fn encode_dict_entry_v2(e: &PostingDictEntryV2, out: &mut Vec<u8>) {
    out.extend_from_slice(&e.key.to_le_bytes());
    out.extend_from_slice(&e.offset.to_le_bytes());
    out.extend_from_slice(&e.byte_len.to_le_bytes());
    out.extend_from_slice(&e.df.to_le_bytes());
    out.extend_from_slice(&e.num_blocks.to_le_bytes());
    out.extend_from_slice(&e.max_score_bits.to_le_bytes());
    out.extend_from_slice(&e.reserved.to_le_bytes());
}

#[inline]
fn decode_dict_entry_v2(b: &[u8]) -> PostingDictEntryV2 {
    PostingDictEntryV2 {
        key: read_u64_le(b, 0),
        offset: read_u64_le(b, 8),
        byte_len: read_u64_le(b, 16),
        df: read_u32_le(b, 24),
        num_blocks: read_u32_le(b, 28),
        max_score_bits: read_u32_le(b, 32),
        reserved: read_u32_le(b, 36),
    }
}

/// Build legacy `.bpack` v1 interleaved Block-Max postings and 32B dictionary.
fn build_block_max_channel_v1(
    postings_map: &HashMap<u64, Vec<u32>>,
    doc_count: u64,
    fact_kind_weights: &[f32],
) -> (Vec<u8>, Vec<u8>) {
    let mut keys: Vec<u64> = postings_map.keys().copied().collect();
    keys.sort_unstable();

    let mut dict_bytes = Vec::with_capacity(keys.len() * 32);
    let mut post_bytes = Vec::new();
    let n = doc_count.max(1) as f64;

    for key in keys {
        let docs = &postings_map[&key];
        if docs.is_empty() {
            continue;
        }
        let df = docs.len() as u32;
        let surprisal = (n / df as f64).log2() as f32;
        let start_off = post_bytes.len() as u64;
        let mut global_max: f32 = 0.0;
        let mut num_blocks: u32 = 0;

        for chunk in docs.chunks(BLOCK_SIZE) {
            num_blocks += 1;
            let last_doc = *chunk.last().unwrap();
            let mut block_max: f32 = 0.0;
            for &d in chunk {
                let s = surprisal * fact_kind_weights[d as usize];
                if s > block_max {
                    block_max = s;
                }
            }
            if block_max > global_max {
                global_max = block_max;
            }

            let mut delta_buf = Vec::with_capacity(chunk.len() * 2);
            let mut prev = 0u32;
            for (i, &d) in chunk.iter().enumerate() {
                let delta = if i == 0 { d } else { d - prev };
                write_varint(delta, &mut delta_buf);
                prev = d;
            }

            post_bytes.extend_from_slice(&last_doc.to_le_bytes());
            post_bytes.extend_from_slice(&block_max.to_bits().to_le_bytes());
            post_bytes.extend_from_slice(&(chunk.len() as u16).to_le_bytes());
            post_bytes.extend_from_slice(&(delta_buf.len() as u16).to_le_bytes());
            post_bytes.extend_from_slice(&delta_buf);
        }

        let byte_len = (post_bytes.len() as u64 - start_off) as u32;
        let entry = PostingDictEntry {
            key,
            offset: start_off,
            byte_len,
            df,
            num_blocks,
            max_score_bits: global_max.to_bits(),
        };
        encode_dict_entry_v1(&entry, &mut dict_bytes);
    }

    (dict_bytes, post_bytes)
}

/// Build `.bpack` v2 separated-skip Block-Max postings (`[BlockSkipEntry(12B); B]` + `[varint_payloads]`)
/// and 40B dictionary entries (`u64` byte length).
fn build_block_max_channel_v2(
    postings_map: &HashMap<u64, Vec<u32>>,
    doc_count: u64,
    fact_kind_weights: &[f32],
) -> (Vec<u8>, Vec<u8>) {
    let mut keys: Vec<u64> = postings_map.keys().copied().collect();
    keys.sort_unstable();

    let mut dict_bytes = Vec::with_capacity(keys.len() * 40);
    let mut post_bytes = Vec::new();
    let n = doc_count.max(1) as f64;

    let mut skip_buf: Vec<u8> = Vec::new();
    let mut payload_buf: Vec<u8> = Vec::new();

    for key in keys {
        let docs = &postings_map[&key];
        if docs.is_empty() {
            continue;
        }
        let df = docs.len() as u32;
        let surprisal = (n / df as f64).log2() as f32;
        let start_off = post_bytes.len() as u64;
        let mut global_max: f32 = 0.0;
        let num_blocks = docs.len().div_ceil(BLOCK_SIZE) as u32;

        skip_buf.clear();
        skip_buf.reserve((num_blocks as usize) * 12);
        payload_buf.clear();
        payload_buf.reserve(docs.len() * 2);

        for chunk in docs.chunks(BLOCK_SIZE) {
            let last_doc = *chunk.last().unwrap();
            let mut block_max: f32 = 0.0;
            for &d in chunk {
                let s = surprisal * fact_kind_weights[d as usize];
                if s > block_max {
                    block_max = s;
                }
            }
            if block_max > global_max {
                global_max = block_max;
            }

            let mut prev = 0u32;
            for (i, &d) in chunk.iter().enumerate() {
                let delta = if i == 0 { d } else { d - prev };
                write_varint(delta, &mut payload_buf);
                prev = d;
            }
            let rel_payload_end = payload_buf.len().min(u32::MAX as usize) as u32;
            skip_buf.extend_from_slice(&last_doc.to_le_bytes());
            skip_buf.extend_from_slice(&block_max.to_bits().to_le_bytes());
            skip_buf.extend_from_slice(&rel_payload_end.to_le_bytes());
        }

        post_bytes.extend_from_slice(&skip_buf);
        post_bytes.extend_from_slice(&payload_buf);

        let byte_len = post_bytes.len() as u64 - start_off;
        let entry = PostingDictEntryV2 {
            key,
            offset: start_off,
            byte_len,
            df,
            num_blocks,
            max_score_bits: global_max.to_bits(),
            reserved: 0,
        };
        encode_dict_entry_v2(&entry, &mut dict_bytes);
    }

    (dict_bytes, post_bytes)
}

/// Encode one script's phonetic consonant-skeleton CSR + 2-char prefix/suffix bucket index +
/// delta-varint `dense_id` postings for zero-copy `TAG_PHONETIC_INDEX` lookup.
fn encode_phonetic_subtable(map: &HashMap<String, Vec<u32>>) -> Vec<u8> {
    let mut skels: Vec<(&String, &Vec<u32>)> = map
        .iter()
        .filter(|(k, v)| k.len() >= 2 && !v.is_empty())
        .collect();
    skels.sort_unstable_by(|a, b| a.0.cmp(b.0));

    let num_skels = skels.len() as u32;
    let mut skel_entries = Vec::with_capacity(skels.len() * 24);
    let mut str_pool = Vec::new();
    let mut postings = Vec::new();
    let mut prefix_pairs: Vec<(u16, u32)> = Vec::with_capacity(skels.len());
    let mut suffix_pairs: Vec<(u16, u32)> = Vec::with_capacity(skels.len());

    for (sid, (skel, docs)) in skels.iter().enumerate() {
        let sb = skel.as_bytes();
        let str_off = str_pool.len() as u32;
        let str_len = sb.len().min(u16::MAX as usize) as u16;
        str_pool.extend_from_slice(&sb[..str_len as usize]);

        let post_off = postings.len() as u64;
        let mut prev = 0u32;
        for (i, &d) in docs.iter().enumerate() {
            let delta = if i == 0 { d } else { d - prev };
            write_varint(delta, &mut postings);
            prev = d;
        }
        let post_byte_len = ((postings.len() as u64) - post_off).min(u32::MAX as u64) as u32;
        let df = docs.len() as u32;

        // SkelEntry (24B): str_off(u32), df(u32), post_off(u64), post_byte_len(u32), str_len(u16), pad(u16)
        skel_entries.extend_from_slice(&str_off.to_le_bytes());
        skel_entries.extend_from_slice(&df.to_le_bytes());
        skel_entries.extend_from_slice(&post_off.to_le_bytes());
        skel_entries.extend_from_slice(&post_byte_len.to_le_bytes());
        skel_entries.extend_from_slice(&str_len.to_le_bytes());
        skel_entries.extend_from_slice(&0u16.to_le_bytes());

        let pre2 = u16::from_le_bytes([sb[0], sb[1]]);
        let suf2 = u16::from_le_bytes([sb[sb.len() - 2], sb[sb.len() - 1]]);
        prefix_pairs.push((pre2, sid as u32));
        suffix_pairs.push((suf2, sid as u32));
    }

    fn build_u16_bucket_csr(mut pairs: Vec<(u16, u32)>) -> (u32, Vec<u8>, u32, Vec<u8>) {
        pairs.sort_unstable();
        let mut buckets = Vec::new();
        let mut ids = Vec::with_capacity(pairs.len() * 4);
        let mut i = 0usize;
        let mut num_buckets = 0u32;
        while i < pairs.len() {
            let key = pairs[i].0;
            let start = i;
            while i < pairs.len() && pairs[i].0 == key {
                ids.extend_from_slice(&pairs[i].1.to_le_bytes());
                i += 1;
            }
            let count = (i - start) as u32;
            buckets.extend_from_slice(&key.to_le_bytes());
            buckets.extend_from_slice(&0u16.to_le_bytes());
            buckets.extend_from_slice(&(start as u32).to_le_bytes());
            buckets.extend_from_slice(&count.to_le_bytes());
            num_buckets += 1;
        }
        (num_buckets, buckets, pairs.len() as u32, ids)
    }

    let (num_pre_b, pre_buckets, pre_ids_cnt, pre_ids) = build_u16_bucket_csr(prefix_pairs);
    let (num_suf_b, suf_buckets, suf_ids_cnt, suf_ids) = build_u16_bucket_csr(suffix_pairs);

    let mut out = Vec::with_capacity(
        32 + skel_entries.len()
            + pre_buckets.len()
            + pre_ids.len()
            + suf_buckets.len()
            + suf_ids.len()
            + str_pool.len()
            + postings.len(),
    );
    out.extend_from_slice(&num_skels.to_le_bytes());
    out.extend_from_slice(&num_pre_b.to_le_bytes());
    out.extend_from_slice(&num_suf_b.to_le_bytes());
    out.extend_from_slice(&(skel_entries.len() as u32).to_le_bytes());
    out.extend_from_slice(&pre_ids_cnt.to_le_bytes());
    out.extend_from_slice(&suf_ids_cnt.to_le_bytes());
    out.extend_from_slice(&(str_pool.len() as u32).to_le_bytes());
    out.extend_from_slice(&(postings.len() as u32).to_le_bytes());

    out.extend_from_slice(&skel_entries);
    out.extend_from_slice(&pre_buckets);
    out.extend_from_slice(&pre_ids);
    out.extend_from_slice(&suf_buckets);
    out.extend_from_slice(&suf_ids);
    out.extend_from_slice(&str_pool);
    out.extend_from_slice(&postings);
    out
}

fn encode_phonetic_section(
    kata_map: &HashMap<String, Vec<u32>>,
    ascii_map: &HashMap<String, Vec<u32>>,
) -> Vec<u8> {
    let kata_sub = encode_phonetic_subtable(kata_map);
    let ascii_sub = encode_phonetic_subtable(ascii_map);
    let mut out = Vec::with_capacity(16 + kata_sub.len() + ascii_sub.len());
    out.extend_from_slice(&(kata_sub.len() as u64).to_le_bytes());
    out.extend_from_slice(&(ascii_sub.len() as u64).to_le_bytes());
    out.extend_from_slice(&kata_sub);
    out.extend_from_slice(&ascii_sub);
    out
}

struct ParsedPhoneticSub<'a> {
    num_skels: usize,
    num_pre_b: usize,
    num_suf_b: usize,
    skel_entries: &'a [u8],
    pre_buckets: &'a [u8],
    pre_ids: &'a [u8],
    suf_buckets: &'a [u8],
    suf_ids: &'a [u8],
    str_pool: &'a [u8],
    postings: &'a [u8],
}

impl<'a> ParsedPhoneticSub<'a> {
    fn parse(sub: &'a [u8]) -> Option<Self> {
        if sub.len() < 32 {
            return None;
        }
        let num_skels = read_u32_le(sub, 0) as usize;
        let num_pre_b = read_u32_le(sub, 4) as usize;
        let num_suf_b = read_u32_le(sub, 8) as usize;
        let skel_entries_len = read_u32_le(sub, 12) as usize;
        let pre_ids_cnt = read_u32_le(sub, 16) as usize;
        let suf_ids_cnt = read_u32_le(sub, 20) as usize;
        let str_pool_len = read_u32_le(sub, 24) as usize;
        let postings_len = read_u32_le(sub, 28) as usize;

        if num_skels.checked_mul(24)? != skel_entries_len {
            return None;
        }
        let pre_b_len = num_pre_b.checked_mul(12)?;
        let pre_i_len = pre_ids_cnt.checked_mul(4)?;
        let suf_b_len = num_suf_b.checked_mul(12)?;
        let suf_i_len = suf_ids_cnt.checked_mul(4)?;

        let o1 = 32usize.checked_add(skel_entries_len)?;
        let o2 = o1.checked_add(pre_b_len)?;
        let o3 = o2.checked_add(pre_i_len)?;
        let o4 = o3.checked_add(suf_b_len)?;
        let o5 = o4.checked_add(suf_i_len)?;
        let o6 = o5.checked_add(str_pool_len)?;
        let o7 = o6.checked_add(postings_len)?;
        if o7 > sub.len() {
            return None;
        }
        Some(Self {
            num_skels,
            num_pre_b,
            num_suf_b,
            skel_entries: &sub[32..o1],
            pre_buckets: &sub[o1..o2],
            pre_ids: &sub[o2..o3],
            suf_buckets: &sub[o3..o4],
            suf_ids: &sub[o4..o5],
            str_pool: &sub[o5..o6],
            postings: &sub[o6..o7],
        })
    }

    fn collect_bucket_ids(
        buckets: &[u8],
        num_b: usize,
        ids_buf: &[u8],
        target_key: u16,
        out: &mut Vec<u32>,
    ) {
        let mut lo = 0usize;
        let mut hi = num_b;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let k = read_u16_le(buckets, mid * 12);
            if k < target_key {
                lo = mid + 1;
            } else if k > target_key {
                hi = mid;
            } else {
                let start = read_u32_le(buckets, mid * 12 + 4) as usize;
                let count = read_u32_le(buckets, mid * 12 + 8) as usize;
                if let Some(end) = start.checked_add(count) {
                    if let Some(byte_end) = end.checked_mul(4) {
                        if byte_end <= ids_buf.len() {
                            let byte_start = start * 4;
                            for chunk in ids_buf[byte_start..byte_end].chunks_exact(4) {
                                out.push(u32::from_le_bytes(chunk.try_into().unwrap()));
                            }
                        }
                    }
                }
                return;
            }
        }
    }

    fn skel_record(&self, sid: u32) -> Option<(&'a str, u32, &'a [u8])> {
        let idx = sid as usize;
        if idx >= self.num_skels {
            return None;
        }
        let base = idx * 24;
        let str_off = read_u32_le(self.skel_entries, base) as usize;
        let df = read_u32_le(self.skel_entries, base + 4);
        let post_off = usize::try_from(read_u64_le(self.skel_entries, base + 8)).ok()?;
        let post_len = read_u32_le(self.skel_entries, base + 16) as usize;
        let str_len = read_u16_le(self.skel_entries, base + 20) as usize;

        let str_end = str_off.checked_add(str_len)?;
        let post_end = post_off.checked_add(post_len)?;
        if str_end > self.str_pool.len() || post_end > self.postings.len() {
            return None;
        }
        let s = std::str::from_utf8(&self.str_pool[str_off..str_end]).ok()?;
        Some((s, df, &self.postings[post_off..post_end]))
    }
}

/// Compile an in-memory `Store` + `Index` into `.bpack` v2 bytes.
pub fn compile_to_bytes<T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    opts: &BuildOptions,
) -> Vec<u8> {
    compile_to_bytes_with_version(store, index, tokenizer, opts, BPACK_VERSION, None)
}

/// Compile an in-memory `Store` + `Index` paired with its verbatim `source_text` into `.bpack` v2 bytes,
/// extracting exact `.bsrc`-aligned parent headings and `<= 96B` guard spans into `TAG_SPAN_SCOPE`.
pub fn compile_to_bytes_with_source<T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    opts: &BuildOptions,
    source_text: &str,
) -> Vec<u8> {
    compile_to_bytes_with_version(
        store,
        index,
        tokenizer,
        opts,
        BPACK_VERSION,
        Some(source_text),
    )
}

/// Compile an in-memory `Store` + `Index` into legacy `.bpack` v1 bytes (for backward-compatibility tests).
pub fn compile_to_bytes_v1<T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    opts: &BuildOptions,
) -> Vec<u8> {
    compile_to_bytes_with_version(store, index, tokenizer, opts, BPACK_VERSION_V1, None)
}

fn compile_to_bytes_with_version<T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    opts: &BuildOptions,
    format_version: u32,
    source_text: Option<&str>,
) -> Vec<u8> {
    let is_v2 = format_version >= BPACK_VERSION;

    // 1. Canonical deterministic ordering of facts by FactId ascending.
    let mut facts: Vec<&Fact> = store.all_facts().collect();
    facts.sort_unstable_by_key(|f| f.id);

    let num_facts = facts.len() as u32;
    let mut fact_id_to_dense: HashMap<FactId, u32> = HashMap::with_capacity(facts.len());
    for (idx, f) in facts.iter().enumerate() {
        fact_id_to_dense.insert(f.id, idx as u32);
    }

    // 2. Assign 32-bit source pack IDs, facet bits (0..64), and encode Facet table section.
    let mut unique_packs: HashSet<&str> = HashSet::new();
    for f in &facts {
        unique_packs.insert(f.source.pack.as_str());
    }
    let mut pack_names: Vec<&str> = unique_packs.into_iter().collect();
    pack_names.sort_unstable();
    let num_packs = pack_names.len();
    let mut pack_to_id: HashMap<&str, u32> = HashMap::with_capacity(num_packs);
    let mut pack_facet_bits: Vec<u8> = Vec::with_capacity(num_packs);
    let mut facet_table = Vec::new();
    facet_table.extend_from_slice(&(num_packs as u32).to_le_bytes());
    for (idx, &name) in pack_names.iter().enumerate() {
        pack_to_id.insert(name, idx as u32);
        let bit = opts
            .pack_facets
            .get(name)
            .copied()
            .unwrap_or((idx % 64) as u8);
        pack_facet_bits.push(bit);
        let nb = truncate_utf8_bytes(name, u16::MAX as usize);
        facet_table.push(bit);
        facet_table.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        facet_table.extend_from_slice(nb);
    }
    drop(pack_names);

    // Determine whether all tokens fit in packed u24 (3 bytes/token).
    let use_u24 = is_v2
        && facts
            .iter()
            .all(|f| f.block.tokens.iter().all(|&t| t <= U24_MAX));

    // 3. Build StringPool, TokenArena, FactMeta[], per-fact weights, and v2 PhoneticIndex.
    let mut string_pool: Vec<u8> = Vec::new();
    let mut token_arena: Vec<u8> = Vec::new();
    let mut fact_metas: Vec<u8> = Vec::with_capacity(facts.len() * if is_v2 { 64 } else { 56 });
    let mut ext_span_lens: Vec<(u32, u64)> = Vec::new();
    let mut fact_kind_weights: Vec<f32> = Vec::with_capacity(facts.len());
    let mut token_word_offset: u64 = 0;

    let mut kata_phon_map: HashMap<String, Vec<u32>> = HashMap::new();
    let mut ascii_phon_map: HashMap<String, Vec<u32>> = HashMap::new();

    // Pre-decode v2 fact token blocks once so content_bloom40, PhoneticIndex, and TAG_SPAN_SCOPE
    // share the decoded text with zero extra BPE decode calls.
    let mut decoded_v2_stmts: Vec<String> = if is_v2 {
        facts
            .iter()
            .map(|f| {
                if f.block.tokens.is_empty() {
                    String::new()
                } else {
                    tokenizer.decode(&f.block.tokens)
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let span_scope_section: Vec<u8> = if is_v2 {
        let scope_records: Vec<SpanScopeRecord> = if let Some(src) = source_text {
            let spans: Vec<(usize, usize)> = facts.iter().map(|f| f.source.span).collect();
            let subj_hints: Vec<Option<&str>> =
                facts.iter().map(|f| f.subject.as_deref()).collect();
            let mut batch = extract_span_scopes_batch(src, &spans, Some(&subj_hints));
            for (idx, f) in facts.iter().enumerate() {
                let (s, e) = f.source.span;
                let valid_in_src =
                    s < e && e <= src.len() && src.is_char_boundary(s) && src.is_char_boundary(e);
                if !valid_in_src {
                    batch[idx] = build_scope_record_from_decoded_fact(
                        &decoded_v2_stmts[idx],
                        (0, 0),
                        None,
                        f.subject.as_deref(),
                    );
                }
            }
            batch
        } else {
            // Infer per-pack `.bsrc` heading spans when all non-empty direct spans in a pack form
            // a single disjoint coordinate space (as produced by `SentenceAtomizer` / `babelea export`).
            let mut pack_direct_spans: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_packs];
            let mut pack_headings: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_packs];
            for (idx, f) in facts.iter().enumerate() {
                let Some(&pid) = pack_to_id.get(f.source.pack.as_str()) else {
                    continue;
                };
                let p = pid as usize;
                let (s, e) = f.source.span;
                if f.derived_from.is_empty() && s < e {
                    pack_direct_spans[p].push((s, e));
                    let dec = &decoded_v2_stmts[idx];
                    if dec.len() == e - s {
                        if let Some((rel_hs, rel_he)) = parse_heading_line_rel(dec) {
                            pack_headings[p].push((s + rel_hs, s + rel_he));
                        }
                    }
                }
            }
            let mut valid_pack_headings: Vec<Option<Vec<(usize, usize)>>> =
                Vec::with_capacity(num_packs);
            for p in 0..num_packs {
                let spans = &mut pack_direct_spans[p];
                spans.sort_unstable();
                spans.dedup();
                let disjoint = spans.windows(2).all(|w| w[0].1 <= w[1].0);
                if disjoint && !pack_headings[p].is_empty() {
                    let mut hs = std::mem::take(&mut pack_headings[p]);
                    hs.sort_unstable();
                    hs.dedup();
                    valid_pack_headings.push(Some(hs));
                } else {
                    valid_pack_headings.push(None);
                }
            }

            facts
                .iter()
                .enumerate()
                .map(|(idx, f)| {
                    let pid = pack_to_id.get(f.source.pack.as_str()).copied().unwrap_or(0) as usize;
                    let headings = valid_pack_headings
                        .get(pid)
                        .and_then(|opt| opt.as_deref());
                    build_scope_record_from_decoded_fact(
                        &decoded_v2_stmts[idx],
                        f.source.span,
                        headings,
                        f.subject.as_deref(),
                    )
                })
                .collect()
        };
        encode_scope_section(&scope_records)
    } else {
        Vec::new()
    };

    for (dense_idx, f) in facts.iter().enumerate() {
        let dense_id = dense_idx as u32;
        let kw = kind_weight(f.kind) as f32;
        fact_kind_weights.push(kw);

        let block_off64 = token_word_offset.min(U48_MAX);
        let block_len = f.block.tokens.len().min(u16::MAX as usize) as u16;
        if use_u24 {
            for &tok in &f.block.tokens[..block_len as usize] {
                let le = tok.to_le_bytes();
                token_arena.push(le[0]);
                token_arena.push(le[1]);
                token_arena.push(le[2]);
            }
        } else {
            for &tok in &f.block.tokens[..block_len as usize] {
                token_arena.extend_from_slice(&tok.to_le_bytes());
            }
        }
        token_word_offset = token_word_offset.saturating_add(block_len as u64);

        let (title_off, title_len) = if let Some(ref t) = f.source.title {
            let off = string_pool.len().min(u32::MAX as usize) as u32;
            let bytes = truncate_utf8_bytes(t, u16::MAX as usize);
            string_pool.extend_from_slice(bytes);
            (off, bytes.len() as u16)
        } else {
            (0, 0)
        };

        let mut flags = fact_kind_code(f.kind);
        if !f.derived_from.is_empty() {
            flags |= FLAG_DERIVED;
        }
        if f.validity_explicit {
            flags |= FLAG_EXPLICIT_VALIDITY;
        }
        if f.superseded_by.is_some() {
            flags |= FLAG_SUPERSEDED;
        }

        let source_pack_id = *pack_to_id.get(f.source.pack.as_str()).unwrap_or(&0);
        let facet_bit = pack_facet_bits
            .get(source_pack_id as usize)
            .copied()
            .unwrap_or(0);
        let facet_mask = 1u64 << (facet_bit & 63);

        if is_v2 {
            let content_bloom40 = if !f.block.tokens.is_empty() {
                let decoded = std::mem::take(&mut decoded_v2_stmts[dense_idx]);
                if f.superseded_by.is_none() {
                    for pt in crate::reasoning::extract_phonetic_tokens(&decoded) {
                        let list = if pt.is_katakana {
                            kata_phon_map.entry(pt.skeleton).or_default()
                        } else {
                            ascii_phon_map.entry(pt.skeleton).or_default()
                        };
                        if list.last() != Some(&dense_id) {
                            list.push(dense_id);
                        }
                    }
                }
                let mut bmask = crate::reasoning::compute_fact_content_bloom40(&decoded);
                drop(decoded);
                for ent in &f.entities {
                    for seq in &ent.alias_token_seqs {
                        if !seq.is_empty() {
                            bmask |= crate::reasoning::compute_fact_content_bloom40(&tokenizer.decode(seq));
                        }
                    }
                }
                for seq in &f.predicate_token_seqs {
                    if !seq.is_empty() {
                        bmask |= crate::reasoning::compute_fact_content_bloom40(&tokenizer.decode(seq));
                    }
                }
                bmask
            } else {
                0
            };

            let span_start = f.source.span.0 as u64;
            let raw_span_len = f.source.span.1.saturating_sub(f.source.span.0) as u64;
            let span_len24 = if raw_span_len > U24_MAX as u64 {
                flags |= FLAG_SPAN_LEN_OVERFLOW;
                ext_span_lens.push((dense_id, raw_span_len));
                0u64
            } else {
                raw_span_len
            };
            let content_bloom_and_span_len = (content_bloom40 << 24) | span_len24;

            let meta_v2 = FactMetaV2 {
                fact_id_hash: f.id,
                facet_mask,
                block_off_lo: (block_off64 & 0xffff_ffff) as u32,
                block_off_hi: ((block_off64 >> 32) & 0xffff) as u16,
                block_len,
                kind_flags: flags,
                title_len,
                source_pack_id,
                valid_from: encode_day(f.valid_from),
                valid_to: encode_day(f.valid_to),
                recorded_at: encode_day(Some(f.recorded_at)),
                title_off,
                span_start,
                content_bloom_and_span_len,
            };
            encode_fact_meta_v2(&meta_v2, &mut fact_metas);
        } else {
            let meta_v1 = FactMeta {
                fact_id_hash: f.id,
                facet_mask,
                block_off: block_off64.min(u32::MAX as u64) as u32,
                block_len,
                kind_flags: flags,
                valid_from: encode_day(f.valid_from),
                valid_to: encode_day(f.valid_to),
                recorded_at: encode_day(Some(f.recorded_at)),
                title_off,
                title_len,
                source_pack_id: source_pack_id.min(u16::MAX as u32) as u16,
                span_start: f.source.span.0.min(u32::MAX as usize) as u32,
                span_end: f.source.span.1.min(u32::MAX as usize) as u32,
                pad: 0,
            };
            encode_fact_meta_v1(&meta_v1, &mut fact_metas);
        }
    }
    drop(decoded_v2_stmts);
    drop(pack_to_id);
    drop(pack_facet_bits);

    if use_u24 && !token_arena.is_empty() {
        // 1 trailing zero byte allows branchless 4-byte little-endian reads on the last u24 token.
        token_arena.push(0);
    }

    // 4. Encode one channel at a time so the dense posting lists do not
    // coexist with one another or with the final assembled buffer.
    let dense_ids = |ids: &[FactId]| {
        let mut dense: Vec<_> = ids
            .iter()
            .filter_map(|id| fact_id_to_dense.get(id).copied())
            .collect();
        dense.sort_unstable();
        dense.dedup();
        dense
    };
    let build_channel = if is_v2 {
        build_block_max_channel_v2
    } else {
        build_block_max_channel_v1
    };
    let mut tok_postings = HashMap::new();
    for (&tok, ids) in &index.postings {
        let dense = dense_ids(ids);
        if !dense.is_empty() {
            tok_postings.insert(tok as u64, dense);
        }
    }
    let (shard_bloom, phonetic_section) = if is_v2 {
        (
            build_shard_bloom_from_maps(
                tok_postings.keys().copied(),
                kata_phon_map.keys(),
                ascii_phon_map.keys(),
            ),
            encode_phonetic_section(&kata_phon_map, &ascii_phon_map),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    drop(kata_phon_map);
    drop(ascii_phon_map);
    let (tok_dict, tok_post) = build_channel(&tok_postings, index.doc_count, &fact_kind_weights);
    drop(tok_postings);

    let mut word_postings = HashMap::new();
    for (&wh, ids) in &index.word_postings {
        let dense = dense_ids(ids);
        if !dense.is_empty() {
            word_postings.insert(wh, dense);
        }
    }
    let (word_dict, word_post) = build_channel(&word_postings, index.doc_count, &fact_kind_weights);
    drop(word_postings);

    let mut ent_postings: HashMap<u64, Vec<u32>> = HashMap::new();
    for (surf, ids) in &index.entity_postings {
        let key = fnv1a(surf.to_lowercase().as_bytes());
        let entry = ent_postings.entry(key).or_default();
        for id in ids {
            if let Some(&d) = fact_id_to_dense.get(id) {
                entry.push(d);
            }
        }
    }
    drop(fact_id_to_dense);
    for v in ent_postings.values_mut() {
        v.sort_unstable();
        v.dedup();
    }
    let num_entities = ent_postings.len() as u32;
    let (ent_dict, ent_post) = build_channel(&ent_postings, index.doc_count, &fact_kind_weights);
    drop(ent_postings);
    drop(fact_kind_weights);

    // 5. Build Alias & Predicate CSR:
    let mut alias_offsets: Vec<u64> = Vec::with_capacity(facts.len() + 1);
    let mut alias_payload: Vec<u8> = Vec::new();
    for f in &facts {
        alias_offsets.push(alias_payload.len() as u64);
        for ent in &f.entities {
            for seq in &ent.alias_token_seqs {
                if seq.is_empty() || seq.len() > u16::MAX as usize {
                    continue;
                }
                alias_payload.push(0u8);
                alias_payload.extend_from_slice(&(seq.len() as u16).to_le_bytes());
                for &t in seq {
                    alias_payload.extend_from_slice(&t.to_le_bytes());
                }
            }
        }
        for seq in &f.predicate_token_seqs {
            if seq.is_empty() || seq.len() > u16::MAX as usize {
                continue;
            }
            alias_payload.push(1u8);
            alias_payload.extend_from_slice(&(seq.len() as u16).to_le_bytes());
            for &t in seq {
                alias_payload.extend_from_slice(&t.to_le_bytes());
            }
        }
    }
    alias_offsets.push(alias_payload.len() as u64);
    let alias_u64 = is_v2 && alias_payload.len() > (u32::MAX as usize);
    let mut alias_csr = Vec::with_capacity(
        alias_offsets.len() * if alias_u64 { 8 } else { 4 } + alias_payload.len(),
    );
    if alias_u64 {
        for off in alias_offsets {
            alias_csr.extend_from_slice(&off.to_le_bytes());
        }
    } else {
        for off in alias_offsets {
            alias_csr.extend_from_slice(&(off.min(u32::MAX as u64) as u32).to_le_bytes());
        }
    }
    alias_csr.extend_from_slice(&alias_payload);
    drop(alias_payload);

    // 6. Build RelationGraph CSR (sorted by src_entity_hash ascending for O(log E) range lookup).
    // Phase 15 (#117): emit all multi-edge relations (relation + extra_relations + typed_edges)
    // across all 3 rel_kind namespaces while preserving edge_flags.
    let mut rel_edges: Vec<CompactRelationEdge> = Vec::new();
    for (idx, f) in facts.iter().enumerate() {
        if f.superseded_by.is_some() {
            continue;
        }
        for edge in f.all_typed_edges() {
            let src_h = fnv1a(edge.subject.to_lowercase().as_bytes());
            let dst_h = fnv1a(edge.object.to_lowercase().as_bytes());
            let rk = edge.kind.as_u8();
            let flags = edge.edge_flags;
            rel_edges.push(CompactRelationEdge {
                src_entity_hash: src_h,
                dst_entity_hash: dst_h,
                fact_dense_id: idx as u32,
                rel_kind: rk,
                direction: 0,
                edge_flags: flags,
            });
            rel_edges.push(CompactRelationEdge {
                src_entity_hash: dst_h,
                dst_entity_hash: src_h,
                fact_dense_id: idx as u32,
                rel_kind: rk,
                direction: 1,
                edge_flags: flags,
            });
        }
    }
    drop(facts);
    rel_edges.sort_unstable_by_key(|e| {
        (
            e.src_entity_hash,
            e.direction,
            e.fact_dense_id,
            e.dst_entity_hash,
            e.rel_kind,
            e.edge_flags,
        )
    });
    rel_edges.dedup();
    let mut rel_csr = Vec::with_capacity(rel_edges.len() * 24);
    for e in rel_edges {
        rel_csr.extend_from_slice(&e.src_entity_hash.to_le_bytes());
        rel_csr.extend_from_slice(&e.dst_entity_hash.to_le_bytes());
        rel_csr.extend_from_slice(&e.fact_dense_id.to_le_bytes());
        rel_csr.push(e.rel_kind);
        rel_csr.push(e.direction);
        rel_csr.extend_from_slice(&e.edge_flags.to_le_bytes());
    }

    // 7. Assemble file with 64-byte section alignment (Facet table already encoded in step 2).
    let mut sections_data: Vec<(u32, Vec<u8>)> = vec![
        (TAG_FACT_META, fact_metas),
        (TAG_TOKEN_ARENA, token_arena),
        (TAG_TOKEN_DICT, tok_dict),
        (TAG_TOKEN_POSTINGS, tok_post),
        (TAG_WORD_DICT, word_dict),
        (TAG_WORD_POSTINGS, word_post),
        (TAG_ENTITY_DICT, ent_dict),
        (TAG_ENTITY_POSTINGS, ent_post),
        (TAG_ALIAS_CSR, alias_csr),
        (TAG_RELATION_CSR, rel_csr),
        (TAG_STRING_POOL, string_pool),
        (TAG_FACET_TABLE, facet_table),
    ];
    if is_v2 {
        sections_data.push((TAG_PHONETIC_INDEX, phonetic_section));
        sections_data.push((TAG_SHARD_BLOOM, shard_bloom));
        sections_data.push((TAG_SPAN_SCOPE, span_scope_section));
        if !ext_span_lens.is_empty() {
            sections_data.push((TAG_EXT_SPAN_LEN, encode_ext_span_len_section(&ext_span_lens)));
        }
    }

    let num_sections = sections_data.len() as u32;
    let dir_bytes_len = sections_data.len() * 24;
    let dir_end = 64 + dir_bytes_len;

    let total_out_len = sections_data.iter().fold(dir_end, |len, (_, data)| {
        len.next_multiple_of(SECTION_ALIGN) + data.len()
    });
    let mut out = Vec::with_capacity(total_out_len);
    out.resize(dir_end, 0);
    pad_to_align(&mut out, SECTION_ALIGN);

    let mut dir_entries: Vec<SectionEntry> = Vec::with_capacity(sections_data.len());
    for (tag, data) in sections_data {
        pad_to_align(&mut out, SECTION_ALIGN);
        let offset = out.len() as u64;
        let length = data.len() as u64;
        out.extend_from_slice(&data);
        dir_entries.push(SectionEntry {
            tag,
            reserved: 0,
            offset,
            length,
        });
    }

    // Write section directory immediately after 64B header.
    for (i, entry) in dir_entries.iter().enumerate() {
        let base = 64 + i * 24;
        out[base..base + 4].copy_from_slice(&entry.tag.to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&entry.reserved.to_le_bytes());
        out[base + 8..base + 16].copy_from_slice(&entry.offset.to_le_bytes());
        out[base + 16..base + 24].copy_from_slice(&entry.length.to_le_bytes());
    }

    let mut hdr_flags = 0u32;
    if is_v2 {
        hdr_flags |= BPACK_FLAG_SEPARATED_SKIP | BPACK_FLAG_HEADER_CRC_O1;
        if use_u24 {
            hdr_flags |= BPACK_FLAG_ARENA_U24;
        }
        if alias_u64 {
            hdr_flags |= BPACK_FLAG_ALIAS_U64;
        }
    }

    let mut header = BpackHeader {
        magic: if is_v2 { BPACK_MAGIC } else { BPACK_MAGIC_V1 },
        version: if is_v2 { BPACK_VERSION } else { BPACK_VERSION_V1 },
        flags: hdr_flags,
        tokenizer_hash: fnv1a(tokenizer.id().as_bytes()),
        num_facts,
        num_entities,
        num_sections,
        reserved: 0,
        doc_count: index.doc_count,
        checksum: 0,
        pad: 0,
    };
    write_header(&header, &mut out[0..64]);
    if is_v2 {
        header.checksum = compute_v2_header_checksum(&out, dir_end);
        header.pad = compute_v2_payload_checksum(&out, dir_end);
    } else {
        header.checksum = compute_v1_checksum(&out);
    }
    write_header(&header, &mut out[0..64]);
    out
}

/// Write a compiled `.bpack` v2 file atomically to disk.
pub fn write_bpack<T: Tokenizer>(
    path: &Path,
    store: &Store,
    index: &Index,
    tokenizer: &T,
    opts: &BuildOptions,
) -> io::Result<usize> {
    let bytes = compile_to_bytes(store, index, tokenizer, opts);
    write_atomic_bytes(path, &bytes)?;
    Ok(bytes.len())
}

/// Write a compiled `.bpack` v2 file paired with verbatim `source_text` atomically to disk,
/// populating `TAG_SPAN_SCOPE` directly from `source_text` spans and headings.
pub fn write_bpack_with_source<T: Tokenizer>(
    path: &Path,
    store: &Store,
    index: &Index,
    tokenizer: &T,
    opts: &BuildOptions,
    source_text: &str,
) -> io::Result<usize> {
    let bytes = compile_to_bytes_with_source(store, index, tokenizer, opts, source_text);
    write_atomic_bytes(path, &bytes)?;
    Ok(bytes.len())
}

/// Write a legacy `.bpack` v1 file atomically to disk (for backward-compatibility tests).
pub fn write_bpack_v1<T: Tokenizer>(
    path: &Path,
    store: &Store,
    index: &Index,
    tokenizer: &T,
    opts: &BuildOptions,
) -> io::Result<usize> {
    let bytes = compile_to_bytes_v1(store, index, tokenizer, opts);
    write_atomic_bytes(path, &bytes)?;
    Ok(bytes.len())
}

/// Compile `store` + `index` into `.bpack` v2 bytes with optional Phase 21 Infinite Context
/// extension sections (`Tag 21..=24`) configured in [`InfiniteBuildOptions`].
pub fn compile_to_bytes_with_infinite<T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    opts: &InfiniteBuildOptions,
) -> io::Result<Vec<u8>> {
    let base = compile_to_bytes(store, index, tokenizer, &opts.base);
    if !opts.has_any_infinite_sections() {
        return Ok(base);
    }
    let sections = opts.collect_sections();
    attach_infinite_sections_to_bpack(&base, &sections)
}

/// Compile `store` + `index` paired with verbatim `source_text` into `.bpack` v2 bytes,
/// emitting both `TAG_SPAN_SCOPE` (`15`) and any configured `Tag 21..=24` sections.
pub fn compile_to_bytes_with_source_and_infinite<T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    opts: &InfiniteBuildOptions,
    source_text: &str,
) -> io::Result<Vec<u8>> {
    let base = compile_to_bytes_with_source(store, index, tokenizer, &opts.base, source_text);
    if !opts.has_any_infinite_sections() {
        return Ok(base);
    }
    let sections = opts.collect_sections();
    attach_infinite_sections_to_bpack(&base, &sections)
}

/// Compile and atomically persist a `.bpack` v2 file with optional `Tag 21..=24` sections.
pub fn write_bpack_with_infinite<T: Tokenizer>(
    path: &Path,
    store: &Store,
    index: &Index,
    tokenizer: &T,
    opts: &InfiniteBuildOptions,
) -> io::Result<usize> {
    let bytes = compile_to_bytes_with_infinite(store, index, tokenizer, opts)?;
    write_atomic_bytes(path, &bytes)?;
    Ok(bytes.len())
}

/// Compile and atomically persist a `.bpack` v2 file with verbatim `source_text` and optional `Tag 21..=24` sections.
pub fn write_bpack_with_source_and_infinite<T: Tokenizer>(
    path: &Path,
    store: &Store,
    index: &Index,
    tokenizer: &T,
    opts: &InfiniteBuildOptions,
    source_text: &str,
) -> io::Result<usize> {
    let bytes = compile_to_bytes_with_source_and_infinite(store, index, tokenizer, opts, source_text)?;
    write_atomic_bytes(path, &bytes)?;
    Ok(bytes.len())
}

pub(crate) fn rebuild_bpack_v2_with_sections(
    base_header: &BpackHeader,
    sections_data: &[(u32, &[u8])],
) -> io::Result<Vec<u8>> {
    let num_sections = u32::try_from(sections_data.len()).map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidData, "too many .bpack sections")
    })?;
    let dir_bytes_len = sections_data
        .len()
        .checked_mul(24)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "section directory overflow"))?;
    let dir_end = 64usize
        .checked_add(dir_bytes_len)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "section directory overflow"))?;

    let mut total_out_len = dir_end;
    if total_out_len % SECTION_ALIGN != 0 {
        total_out_len = total_out_len
            .checked_add(SECTION_ALIGN - (total_out_len % SECTION_ALIGN))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, ".bpack size overflow"))?;
    }
    for &(_tag, data) in sections_data {
        if total_out_len % SECTION_ALIGN != 0 {
            total_out_len = total_out_len
                .checked_add(SECTION_ALIGN - (total_out_len % SECTION_ALIGN))
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, ".bpack size overflow"))?;
        }
        total_out_len = total_out_len
            .checked_add(data.len())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, ".bpack size overflow"))?;
    }

    let mut out = Vec::new();
    out.try_reserve_exact(total_out_len).map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidData, ".bpack output allocation failed")
    })?;
    out.resize(dir_end, 0);
    pad_to_align(&mut out, SECTION_ALIGN);

    let mut dir_entries: Vec<SectionEntry> = Vec::with_capacity(sections_data.len());
    for &(tag, data) in sections_data {
        pad_to_align(&mut out, SECTION_ALIGN);
        let offset = out.len() as u64;
        let length = data.len() as u64;
        out.extend_from_slice(data);
        dir_entries.push(SectionEntry {
            tag,
            reserved: 0,
            offset,
            length,
        });
    }

    for (i, entry) in dir_entries.iter().enumerate() {
        let base = 64 + i * 24;
        out[base..base + 4].copy_from_slice(&entry.tag.to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&entry.reserved.to_le_bytes());
        out[base + 8..base + 16].copy_from_slice(&entry.offset.to_le_bytes());
        out[base + 16..base + 24].copy_from_slice(&entry.length.to_le_bytes());
    }

    let mut header = BpackHeader {
        magic: BPACK_MAGIC,
        version: BPACK_VERSION,
        flags: base_header.flags,
        tokenizer_hash: base_header.tokenizer_hash,
        num_facts: base_header.num_facts,
        num_entities: base_header.num_entities,
        num_sections,
        reserved: base_header.reserved,
        doc_count: base_header.doc_count,
        checksum: 0,
        pad: 0,
    };
    write_header(&header, &mut out[0..64]);
    header.checksum = compute_v2_header_checksum(&out, dir_end);
    header.pad = compute_v2_payload_checksum(&out, dir_end);
    write_header(&header, &mut out[0..64]);
    Ok(out)
}

impl Bpack {
    /// Open a `.bpack` file (v1 or v2) via read-only `mmap`.
    ///
    /// On `.bpack` v2 `mmap` opens, validates magic, version, file size, section bounds,
    /// and the $O(1)$ header + directory checksum in `< 50 µs` without page-faulting payload
    /// sections (call [`Bpack::verify_integrity`] for an explicit full-payload FNV-1a scan).
    pub fn open(path: &Path) -> io::Result<Self> {
        let backing = mmap_readonly(path)?;
        Self::from_backing(backing, false)
    }

    /// Open a `.bpack` file (v1 or v2) via read-only `mmap` and immediately run
    /// [`Bpack::verify_integrity`] (verifying full-file FNV-1a and all `Tag 21..=24` payload CRCs).
    pub fn open_verified(path: &Path) -> io::Result<Self> {
        let pack = Self::open(path)?;
        pack.verify_integrity()?;
        Ok(pack)
    }

    /// Construct a `Bpack` directly from owned bytes, verifying outer `.bpack` header/payload
    /// checksums and `O(1)` 16-byte `Tag 21..=24` `InfiniteSectionHeader` invariants (deferring
    /// per-extension payload CRC-32 scans until first extension access or [`Bpack::verify_integrity`]).
    pub fn from_bytes(bytes: Vec<u8>) -> io::Result<Self> {
        Self::from_backing(Backing::Owned(bytes), true)
    }

    fn from_backing(backing: Backing, verify_full_payload: bool) -> io::Result<Self> {
        let buf = backing.as_slice();
        let header = parse_header(buf)?;

        let dir_end = (header.num_sections as usize)
            .checked_mul(24)
            .and_then(|n| n.checked_add(64))
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "section directory overflow")
            })?;
        if dir_end > buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated section directory",
            ));
        }

        if header.version == BPACK_VERSION_V1 {
            let expected_checksum = compute_v1_checksum(buf);
            if header.checksum != expected_checksum {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "corrupted .bpack v1 checksum",
                ));
            }
        } else {
            let expected_hdr_crc = compute_v2_header_checksum(buf, dir_end);
            if header.checksum != expected_hdr_crc {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "corrupted .bpack v2 header/directory checksum",
                ));
            }
            if verify_full_payload {
                let expected_pay_crc = compute_v2_payload_checksum(buf, dir_end);
                if header.pad != expected_pay_crc {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "corrupted .bpack v2 payload checksum",
                    ));
                }
            }
        }

        let mut sections = HashMap::with_capacity(header.num_sections as usize);
        for i in 0..(header.num_sections as usize) {
            let base = 64 + i * 24;
            let tag = read_u32_le(buf, base);
            let raw_off = read_u64_le(buf, base + 8);
            let raw_len = read_u64_le(buf, base + 16);
            let off = usize::try_from(raw_off).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, format!("section {tag} offset overflow"))
            })?;
            let len = usize::try_from(raw_len).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, format!("section {tag} length overflow"))
            })?;
            if off < dir_end || off.checked_add(len).is_none_or(|end| end > buf.len()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("section {tag} out of bounds"),
                ));
            }
            if sections.insert(tag, (off, len)).is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("duplicate section tag {tag}"),
                ));
            }
        }
        reject_overlapping_sections(sections.values().copied())?;

        if let Some(&(_off, len)) = sections.get(&TAG_FACT_META) {
            let meta_stride = if header.version >= BPACK_VERSION { 64 } else { 56 };
            let expected_len = (header.num_facts as usize)
                .checked_mul(meta_stride)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "TAG_FACT_META length overflow")
                })?;
            if len != expected_len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "TAG_FACT_META length {len} != num_facts * {meta_stride} ({expected_len})"
                    ),
                ));
            }
        }

        if let Some(&(_off, len)) = sections.get(&TAG_SPAN_SCOPE) {
            let expected_len = (header.num_facts as usize)
                .checked_mul(SPAN_SCOPE_RECORD_BYTES)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "TAG_SPAN_SCOPE length overflow")
                })?;
            if len != expected_len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "TAG_SPAN_SCOPE length {len} != num_facts * {SPAN_SCOPE_RECORD_BYTES} ({expected_len})"
                    ),
                ));
            }
        }

        // Phase 21 (#162): O(1) header-only validation of optional Infinite Context sections (Tag 21..=24).
        // Validates ONLY the 16-byte `InfiniteSectionHeader` (`BINF`, version, matching tag, bounds, and
        // `TAG_BITEMPORAL_EPOCH` `record_count == num_facts` & `payload.len() == num_facts * 8`) without
        // touching cold extension payload pages on `mmap` open.
        for tag in ALL_INFINITE_SECTION_TAGS {
            if let Some(&(off, len)) = sections.get(&tag) {
                if header.version < BPACK_VERSION {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("infinite extension section tag {tag} is not valid in .bpack v1"),
                    ));
                }
                if len < INFINITE_SECTION_HEADER_BYTES {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "truncated infinite section {tag} header: got {len} bytes, need at least {INFINITE_SECTION_HEADER_BYTES}"
                        ),
                    ));
                }
                crate::bpack_infinite_wire::validate_infinite_section_header(
                    tag,
                    &buf[off..off + INFINITE_SECTION_HEADER_BYTES],
                    len,
                    Some(header.num_facts),
                )?;
            }
        }

        // Parse facet table for human-readable inspection and facet_mask lookup.
        let mut facet_names = Vec::new();
        if let Some(&(off, len)) = sections.get(&TAG_FACET_TABLE) {
            if len >= 4 {
                let sec = &buf[off..off + len];
                let count = read_u32_le(sec, 0) as usize;
                let mut pos = 4usize;
                for _ in 0..count {
                    if pos + 3 > sec.len() {
                        break;
                    }
                    let bit = sec[pos];
                    let nlen = read_u16_le(sec, pos + 1) as usize;
                    pos += 3;
                    if pos.checked_add(nlen).is_none_or(|e| e > sec.len()) {
                        break;
                    }
                    if let Ok(s) = std::str::from_utf8(&sec[pos..pos + nlen]) {
                        facet_names.push((bit, s.to_string()));
                    }
                    pos += nlen;
                }
            }
        }

        Ok(Self {
            backing,
            header,
            sections,
            facet_names,
            infinite_crc_status: std::array::from_fn(|_| std::sync::OnceLock::new()),
        })
    }

    /// Explicitly verify and cache IEEE CRC-32 payload envelopes for all present Infinite Context
    /// extension sections (`Tag 21..=24`).
    pub fn verify_infinite_sections(&self) -> io::Result<()> {
        for tag in ALL_INFINITE_SECTION_TAGS {
            self.verify_infinite_section_crc_once(tag)?;
        }
        Ok(())
    }

    /// Returns `true` if the IEEE CRC-32 payload check for Infinite Context section `tag` (`21..=24`)
    /// has already been executed and cached on this [`Bpack`] instance (`false` while cold/unscanned).
    #[inline]
    pub fn is_infinite_section_crc_checked(&self, tag: u32) -> bool {
        crate::bpack_infinite_wire::slot_for_tag(tag)
            .is_some_and(|slot| self.infinite_crc_status[slot].get().is_some())
    }

    fn verify_infinite_section_crc_once(&self, tag: u32) -> io::Result<Option<&[u8]>> {
        let Some(slot) = crate::bpack_infinite_wire::slot_for_tag(tag) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid infinite section tag {tag} (expected 21..=24)"),
            ));
        };
        let Some(&(off, len)) = self.sections.get(&tag) else {
            return Ok(None);
        };
        let sec = &self.backing.as_slice()[off..off + len];
        let num_facts = self.header.num_facts;
        let res = self.infinite_crc_status[slot].get_or_init(|| {
            crate::bpack_infinite_wire::validate_infinite_section_envelope_for_pack(
                tag, sec, num_facts,
            )
            .map(|_| ())
            .map_err(|e| e.to_string())
        });
        match res {
            Ok(()) => Ok(Some(sec)),
            Err(msg) => Err(io::Error::new(io::ErrorKind::InvalidData, msg.clone())),
        }
    }

    /// Explicitly verify both the $O(1)$ header checksum, full-file payload FNV-1a checksum,
    /// and all `Tag 21..=24` section payload IEEE CRC-32 checksums.
    pub fn verify_integrity(&self) -> io::Result<()> {
        let buf = self.backing.as_slice();
        if self.header.version == BPACK_VERSION_V1 {
            if self.header.checksum != compute_v1_checksum(buf) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "corrupted .bpack v1 checksum",
                ));
            }
            return Ok(());
        }
        let dir_end = (self.header.num_sections as usize)
            .checked_mul(24)
            .and_then(|n| n.checked_add(64))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "directory overflow"))?;
        if self.header.checksum != compute_v2_header_checksum(buf, dir_end) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupted .bpack v2 header checksum",
            ));
        }
        if self.header.pad != compute_v2_payload_checksum(buf, dir_end) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupted .bpack v2 payload checksum",
            ));
        }
        self.verify_infinite_sections()?;
        Ok(())
    }

    #[inline]
    pub(crate) fn into_owned_bytes(self) -> Vec<u8> {
        self.backing.into_owned_vec()
    }

    pub(crate) fn raw_directory_sections(&self) -> Vec<(u32, &[u8])> {
        let buf = self.backing.as_slice();
        let n = self.header.num_sections as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let base = 64 + i * 24;
            let tag = read_u32_le(buf, base);
            if let Some(&(off, len)) = self.sections.get(&tag) {
                out.push((tag, &buf[off..off + len]));
            }
        }
        out
    }

    pub fn header(&self) -> &BpackHeader {
        &self.header
    }

    #[inline]
    pub fn version(&self) -> u32 {
        self.header.version
    }

    #[inline]
    pub fn is_u24_arena(&self) -> bool {
        (self.header.flags & BPACK_FLAG_ARENA_U24) != 0
    }

    #[inline]
    pub fn token_arena_byte_len(&self) -> usize {
        self.section_slice(TAG_TOKEN_ARENA).len()
    }

    #[inline]
    pub fn has_separated_skip(&self) -> bool {
        (self.header.flags & BPACK_FLAG_SEPARATED_SKIP) != 0
    }

    #[inline]
    pub fn has_content_bloom(&self) -> bool {
        self.header.version >= BPACK_VERSION
    }

    #[inline]
    pub fn has_phonetic_index(&self) -> bool {
        self.sections.contains_key(&TAG_PHONETIC_INDEX)
    }

    #[inline]
    pub fn has_shard_bloom(&self) -> bool {
        self.section_slice(TAG_SHARD_BLOOM).len() >= SHARD_BLOOM_BYTES
    }

    /// Returns `true` if this pack carries a `TAG_SPAN_SCOPE` (`tag = 15`) section.
    #[inline]
    pub fn has_span_scope(&self) -> bool {
        self.sections.contains_key(&TAG_SPAN_SCOPE)
    }

    /// Raw zero-copy slice of the `TAG_SPAN_SCOPE` section (`&[]` on legacy v1/v2 shards without tag 15).
    #[inline]
    pub fn raw_span_scope_slice(&self) -> &[u8] {
        self.section_slice(TAG_SPAN_SCOPE)
    }

    /// $O(1)$ zero-heap lookup of a fact's 16-byte [`SpanScopeRecord`] from `TAG_SPAN_SCOPE`.
    /// Returns `None` if `dense_id >= num_facts` or if this shard predates `TAG_SPAN_SCOPE`.
    #[inline]
    pub fn fact_span_scope(&self, dense_id: u32) -> Option<SpanScopeRecord> {
        if dense_id >= self.header.num_facts {
            return None;
        }
        decode_scope_record_at(self.section_slice(TAG_SPAN_SCOPE), dense_id)
    }

    /// $O(1)$ lookup of a fact's [`SpanScopeRecord`], returning `SpanScopeRecord::default()`
    /// transparently for legacy v1/v2 shards without `TAG_SPAN_SCOPE`.
    #[inline]
    pub fn fact_span_scope_or_default(&self, dense_id: u32) -> SpanScopeRecord {
        self.fact_span_scope(dense_id).unwrap_or_default()
    }

    #[inline]
    pub(crate) fn raw_span_scope_record_bytes(&self, dense_id: u32) -> Option<&[u8]> {
        if dense_id >= self.header.num_facts {
            return None;
        }
        let sec = self.section_slice(TAG_SPAN_SCOPE);
        let s = (dense_id as usize).checked_mul(SPAN_SCOPE_RECORD_BYTES)?;
        let e = s.checked_add(SPAN_SCOPE_RECORD_BYTES)?;
        sec.get(s..e)
    }

    /// Returns `true` if this pack carries the Infinite Context extension section `tag` (`21..=24`).
    #[inline]
    pub fn has_infinite_section(&self, tag: u32) -> bool {
        crate::bpack_infinite_wire::is_infinite_section_tag(tag) && self.sections.contains_key(&tag)
    }

    /// Returns `true` if this pack carries any non-remappable opaque shard-global Infinite Context
    /// extension section (`TAG_SUMMARY_DAG = 21`, `TAG_POLAR_QJL_INDEX = 23`, or
    /// `TAG_SUFFIX_AUTOMATON = 24`).
    ///
    /// Note: `TAG_BITEMPORAL_EPOCH` (`22`) is losslessly remappable across dense-ID changes and
    /// therefore does **not** return `true` on its own.
    #[inline]
    pub fn has_opaque_infinite_extensions(&self) -> bool {
        OPAQUE_INFINITE_SECTION_TAGS
            .iter()
            .any(|tag| self.sections.contains_key(tag))
    }

    /// Returns `true` if this pack carries `TAG_SUMMARY_DAG` (`tag = 21`).
    #[inline]
    pub fn has_summary_dag(&self) -> bool {
        self.sections.contains_key(&TAG_SUMMARY_DAG)
    }

    /// Returns `true` if this pack carries `TAG_BITEMPORAL_EPOCH` (`tag = 22`).
    #[inline]
    pub fn has_bitemporal_epoch(&self) -> bool {
        self.sections.contains_key(&TAG_BITEMPORAL_EPOCH)
    }

    /// Returns `true` if this pack carries `TAG_POLAR_QJL_INDEX` (`tag = 23`).
    #[inline]
    pub fn has_polar_qjl_index(&self) -> bool {
        self.sections.contains_key(&TAG_POLAR_QJL_INDEX)
    }

    /// Alias for [`Bpack::has_polar_qjl_index`] (`tag = 23`).
    #[inline]
    pub fn has_polar_qjl(&self) -> bool {
        self.has_polar_qjl_index()
    }

    /// Returns `true` if this pack carries `TAG_SUFFIX_AUTOMATON` (`tag = 24`).
    #[inline]
    pub fn has_suffix_automaton(&self) -> bool {
        self.sections.contains_key(&TAG_SUFFIX_AUTOMATON)
    }

    /// Checked zero-copy raw section slice (`[16B header | payload]`) for `tag` (`21..=24`),
    /// verifying payload CRC-32 lazily once via `OnceLock` (`Ok(None)` when absent,
    /// `Err(InvalidData)` if corrupted).
    #[inline]
    pub fn try_infinite_section_raw(&self, tag: u32) -> io::Result<Option<&[u8]>> {
        self.verify_infinite_section_crc_once(tag)
    }

    /// Checked zero-copy inner payload slice (`&section[16..]`) for `tag` (`21..=24`),
    /// verifying payload CRC-32 lazily once via `OnceLock` (`Ok(None)` when absent,
    /// `Err(InvalidData)` if corrupted).
    #[inline]
    pub fn try_infinite_section_payload(&self, tag: u32) -> io::Result<Option<&[u8]>> {
        Ok(self
            .verify_infinite_section_crc_once(tag)?
            .and_then(|sec| sec.get(INFINITE_SECTION_HEADER_BYTES..)))
    }

    /// Checked zero-copy raw section slice for `TAG_SUMMARY_DAG` (`21`).
    #[inline]
    pub fn try_summary_dag_section(&self) -> io::Result<Option<&[u8]>> {
        self.try_infinite_section_raw(TAG_SUMMARY_DAG)
    }

    /// Checked zero-copy raw section slice for `TAG_BITEMPORAL_EPOCH` (`22`).
    #[inline]
    pub fn try_bitemporal_epoch_section(&self) -> io::Result<Option<&[u8]>> {
        self.try_infinite_section_raw(TAG_BITEMPORAL_EPOCH)
    }

    /// Checked zero-copy raw section slice for `TAG_POLAR_QJL_INDEX` (`23`).
    #[inline]
    pub fn try_polar_qjl_section(&self) -> io::Result<Option<&[u8]>> {
        self.try_infinite_section_raw(TAG_POLAR_QJL_INDEX)
    }

    /// Checked zero-copy raw section slice for `TAG_SUFFIX_AUTOMATON` (`24`).
    #[inline]
    pub fn try_suffix_automaton_section(&self) -> io::Result<Option<&[u8]>> {
        self.try_infinite_section_raw(TAG_SUFFIX_AUTOMATON)
    }

    /// Checked zero-copy inner payload slice (`&section[16..]`) for `TAG_SUMMARY_DAG` (`21`).
    #[inline]
    pub fn try_summary_dag_payload(&self) -> io::Result<Option<&[u8]>> {
        self.try_infinite_section_payload(TAG_SUMMARY_DAG)
    }

    /// Checked zero-copy inner payload slice (`&section[16..]`) for `TAG_BITEMPORAL_EPOCH` (`22`).
    #[inline]
    pub fn try_bitemporal_epoch_payload(&self) -> io::Result<Option<&[u8]>> {
        self.try_infinite_section_payload(TAG_BITEMPORAL_EPOCH)
    }

    /// Checked zero-copy inner payload slice (`&section[16..]`) for `TAG_POLAR_QJL_INDEX` (`23`).
    #[inline]
    pub fn try_polar_qjl_payload(&self) -> io::Result<Option<&[u8]>> {
        self.try_infinite_section_payload(TAG_POLAR_QJL_INDEX)
    }

    /// Checked zero-copy inner payload slice (`&section[16..]`) for `TAG_SUFFIX_AUTOMATON` (`24`).
    #[inline]
    pub fn try_suffix_automaton_payload(&self) -> io::Result<Option<&[u8]>> {
        self.try_infinite_section_payload(TAG_SUFFIX_AUTOMATON)
    }

    /// Zero-copy raw section slice for `TAG_SUMMARY_DAG` (`tag = 21`), verifying payload CRC-32
    /// once on first access and returning `&[]` if absent or corrupted.
    #[inline]
    pub fn summary_dag_section(&self) -> &[u8] {
        self.try_summary_dag_section()
            .ok()
            .flatten()
            .unwrap_or(&[])
    }

    /// Zero-copy raw section slice for `TAG_BITEMPORAL_EPOCH` (`tag = 22`), verifying payload CRC-32
    /// once on first access and returning `&[]` if absent or corrupted.
    #[inline]
    pub fn bitemporal_epoch_section(&self) -> &[u8] {
        self.try_bitemporal_epoch_section()
            .ok()
            .flatten()
            .unwrap_or(&[])
    }

    /// Zero-copy raw section slice for `TAG_POLAR_QJL_INDEX` (`tag = 23`), verifying payload CRC-32
    /// once on first access and returning `&[]` if absent or corrupted.
    #[inline]
    pub fn polar_qjl_section(&self) -> &[u8] {
        self.try_polar_qjl_section()
            .ok()
            .flatten()
            .unwrap_or(&[])
    }

    /// Alias for [`Bpack::polar_qjl_section`] (`tag = 23`).
    #[inline]
    pub fn polar_qjl_index_section(&self) -> &[u8] {
        self.polar_qjl_section()
    }

    /// Zero-copy raw section slice for `TAG_SUFFIX_AUTOMATON` (`tag = 24`), verifying payload CRC-32
    /// once on first access and returning `&[]` if absent or corrupted.
    #[inline]
    pub fn suffix_automaton_section(&self) -> &[u8] {
        self.try_suffix_automaton_section()
            .ok()
            .flatten()
            .unwrap_or(&[])
    }

    /// Zero-copy inner payload slice (`&section[16..]`) for `TAG_SUMMARY_DAG` (`tag = 21`),
    /// verifying payload CRC-32 once on first access and returning `&[]` if absent or corrupted.
    #[inline]
    pub fn summary_dag_payload(&self) -> &[u8] {
        self.try_summary_dag_payload()
            .ok()
            .flatten()
            .unwrap_or(&[])
    }

    /// Zero-copy inner payload slice (`&section[16..]`) for `TAG_BITEMPORAL_EPOCH` (`tag = 22`),
    /// verifying payload CRC-32 once on first access and returning `&[]` if absent or corrupted.
    #[inline]
    pub fn bitemporal_epoch_payload(&self) -> &[u8] {
        self.try_bitemporal_epoch_payload()
            .ok()
            .flatten()
            .unwrap_or(&[])
    }

    /// Zero-copy inner payload slice (`&section[16..]`) for `TAG_POLAR_QJL_INDEX` (`tag = 23`),
    /// verifying payload CRC-32 once on first access and returning `&[]` if absent or corrupted.
    #[inline]
    pub fn polar_qjl_payload(&self) -> &[u8] {
        self.try_polar_qjl_payload()
            .ok()
            .flatten()
            .unwrap_or(&[])
    }

    /// Zero-copy inner payload slice (`&section[16..]`) for `TAG_SUFFIX_AUTOMATON` (`tag = 24`),
    /// verifying payload CRC-32 once on first access and returning `&[]` if absent or corrupted.
    #[inline]
    pub fn suffix_automaton_payload(&self) -> &[u8] {
        self.try_suffix_automaton_payload()
            .ok()
            .flatten()
            .unwrap_or(&[])
    }

    /// Checked zero-copy validated [`InfiniteSectionView`] for `tag` (`21..=24`), verifying
    /// payload CRC-32 once via `OnceLock` (`Ok(None)` if absent, `Err(InvalidData)` if corrupted).
    #[inline]
    pub fn try_infinite_section_view(&self, tag: u32) -> io::Result<Option<InfiniteSectionView<'_>>> {
        if !crate::bpack_infinite_wire::is_infinite_section_tag(tag) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid infinite section tag {tag} (expected 21..=24)"),
            ));
        }
        let Some(sec) = self.verify_infinite_section_crc_once(tag)? else {
            return Ok(None);
        };
        InfiniteSectionView::from_prevalidated(tag, sec, self.header.num_facts)
            .map(Some)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid infinite section {tag} header"),
                )
            })
    }

    /// Zero-copy validated [`InfiniteSectionView`] for `tag` (`21..=24`), or `None` if absent
    /// or if payload CRC-32 verification fails.
    #[inline]
    pub fn infinite_section_view(&self, tag: u32) -> Option<InfiniteSectionView<'_>> {
        self.try_infinite_section_view(tag).ok().flatten()
    }

    /// Checked zero-copy typed view over `TAG_SUMMARY_DAG` (`21`).
    #[inline]
    pub fn try_summary_dag_view(&self) -> io::Result<Option<SummaryDagSectionView<'_>>> {
        SummaryDagSectionView::try_from_bpack(self)
    }

    /// Checked zero-copy typed view over `TAG_BITEMPORAL_EPOCH` (`22`).
    #[inline]
    pub fn try_bitemporal_epoch_view(&self) -> io::Result<Option<BitemporalEpochSectionView<'_>>> {
        BitemporalEpochSectionView::try_from_bpack(self)
    }

    /// Checked zero-copy typed view over `TAG_POLAR_QJL_INDEX` (`23`).
    #[inline]
    pub fn try_polar_qjl_view(&self) -> io::Result<Option<PolarQjlSectionView<'_>>> {
        PolarQjlSectionView::try_from_bpack(self)
    }

    /// Checked zero-copy typed view over `TAG_SUFFIX_AUTOMATON` (`24`).
    #[inline]
    pub fn try_suffix_automaton_view(&self) -> io::Result<Option<SuffixAutomatonSectionView<'_>>> {
        SuffixAutomatonSectionView::try_from_bpack(self)
    }

    /// Zero-copy typed view over `TAG_SUMMARY_DAG` (`21`), or `None` on legacy packs / CRC failure.
    #[inline]
    pub fn summary_dag_view(&self) -> Option<SummaryDagSectionView<'_>> {
        SummaryDagSectionView::from_bpack(self)
    }

    /// Zero-copy typed view over `TAG_BITEMPORAL_EPOCH` (`22`), or `None` on legacy packs / CRC failure.
    #[inline]
    pub fn bitemporal_epoch_view(&self) -> Option<BitemporalEpochSectionView<'_>> {
        BitemporalEpochSectionView::from_bpack(self)
    }

    /// Zero-copy typed view over `TAG_POLAR_QJL_INDEX` (`23`), or `None` on legacy packs / CRC failure.
    #[inline]
    pub fn polar_qjl_view(&self) -> Option<PolarQjlSectionView<'_>> {
        PolarQjlSectionView::from_bpack(self)
    }

    /// Zero-copy typed view over `TAG_SUFFIX_AUTOMATON` (`24`), or `None` on legacy packs / CRC failure.
    #[inline]
    pub fn suffix_automaton_view(&self) -> Option<SuffixAutomatonSectionView<'_>> {
        SuffixAutomatonSectionView::from_bpack(self)
    }

    /// $O(1)$ lookup of a fact's bi-temporal validity window `[valid_from, invalid_at)`:
    /// - Returns `None` if `dense_id >= num_facts`.
    /// - Returns [`BitemporalEpochWindow::default`] (`[0, u32::MAX)`) **only** when
    ///   `!self.has_bitemporal_epoch()` (legacy `.bpack` v1/v2 shards without `Tag 22`).
    /// - When `TAG_BITEMPORAL_EPOCH` (`22`) is present, verifies payload CRC-32 once and
    ///   returns `None` if CRC verification or row lookup fails (never misclassifying missing
    ///   or corrupted entries as `[0, u32::MAX)`).
    #[inline]
    pub fn fact_bitemporal_window(&self, dense_id: u32) -> Option<BitemporalEpochWindow> {
        if dense_id >= self.header.num_facts {
            return None;
        }
        if !self.has_bitemporal_epoch() {
            return Some(BitemporalEpochWindow::default());
        }
        self.bitemporal_epoch_view()?.dense_window_8b(dense_id)
    }

    /// Alias for [`Bpack::fact_bitemporal_window`].
    #[inline]
    pub fn fact_bitemporal_window_or_default(
        &self,
        dense_id: u32,
    ) -> Option<BitemporalEpochWindow> {
        self.fact_bitemporal_window(dense_id)
    }

    /// $O(1)$ zero-false-negative check whether `token` may exist in this shard's `TokenDict`.
    #[inline]
    pub fn bloom_contains_token(&self, token: TokenId) -> bool {
        shard_bloom_test(self.section_slice(TAG_SHARD_BLOOM), 1, token as u64)
    }

    /// $O(|Q|)$ check whether at least one token in `query_tokens` may exist in this shard.
    #[inline]
    pub fn bloom_might_match_tokens(&self, query_tokens: &[TokenId]) -> bool {
        if self.header.num_facts == 0 {
            return false;
        }
        let bloom = self.section_slice(TAG_SHARD_BLOOM);
        if bloom.len() < SHARD_BLOOM_BYTES {
            return true;
        }
        query_tokens
            .iter()
            .any(|&t| shard_bloom_test(bloom, 1, t as u64))
    }

    /// $O(|Q|)$ zero-false-negative check whether any cross-script phonetic skeleton in `q_phon`
    /// shares a 2-char prefix or suffix bucket in this shard.
    #[inline]
    pub fn bloom_might_match_phonetics(&self, q_phon: &[PhoneticToken]) -> bool {
        if self.header.num_facts == 0 || q_phon.is_empty() {
            return false;
        }
        if !self.has_phonetic_index() {
            return true;
        }
        let bloom = self.section_slice(TAG_SHARD_BLOOM);
        if bloom.len() < SHARD_BLOOM_BYTES {
            return true;
        }
        for qt in q_phon {
            let qb = qt.skeleton.as_bytes();
            if qb.len() < 2 {
                continue;
            }
            let target_domain = if qt.is_katakana { 3 } else { 2 };
            let pre2 = u16::from_le_bytes([qb[0], qb[1]]) as u64;
            let suf2 = (u16::from_le_bytes([qb[qb.len() - 2], qb[qb.len() - 1]]) as u64) | 0x1_0000;
            if shard_bloom_test(bloom, target_domain, pre2)
                || shard_bloom_test(bloom, target_domain, suf2)
            {
                return true;
            }
        }
        false
    }

    pub fn phonetic_has_katakana(&self) -> bool {
        let sec = self.section_slice(TAG_PHONETIC_INDEX);
        if sec.len() < 16 {
            return false;
        }
        let Some(kata_len) = usize::try_from(read_u64_le(sec, 0)).ok() else {
            return false;
        };
        if kata_len < 4 || 16usize.checked_add(kata_len).is_none_or(|e| e > sec.len()) {
            return false;
        }
        read_u32_le(sec, 16) > 0
    }

    pub fn num_facts(&self) -> u32 {
        self.header.num_facts
    }

    pub fn doc_count(&self) -> u64 {
        self.header.doc_count
    }

    pub fn verify_tokenizer<T: Tokenizer>(&self, tokenizer: &T) -> bool {
        fnv1a(tokenizer.id().as_bytes()) == self.header.tokenizer_hash
    }

    pub fn facet_names(&self) -> &[(u8, String)] {
        &self.facet_names
    }

    /// Resolve a pack name to its single-bit `facet_mask`.
    pub fn facet_mask_for_pack(&self, pack_name: &str) -> Option<u64> {
        self.facet_names
            .iter()
            .find(|(_, name)| name == pack_name)
            .map(|(bit, _)| 1u64 << (*bit & 63))
    }

    #[inline]
    fn section_slice(&self, tag: u32) -> &[u8] {
        match self.sections.get(&tag) {
            Some(&(off, len)) => &self.backing.as_slice()[off..off + len],
            None => &[],
        }
    }

    /// O(1) lookup of a fact's 64-byte v2 metadata by dense id (lifting v1 56B records transparently).
    #[inline]
    pub fn fact_meta_v2(&self, dense_id: u32) -> Option<FactMetaV2> {
        if dense_id >= self.header.num_facts {
            return None;
        }
        let sec = self.section_slice(TAG_FACT_META);
        if self.header.version >= BPACK_VERSION {
            let off = (dense_id as usize).checked_mul(64)?;
            let end = off.checked_add(64)?;
            if end > sec.len() {
                return None;
            }
            Some(decode_fact_meta_v2(&sec[off..end]))
        } else {
            let off = (dense_id as usize).checked_mul(56)?;
            let end = off.checked_add(56)?;
            if end > sec.len() {
                return None;
            }
            let m = decode_fact_meta_v1(&sec[off..end]);
            let span_len = m.span_end.saturating_sub(m.span_start).min(U24_MAX) as u64;
            Some(FactMetaV2 {
                fact_id_hash: m.fact_id_hash,
                facet_mask: m.facet_mask,
                block_off_lo: m.block_off,
                block_off_hi: 0,
                block_len: m.block_len,
                kind_flags: m.kind_flags,
                title_len: m.title_len,
                source_pack_id: m.source_pack_id as u32,
                valid_from: m.valid_from,
                valid_to: m.valid_to,
                recorded_at: m.recorded_at,
                title_off: m.title_off,
                span_start: m.span_start as u64,
                content_bloom_and_span_len: span_len,
            })
        }
    }

    /// O(log N) binary search over `TAG_FACT_META` (sorted ascending by `fact_id_hash`).
    /// Returns the dense fact index if `fact_id` is present in this shard.
    #[inline]
    pub fn find_dense_id(&self, fact_id: FactId) -> Option<u32> {
        let mut lo = 0u32;
        let mut hi = self.header.num_facts;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let meta = self.fact_meta_v2(mid)?;
            match meta.fact_id_hash.cmp(&fact_id) {
                std::cmp::Ordering::Equal => return Some(mid),
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        None
    }

    /// O(log N) binary search over `TAG_FACT_META` (sorted ascending by `fact_id_hash`).
    /// Returns `true` if `fact_id` is present in this shard (live, tombstoned, or superseded).
    #[inline]
    pub fn contains_fact_id(&self, fact_id: FactId) -> bool {
        self.find_dense_id(fact_id).is_some()
    }

    /// O(1) lookup of a fact's fixed metadata by dense id (legacy `FactMeta` API view).
    #[inline]
    pub fn fact_meta(&self, dense_id: u32) -> Option<FactMeta> {
        if dense_id >= self.header.num_facts {
            return None;
        }
        if self.header.version == BPACK_VERSION_V1 {
            let sec = self.section_slice(TAG_FACT_META);
            let off = (dense_id as usize).checked_mul(56)?;
            let end = off.checked_add(56)?;
            if end > sec.len() {
                return None;
            }
            Some(decode_fact_meta_v1(&sec[off..end]))
        } else {
            self.fact_meta_v2(dense_id).map(|m| m.to_v1_compat())
        }
    }

    /// O(1) read of a fact's 40-bit content-feature Bloom mask (`0` on legacy `.bpack` v1).
    #[inline]
    pub fn fact_content_bloom40(&self, dense_id: u32) -> u64 {
        self.fact_meta_v2(dense_id)
            .map(|m| m.content_bloom40())
            .unwrap_or(0)
    }

    /// Zero-allocation read of a fact's `TokenBlock` into a reusable buffer (supporting both `u24` and `u32` arenas).
    pub fn fact_tokens_into(&self, dense_id: u32, out: &mut Vec<TokenId>) {
        out.clear();
        let Some(meta) = self.fact_meta_v2(dense_id) else {
            return;
        };
        let arena = self.section_slice(TAG_TOKEN_ARENA);
        let count = meta.block_len as usize;
        if count == 0 {
            return;
        }
        let Some(off_elems) = usize::try_from(meta.block_offset()).ok() else {
            return;
        };

        if self.is_u24_arena() {
            let Some(start) = off_elems.checked_mul(3) else {
                return;
            };
            let Some(byte_len) = count.checked_mul(3) else {
                return;
            };
            let Some(end) = start.checked_add(byte_len) else {
                return;
            };
            if end > arena.len() {
                return;
            }
            out.reserve(count);
            if end < arena.len() {
                for i in 0..count {
                    let p = start + i * 3;
                    let w = u32::from_le_bytes([arena[p], arena[p + 1], arena[p + 2], arena[p + 3]]);
                    out.push(w & U24_MAX);
                }
            } else {
                for i in 0..(count - 1) {
                    let p = start + i * 3;
                    let w = u32::from_le_bytes([arena[p], arena[p + 1], arena[p + 2], arena[p + 3]]);
                    out.push(w & U24_MAX);
                }
                let last_p = start + (count - 1) * 3;
                out.push(u32::from_le_bytes([
                    arena[last_p],
                    arena[last_p + 1],
                    arena[last_p + 2],
                    0,
                ]));
            }
        } else {
            let Some(start) = off_elems.checked_mul(4) else {
                return;
            };
            let Some(end) = count.checked_mul(4).and_then(|n| start.checked_add(n)) else {
                return;
            };
            if end > arena.len() {
                return;
            }
            out.reserve(count);
            for chunk in arena[start..end].chunks_exact(4) {
                out.push(u32::from_le_bytes(chunk.try_into().unwrap()));
            }
        }
    }

    /// Look up the exact 64-bit `.bsrc` byte span length for an oversized (`>= 16 MiB`)
    /// fact from optional section `TAG_EXT_SPAN_LEN`.
    #[inline]
    fn ext_span_len(&self, dense_id: u32) -> Option<u64> {
        lookup_ext_span_len(self.section_slice(TAG_EXT_SPAN_LEN), dense_id)
    }

    /// Return the verbatim 64-bit byte span `(start, end)` stored in `FactMetaV2` / `FactMeta`.
    ///
    /// For spans exceeding 24 bits (`>= 16 MiB`), resolves the exact 64-bit length from
    /// `TAG_EXT_SPAN_LEN` and fails closed (`None`) if the extended length record is absent
    /// so oversized media spans are never silently truncated.
    pub fn fact_span(&self, dense_id: u32) -> Option<(usize, usize)> {
        let meta = self.fact_meta_v2(dense_id)?;
        let len = if (meta.kind_flags & FLAG_SPAN_LEN_OVERFLOW) != 0 {
            self.ext_span_len(dense_id)?
        } else {
            meta.span_len() as u64
        };
        if len == 0 {
            return None;
        }
        let s = usize::try_from(meta.span_start).ok()?;
        let e = usize::try_from(meta.span_start.checked_add(len)?).ok()?;
        if e > s { Some((s, e)) } else { None }
    }

    /// Extract the exact verbatim slice from `source_text` using `FactMeta`'s byte span (E4).
    pub fn verbatim_excerpt<'a>(&self, dense_id: u32, source_text: &'a str) -> Option<&'a str> {
        let (s, e) = self.fact_span(dense_id)?;
        if e <= source_text.len() && source_text.is_char_boundary(s) && source_text.is_char_boundary(e)
        {
            Some(&source_text[s..e])
        } else {
            None
        }
    }

    /// Read a fact's `TokenBlock` directly from `TokenArena`.
    pub fn fact_tokens(&self, dense_id: u32) -> Vec<TokenId> {
        let mut out = Vec::new();
        self.fact_tokens_into(dense_id, &mut out);
        out
    }

    /// Read a fact's optional source title from `StringPool`.
    pub fn fact_title(&self, dense_id: u32) -> Option<&str> {
        let meta = self.fact_meta_v2(dense_id)?;
        if meta.title_len == 0 {
            return None;
        }
        let pool = self.section_slice(TAG_STRING_POOL);
        let start = meta.title_off as usize;
        let end = start.checked_add(meta.title_len as usize)?;
        if end > pool.len() {
            return None;
        }
        std::str::from_utf8(&pool[start..end]).ok()
    }

    /// Resolve a fact's exact `source.pack` name via 32-bit `FactMetaV2::source_pack_id` (preserving
    /// distinct pack names across up to 4.29B packs even when sharing the 64-bit `facet_mask` modulo 64).
    pub fn fact_pack_name(&self, dense_id: u32) -> Option<&str> {
        let meta = self.fact_meta_v2(dense_id)?;
        if let Some((_, name)) = self.facet_names.get(meta.source_pack_id as usize) {
            return Some(name.as_str());
        }
        if meta.facet_mask != 0 {
            let bit = meta.facet_mask.trailing_zeros() as u8;
            if let Some((_, name)) = self.facet_names.iter().find(|(b, _)| *b == bit) {
                return Some(name.as_str());
            }
        }
        None
    }

    /// Decode `FactMetaV2::recorded_at` back to an optional [`Day`].
    pub fn fact_recorded_day(&self, dense_id: u32) -> Option<Day> {
        let meta = self.fact_meta_v2(dense_id)?;
        if meta.recorded_at == DAY_NONE {
            None
        } else {
            Some(meta.recorded_at as Day)
        }
    }

    /// Returns `true` if `dense_id` was derived transitively at write time (`FLAG_DERIVED`).
    pub fn is_fact_derived(&self, dense_id: u32) -> bool {
        self.fact_meta_v2(dense_id)
            .map(|m| m.is_derived())
            .unwrap_or(false)
    }

    /// Read all `(kind, token_ids)` sequences from `TAG_ALIAS_CSR` for `dense_id`
    /// (`kind == 0`: entity alias sequence; `kind == 1`: predicate sequence).
    pub fn fact_alias_token_seqs(&self, dense_id: u32) -> Vec<(u8, Vec<TokenId>)> {
        let mut out = Vec::new();
        if dense_id >= self.header.num_facts {
            return out;
        }
        let sec = self.section_slice(TAG_ALIAS_CSR);
        let n_offsets = (self.header.num_facts as usize).saturating_add(1);
        let alias_u64 = (self.header.flags & BPACK_FLAG_ALIAS_U64) != 0;
        let stride = if alias_u64 { 8 } else { 4 };
        let Some(header_bytes) = n_offsets.checked_mul(stride) else {
            return out;
        };
        if sec.len() < header_bytes {
            return out;
        }
        let idx = dense_id as usize;
        let (off_start, off_end) = if alias_u64 {
            let Some(s) = usize::try_from(read_u64_le(sec, idx * 8)).ok() else {
                return out;
            };
            let Some(e) = usize::try_from(read_u64_le(sec, (idx + 1) * 8)).ok() else {
                return out;
            };
            (s, e)
        } else {
            (
                read_u32_le(sec, idx * 4) as usize,
                read_u32_le(sec, (idx + 1) * 4) as usize,
            )
        };
        let Some(abs_start) = header_bytes.checked_add(off_start) else {
            return out;
        };
        let Some(abs_end) = header_bytes.checked_add(off_end) else {
            return out;
        };
        if abs_start > abs_end || abs_end > sec.len() {
            return out;
        }
        let mut pos = abs_start;
        while pos.checked_add(3).is_some_and(|e| e <= abs_end) {
            let kind = sec[pos];
            let seq_len = read_u16_le(sec, pos + 1) as usize;
            pos += 3;
            let Some(byte_len) = seq_len.checked_mul(4) else {
                break;
            };
            let Some(seq_end) = pos.checked_add(byte_len) else {
                break;
            };
            if seq_end > abs_end {
                break;
            }
            let mut toks = Vec::with_capacity(seq_len);
            for chunk in sec[pos..seq_end].chunks_exact(4) {
                toks.push(u32::from_le_bytes(chunk.try_into().unwrap()));
            }
            out.push((kind, toks));
            pos = seq_end;
        }
        out
    }

    /// Binary search a sorted posting dictionary section (supporting both 32B v1 and 40B v2 entries).
    fn lookup_dict(&self, dict_tag: u32, key: u64) -> Option<PostingDictEntryV2> {
        let dict = self.section_slice(dict_tag);
        let stride = if self.header.version >= BPACK_VERSION {
            40
        } else {
            32
        };
        let n = dict.len() / stride;
        if n == 0 {
            return None;
        }
        let mut lo = 0usize;
        let mut hi = n;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let base = mid * stride;
            let k = read_u64_le(dict, base);
            if k < key {
                lo = mid + 1;
            } else if k > key {
                hi = mid;
            } else {
                return if stride == 40 {
                    Some(decode_dict_entry_v2(&dict[base..base + 40]))
                } else {
                    Some(decode_dict_entry_v1_as_v2(&dict[base..base + 32]))
                };
            }
        }
        None
    }

    /// Surprisal `-log2(df / N)` for a token directly from `TokenDict`.
    pub fn token_df(&self, token: TokenId) -> u32 {
        if !self.bloom_contains_token(token) {
            return 0;
        }
        self.lookup_dict(TAG_TOKEN_DICT, token as u64)
            .map_or(0, |e| e.df)
    }

    pub fn token_surprisal(&self, token: TokenId) -> f64 {
        if self.header.doc_count == 0 {
            return 0.0;
        }
        match self.lookup_dict(TAG_TOKEN_DICT, token as u64) {
            Some(entry) if entry.df > 0 => {
                (self.header.doc_count as f64 / entry.df as f64).log2()
            }
            _ => (self.header.doc_count as f64 + 1.0).log2(),
        }
    }

    /// Look up all compact relation edges incident on `entity_surface`
    /// (direction 0 = outgoing, 1 = incoming).
    pub fn relation_edges(&self, entity_surface: &str) -> Vec<CompactRelationEdge> {
        let key = fnv1a(entity_surface.to_lowercase().as_bytes());
        self.relation_edges_by_hash(key)
    }

    /// Look up all compact relation edges incident on a pre-hashed lowercase entity key (`O(log E)`).
    pub fn relation_edges_by_hash(&self, key: u64) -> Vec<CompactRelationEdge> {
        let sec = self.section_slice(TAG_RELATION_CSR);
        let n = sec.len() / 24;
        if n == 0 {
            return Vec::new();
        }
        let mut lo = 0usize;
        let mut hi = n;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let k = read_u64_le(sec, mid * 24);
            if k < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let mut out = Vec::new();
        let mut idx = lo;
        while idx < n {
            let off = idx * 24;
            let k = read_u64_le(sec, off);
            if k != key {
                break;
            }
            let d = read_u32_le(sec, off + 16);
            if self.fact_meta_v2(d).is_some_and(|m| !m.is_superseded()) {
                out.push(CompactRelationEdge {
                    src_entity_hash: k,
                    dst_entity_hash: read_u64_le(sec, off + 8),
                    fact_dense_id: d,
                    rel_kind: sec[off + 20],
                    direction: sec[off + 21],
                    edge_flags: read_u16_le(sec, off + 22),
                });
            }
            idx += 1;
        }
        out
    }

    /// Look up compact relation edges incident on `entity_surface` filtered by [`EdgeFilterMask`].
    pub fn relation_edges_filtered(
        &self,
        entity_surface: &str,
        mask: &EdgeFilterMask,
    ) -> Vec<CompactRelationEdge> {
        let key = fnv1a(entity_surface.to_lowercase().as_bytes());
        self.relation_edges_by_hash_filtered(key, mask)
    }

    /// Look up compact relation edges incident on `key` filtered by [`EdgeFilterMask`] (`O(log E + deg)`).
    pub fn relation_edges_by_hash_filtered(
        &self,
        key: u64,
        mask: &EdgeFilterMask,
    ) -> Vec<CompactRelationEdge> {
        self.relation_edges_by_hash(key)
            .into_iter()
            .filter(|e| e.matches_filter(mask))
            .collect()
    }

    /// Return all live (non-superseded, non-tombstoned) edges in `TAG_RELATION_CSR`
    /// in canonical wire order. Useful for $O(E)$ sorted typed-edge diffing (`epistemic_diff`).
    pub fn all_relation_edges(&self, tombstone: Option<&Tombstone>) -> Vec<CompactRelationEdge> {
        let sec = self.section_slice(TAG_RELATION_CSR);
        let n = sec.len() / 24;
        let mut out = Vec::with_capacity(n);
        for idx in 0..n {
            let off = idx * 24;
            let d = read_u32_le(sec, off + 16);
            if tombstone.is_some_and(|t| t.is_dead(d))
                || self.fact_meta_v2(d).is_none_or(|m| m.is_superseded())
            {
                continue;
            }
            out.push(CompactRelationEdge {
                src_entity_hash: read_u64_le(sec, off),
                dst_entity_hash: read_u64_le(sec, off + 8),
                fact_dense_id: d,
                rel_kind: sec[off + 20],
                direction: sec[off + 21],
                edge_flags: read_u16_le(sec, off + 22),
            });
        }
        out
    }

    /// Selective read-time closure traversal over `TAG_RELATION_CSR` governed by [`EdgeFilterMask`]
    /// with hub-degree decay `1.0 / (2.0 + deg as f32).log2()` (Phase 15, #119).
    ///
    /// Returns `(fact_dense_id, score)` pairs sorted by descending score, then ascending `dense_id`.
    pub fn collect_filtered_relation_neighborhood(
        &self,
        seed_hashes: &[u64],
        mask: &EdgeFilterMask,
        tombstone: Option<&Tombstone>,
    ) -> Vec<(u32, f32)> {
        if seed_hashes.is_empty()
            || mask.max_hops == 0
            || self.section_slice(TAG_RELATION_CSR).len() < 24
        {
            return Vec::new();
        }
        let mut visited_entities: std::collections::BTreeSet<u64> =
            seed_hashes.iter().copied().collect();
        let mut frontier: Vec<(u64, f32)> = visited_entities.iter().map(|&h| (h, 1.0f32)).collect();
        let mut best_scores: HashMap<u32, f32> = HashMap::new();

        for _hop in 0..mask.max_hops {
            if frontier.is_empty() {
                break;
            }
            let mut next_scores: std::collections::BTreeMap<u64, f32> =
                std::collections::BTreeMap::new();
            for (eh, base_score) in frontier {
                let incident = self.relation_edges_by_hash(eh);
                let deg = incident.len();
                let decay = mask.decay_for_degree(deg);
                for edge in incident {
                    if !edge.matches_filter(mask) {
                        continue;
                    }
                    let d = edge.fact_dense_id;
                    if tombstone.is_some_and(|t| t.is_dead(d))
                        || self.fact_meta_v2(d).is_none_or(|m| m.is_superseded())
                    {
                        continue;
                    }
                    let edge_score = base_score * decay;
                    best_scores
                        .entry(d)
                        .and_modify(|s| {
                            if edge_score > *s {
                                *s = edge_score;
                            }
                        })
                        .or_insert(edge_score);
                    if !visited_entities.contains(&edge.dst_entity_hash) {
                        let cand = edge_score * 0.85;
                        next_scores
                            .entry(edge.dst_entity_hash)
                            .and_modify(|s| {
                                if cand > *s {
                                    *s = cand;
                                }
                            })
                            .or_insert(cand);
                    }
                }
            }
            for &dst_h in next_scores.keys() {
                visited_entities.insert(dst_h);
            }
            frontier = next_scores.into_iter().collect();
        }
        let mut out: Vec<(u32, f32)> = best_scores.into_iter().collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    /// Returns `true` iff at least one relation edge in `TAG_RELATION_CSR` belongs to a tombstoned fact.
    pub fn has_dead_relation_edge(&self, tombstone: &Tombstone) -> bool {
        if tombstone.dead_count() == 0 {
            return false;
        }
        let sec = self.section_slice(TAG_RELATION_CSR);
        let n = sec.len() / 24;
        for idx in 0..n {
            let d = read_u32_le(sec, idx * 24 + 16);
            if tombstone.is_dead(d) {
                return true;
            }
        }
        false
    }

    /// Collects sorted unique non-dead, non-superseded, non-derived relation premise `dense_id`s within `max_hops`
    /// of `seed_hashes` across `TAG_RELATION_CSR` (localized relation closure without full-pack decode).
    pub fn collect_relation_neighborhood_dense_ids(
        &self,
        seed_hashes: &[u64],
        max_hops: usize,
        tombstone: Option<&Tombstone>,
    ) -> Vec<u32> {
        if seed_hashes.is_empty() || max_hops == 0 || self.section_slice(TAG_RELATION_CSR).len() < 24 {
            return Vec::new();
        }
        let mut visited_entities: std::collections::HashSet<u64> =
            seed_hashes.iter().copied().collect();
        let mut frontier: Vec<u64> = visited_entities.iter().copied().collect();
        let mut dense_ids: Vec<u32> = Vec::new();

        for _ in 0..max_hops {
            if frontier.is_empty() {
                break;
            }
            let mut next_frontier = Vec::new();
            for eh in frontier {
                for edge in self.relation_edges_by_hash(eh) {
                    let d = edge.fact_dense_id;
                    if tombstone.is_some_and(|t| t.is_dead(d))
                        || self.is_fact_derived(d)
                        || self.fact_meta_v2(d).is_none_or(|m| m.is_superseded())
                    {
                        continue;
                    }
                    dense_ids.push(d);
                    if visited_entities.insert(edge.dst_entity_hash) {
                        next_frontier.push(edge.dst_entity_hash);
                    }
                }
            }
            frontier = next_frontier;
        }
        dense_ids.sort_unstable();
        dense_ids.dedup();
        dense_ids
    }

    /// `dense_id`s of the facts that state a call between two code symbols.
    pub(crate) fn code_call_dense_ids(&self) -> std::collections::HashSet<u32> {
        let calls = CodeEdgeKind::Calls.as_u8();
        self.section_slice(TAG_RELATION_CSR)
            .chunks_exact(24)
            .filter(|edge| edge[20] == calls)
            .map(|edge| read_u32_le(edge, 16))
            .collect()
    }

    /// Collects all surviving non-superseded, non-derived relation premise `dense_id`s referenced in `TAG_RELATION_CSR`.
    pub fn all_live_relation_premise_dense_ids(&self, tombstone: Option<&Tombstone>) -> Vec<u32> {
        let sec = self.section_slice(TAG_RELATION_CSR);
        let n = sec.len() / 24;
        let mut out = Vec::new();
        for idx in 0..n {
            let d = read_u32_le(sec, idx * 24 + 16);
            if tombstone.is_some_and(|t| t.is_dead(d))
                || self.is_fact_derived(d)
                || self.fact_meta_v2(d).is_none_or(|m| m.is_superseded())
            {
                continue;
            }
            out.push(d);
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    #[inline]
    pub(crate) fn raw_token_arena_slice(&self) -> &[u8] {
        self.section_slice(TAG_TOKEN_ARENA)
    }

    #[inline]
    pub(crate) fn raw_title_bytes(&self, meta: &FactMetaV2) -> &[u8] {
        if meta.title_len == 0 {
            return &[];
        }
        let pool = self.section_slice(TAG_STRING_POOL);
        let start = meta.title_off as usize;
        let Some(end) = start.checked_add(meta.title_len as usize) else {
            return &[];
        };
        if end <= pool.len() {
            &pool[start..end]
        } else {
            &[]
        }
    }

    #[inline]
    pub(crate) fn raw_alias_payload_slice(&self, dense_id: u32) -> &[u8] {
        if dense_id >= self.header.num_facts {
            return &[];
        }
        let sec = self.section_slice(TAG_ALIAS_CSR);
        let n_offsets = (self.header.num_facts as usize).saturating_add(1);
        let alias_u64 = (self.header.flags & BPACK_FLAG_ALIAS_U64) != 0;
        let stride = if alias_u64 { 8 } else { 4 };
        let Some(header_bytes) = n_offsets.checked_mul(stride) else {
            return &[];
        };
        if sec.len() < header_bytes {
            return &[];
        }
        let idx = dense_id as usize;
        let (off_start, off_end) = if alias_u64 {
            let Some(s) = usize::try_from(read_u64_le(sec, idx * 8)).ok() else {
                return &[];
            };
            let Some(e) = usize::try_from(read_u64_le(sec, (idx + 1) * 8)).ok() else {
                return &[];
            };
            (s, e)
        } else {
            (
                read_u32_le(sec, idx * 4) as usize,
                read_u32_le(sec, (idx + 1) * 4) as usize,
            )
        };
        let Some(abs_start) = header_bytes.checked_add(off_start) else {
            return &[];
        };
        let Some(abs_end) = header_bytes.checked_add(off_end) else {
            return &[];
        };
        if abs_start <= abs_end && abs_end <= sec.len() {
            &sec[abs_start..abs_end]
        } else {
            &[]
        }
    }

    /// Zero-copy cross-script Katakana ↔ ASCII phonetic search directly over `.bpack` v2's
    /// precompiled `TAG_PHONETIC_INDEX` section (0 BPE decodes, 0 heap index build).
    pub fn search_phonetic_cross_script(
        &self,
        q_phon: &[PhoneticToken],
        facet_filter: Option<u64>,
        tombstone: Option<&Tombstone>,
        top_k: usize,
    ) -> Vec<BpackHit> {
        self.search_phonetic_cross_script_with_doc_count(
            q_phon,
            facet_filter,
            tombstone,
            top_k,
            self.header.num_facts as u64,
        )
    }

    pub(crate) fn search_phonetic_cross_script_with_doc_count(
        &self,
        q_phon: &[PhoneticToken],
        facet_filter: Option<u64>,
        tombstone: Option<&Tombstone>,
        top_k: usize,
        corpus_docs: u64,
    ) -> Vec<BpackHit> {
        if q_phon.is_empty()
            || top_k == 0
            || crate::reasoning::phonetic_bridge_disabled()
            || !self.bloom_might_match_phonetics(q_phon)
        {
            return Vec::new();
        }
        let sec = self.section_slice(TAG_PHONETIC_INDEX);
        if sec.len() < 16 {
            return Vec::new();
        }
        let Some(kata_len) = usize::try_from(read_u64_le(sec, 0)).ok() else {
            return Vec::new();
        };
        let Some(ascii_len) = usize::try_from(read_u64_le(sec, 8)).ok() else {
            return Vec::new();
        };
        let Some(kata_end) = 16usize.checked_add(kata_len) else {
            return Vec::new();
        };
        let Some(ascii_end) = kata_end.checked_add(ascii_len) else {
            return Vec::new();
        };
        if ascii_end > sec.len() {
            return Vec::new();
        }
        let Some(kata_sub) = ParsedPhoneticSub::parse(&sec[16..kata_end]) else {
            return Vec::new();
        };
        let Some(ascii_sub) = ParsedPhoneticSub::parse(&sec[kata_end..ascii_end]) else {
            return Vec::new();
        };

        let num_docs = (corpus_docs.max(self.header.num_facts as u64).max(2)) as f64;
        let phon_mult = crate::reasoning::phonetic_weight_multiplier();
        // Deduplicate by target (is_ascii_target, sid) keeping the maximum weight so that
        // overlapping query tokens (e.g. single token + adjacent 2-word compound skeleton)
        // never double-count the same target skeleton in the same document.
        let mut best_skel_weight: HashMap<(bool, u32), f64> = HashMap::new();
        let mut cand_sids: Vec<u32> = Vec::new();

        for qt in q_phon {
            if qt.skeleton.len() < 2 {
                continue;
            }
            let target_is_ascii = qt.is_katakana;
            let target = if target_is_ascii {
                if ascii_sub.num_skels == 0 {
                    continue;
                }
                &ascii_sub
            } else {
                if kata_sub.num_skels == 0 {
                    continue;
                }
                &kata_sub
            };

            let qb = qt.skeleton.as_bytes();
            let pre2 = u16::from_le_bytes([qb[0], qb[1]]);
            let suf2 = u16::from_le_bytes([qb[qb.len() - 2], qb[qb.len() - 1]]);

            cand_sids.clear();
            ParsedPhoneticSub::collect_bucket_ids(
                target.pre_buckets,
                target.num_pre_b,
                target.pre_ids,
                pre2,
                &mut cand_sids,
            );
            ParsedPhoneticSub::collect_bucket_ids(
                target.suf_buckets,
                target.num_suf_b,
                target.suf_ids,
                suf2,
                &mut cand_sids,
            );
            cand_sids.sort_unstable();
            cand_sids.dedup();

            for &sid in &cand_sids {
                let Some((skel_str, df, _)) = target.skel_record(sid) else {
                    continue;
                };
                if !crate::reasoning::phonetic_skeletons_match(&qt.skeleton, skel_str) {
                    continue;
                }
                let df_f = df.max(1) as f64;
                let idf = ((num_docs + 1.0) / (df_f + 0.5)).log2().max(1.5);
                // Keep cross-script phonetic contribution strictly below same-df exact lexical BM25.
                let exact_bonus = if skel_str == qt.skeleton { 1.0 } else { 0.8 };
                let weight = idf * phon_mult * exact_bonus;
                best_skel_weight
                    .entry((target_is_ascii, sid))
                    .and_modify(|w| {
                        if weight > *w {
                            *w = weight;
                        }
                    })
                    .or_insert(weight);
            }
        }

        let mut scores: HashMap<u32, f64> = HashMap::new();
        for ((target_is_ascii, sid), weight) in best_skel_weight {
            let target = if target_is_ascii { &ascii_sub } else { &kata_sub };
            let Some((_, df, post_bytes)) = target.skel_record(sid) else {
                continue;
            };
            let mut pos = 0usize;
            let mut prev = 0u32;
            let mut idx = 0u32;
            while idx < df && pos < post_bytes.len() {
                let Some(delta) = read_varint(post_bytes, &mut pos) else {
                    break;
                };
                let dense_id = if idx == 0 {
                    delta
                } else {
                    prev.saturating_add(delta)
                };
                prev = dense_id;
                idx += 1;

                if tombstone.is_some_and(|t| t.is_dead(dense_id)) {
                    continue;
                }
                let Some(meta) = self.fact_meta_v2(dense_id) else {
                    continue;
                };
                if meta.is_superseded() {
                    continue;
                }
                if let Some(mask) = facet_filter {
                    if (meta.facet_mask & mask) == 0 {
                        continue;
                    }
                }
                *scores.entry(dense_id).or_insert(0.0) += weight;
            }
        }

        let mut out: Vec<BpackHit> = scores
            .into_iter()
            .filter_map(|(dense_id, score)| {
                let meta = self.fact_meta_v2(dense_id)?;
                if meta.is_superseded() {
                    return None;
                }
                Some(BpackHit {
                    dense_id,
                    fact_id: meta.fact_id_hash,
                    score,
                })
            })
            .collect();
        out.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.dense_id.cmp(&b.dense_id))
        });
        out.truncate(top_k);
        out
    }

    /// Exact Top-K retrieval using **Block-Max WAND** over 128-doc blocks
    /// (with $O(\log B)$ separated `BlockSkipEntry` galloping/binary skips on `.bpack` v2),
    /// optional `facet_filter` (bitmask; `None` = all facets), and optional `.btomb` tombstone bitmap.
    ///
    /// Returns `(hits sorted by (score desc, fact_id asc), SearchStats)`.
    pub fn search_block_max_wand(
        &self,
        query_tokens: &[TokenId],
        facet_filter: Option<u64>,
        tombstone: Option<&Tombstone>,
        top_k: usize,
    ) -> (Vec<BpackHit>, SearchStats) {
        let mut stats = SearchStats::default();
        if top_k == 0 || query_tokens.is_empty() || self.header.num_facts == 0 {
            return (Vec::new(), stats);
        }

        let mut uniq: Vec<TokenId> = query_tokens.to_vec();
        uniq.sort_unstable();
        uniq.dedup();

        let separated_skip = self.has_separated_skip();
        let post_sec = self.section_slice(TAG_TOKEN_POSTINGS);
        let mut cursors: Vec<BlockCursor<'_>> = Vec::new();
        for tok in uniq {
            if !self.bloom_contains_token(tok) {
                continue;
            }
            if let Some(entry) = self.lookup_dict(TAG_TOKEN_DICT, tok as u64) {
                let Some(start) = usize::try_from(entry.offset).ok() else {
                    continue;
                };
                let Some(blen) = usize::try_from(entry.byte_len).ok() else {
                    continue;
                };
                let Some(end) = start.checked_add(blen) else {
                    continue;
                };
                if end <= post_sec.len() && entry.num_blocks > 0 {
                    let surprisal =
                        (self.header.doc_count.max(1) as f64 / entry.df.max(1) as f64).log2();
                    let c = BlockCursor::new(
                        &post_sec[start..end],
                        entry.num_blocks as usize,
                        entry.df as usize,
                        entry.max_score(),
                        surprisal,
                        separated_skip,
                    );
                    if c.has_doc() {
                        cursors.push(c);
                    }
                }
            }
        }
        if cursors.is_empty() {
            return (Vec::new(), stats);
        }

        let mut heap: BinaryHeap<HeapHit> =
            BinaryHeap::with_capacity(top_k.min(self.header.num_facts as usize).saturating_add(1));
        let mut theta: f64 = 0.0;

        loop {
            cursors.retain(|c| c.has_doc());
            if cursors.is_empty() {
                break;
            }
            cursors.sort_unstable_by_key(|c| c.cur_doc());

            // 1. Find pivot term where cumulative global upper bound + eps >= theta
            //    (preserves fact_id tie-break on equal scores and tolerates f32 UB rounding).
            let eps = wand_score_eps(theta);
            let mut ub_sum = 0.0f64;
            let mut pivot_idx = None;
            for (i, c) in cursors.iter().enumerate() {
                ub_sum += c.global_max as f64;
                if heap.len() < top_k || (ub_sum > 0.0 && ub_sum + eps >= theta) {
                    pivot_idx = Some(i);
                    break;
                }
            }
            let Some(p_idx) = pivot_idx else {
                break;
            };
            let pivot_doc = cursors[p_idx].cur_doc();

            let mut p_end = p_idx;
            while p_end + 1 < cursors.len() && cursors[p_end + 1].cur_doc() == pivot_doc {
                p_end += 1;
            }

            // 2. Block-Max check: sum block_max_score for all cursors up to p_end
            //    aligned to blocks covering pivot_doc ($O(\log B)$ via separated BlockSkipEntry on v2).
            let mut bm_sum = 0.0f64;
            let mut min_block_end = u32::MAX;
            for c in &mut cursors[..=p_end] {
                if let Some((b_max, b_end)) = c.shallow_block_for(pivot_doc, &mut stats) {
                    bm_sum += b_max as f64;
                    if b_end < min_block_end {
                        min_block_end = b_end;
                    }
                }
            }

            if heap.len() >= top_k && bm_sum + eps < theta {
                let next_after_pivot = if p_end + 1 < cursors.len() {
                    cursors[p_end + 1].cur_doc()
                } else {
                    u32::MAX
                };
                let next_target = min_block_end
                    .saturating_add(1)
                    .min(next_after_pivot)
                    .max(pivot_doc.saturating_add(1));
                let mut best_c = 0usize;
                for i in 1..=p_end {
                    if cursors[i].global_max > cursors[best_c].global_max {
                        best_c = i;
                    }
                }
                if cursors[best_c].cur_doc() < next_target {
                    cursors[best_c].advance_to(next_target, &mut stats);
                } else {
                    cursors[best_c].advance_one(&mut stats);
                }
                continue;
            }

            // 3. Score pivot_doc if cursors[0] is aligned; else advance cursors[..p_idx] to pivot_doc.
            if cursors[0].cur_doc() == pivot_doc {
                let mut base_score = 0.0f64;
                for c in &mut cursors[..=p_end] {
                    if c.cur_doc() == pivot_doc {
                        base_score += c.surprisal;
                        c.advance_one(&mut stats);
                    }
                }

                let dead = tombstone.is_some_and(|t| t.is_dead(pivot_doc));
                if !dead {
                    if let Some(meta) = self.fact_meta_v2(pivot_doc) {
                        let facet_ok = facet_filter
                            .is_none_or(|mask| (meta.facet_mask & mask) != 0);
                        if !meta.is_superseded() && facet_ok {
                            stats.docs_scored += 1;
                            let final_score = base_score * kind_weight(meta.kind());
                            let candidate = HeapHit {
                                dense_id: pivot_doc,
                                fact_id: meta.fact_id_hash,
                                score: final_score,
                            };
                            if heap.len() < top_k {
                                heap.push(candidate);
                                if heap.len() == top_k {
                                    theta = heap.peek().unwrap().score;
                                }
                            } else if let Some(worst) = heap.peek() {
                                if candidate.better_than(worst) {
                                    heap.pop();
                                    heap.push(candidate);
                                    theta = heap.peek().unwrap().score;
                                }
                            }
                        }
                    }
                }
            } else {
                for c in &mut cursors[..p_idx] {
                    if c.cur_doc() < pivot_doc {
                        c.advance_to(pivot_doc, &mut stats);
                    }
                }
            }
        }

        let mut results: Vec<BpackHit> = heap
            .into_iter()
            .map(|h| BpackHit {
                dense_id: h.dense_id,
                fact_id: h.fact_id,
                score: h.score,
            })
            .collect();
        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.fact_id.cmp(&b.fact_id))
        });
        (results, stats)
    }

    /// Serialize selected dense fact IDs into a fixed-budget token pack
    /// directly from `TokenArena` (zero text re-tokenization).
    pub fn pack_tokens_within_budget(
        &self,
        hits: &[BpackHit],
        delimiter: TokenId,
        budget_tokens: usize,
    ) -> (Vec<u32>, Vec<TokenId>) {
        let mut selected = Vec::new();
        let mut out = Vec::new();
        for hit in hits {
            let toks = self.fact_tokens(hit.dense_id);
            let delim_cost = if selected.is_empty() { 0 } else { 1 };
            if out.len() + delim_cost + toks.len() > budget_tokens {
                continue;
            }
            if delim_cost == 1 {
                out.push(delimiter);
            }
            out.extend_from_slice(&toks);
            selected.push(hit.dense_id);
        }
        (selected, out)
    }
}

/// Min-heap wrapper so `BinaryHeap::peek` returns the lowest-ranked hit
/// (lowest score, or highest `fact_id` on tie).
/// Scale-aware tolerance for WAND upper-bound comparisons (`f32` UB vs `f64` theta)
/// so equal-score `fact_id` tie-breaking and high-score rounding never mis-prune.
#[inline]
fn wand_score_eps(theta: f64) -> f64 {
    1e-6_f64.max(theta.abs() * 1e-5)
}

#[derive(Clone, Copy, Debug)]
struct HeapHit {
    dense_id: u32,
    fact_id: FactId,
    score: f64,
}

impl HeapHit {
    fn better_than(&self, other: &Self) -> bool {
        match self
            .score
            .partial_cmp(&other.score)
            .unwrap_or(std::cmp::Ordering::Equal)
        {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Equal => self.fact_id < other.fact_id,
        }
    }
}

impl PartialEq for HeapHit {
    fn eq(&self, other: &Self) -> bool {
        self.fact_id == other.fact_id && self.score.to_bits() == other.score.to_bits()
    }
}
impl Eq for HeapHit {}

impl PartialOrd for HeapHit {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapHit {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .score
            .partial_cmp(&self.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| self.fact_id.cmp(&other.fact_id))
    }
}

/// Lazy cursor over Block-Max encoded postings for one term (supporting both
/// `.bpack` v2 separated `BlockSkipEntry[]` $O(\log B)$ binary/galloping skips
/// and legacy `.bpack` v1 interleaved 12B block headers).
struct BlockCursor<'a> {
    data: &'a [u8],
    separated_skip: bool,
    skip_table_bytes: usize,
    total_df: usize,
    num_blocks: usize,
    block_idx: usize,
    block_offset: usize,
    score_scale: f32,
    zero_surp_block_ub: f32,
    global_max: f32,
    surprisal: f64,
    decoded_block_idx: Option<usize>,
    block_docs: Vec<u32>,
    in_block_pos: usize,
    cur_block_last: u32,
    cur_block_max: f32,
    cur_block_next_off: usize,
    exhausted: bool,
}

impl<'a> BlockCursor<'a> {
    fn new(
        data: &'a [u8],
        num_blocks: usize,
        total_df: usize,
        global_max: f32,
        surprisal: f64,
        separated_skip: bool,
    ) -> Self {
        Self::new_scaled(data, num_blocks, total_df, global_max, surprisal, 1.0, 0.0, separated_skip)
    }

    #[allow(clippy::too_many_arguments)]
    fn new_scaled(
        data: &'a [u8],
        num_blocks: usize,
        total_df: usize,
        raw_global_max: f32,
        surprisal: f64,
        score_scale: f32,
        zero_surp_block_ub: f32,
        separated_skip: bool,
    ) -> Self {
        let skip_table_bytes = if separated_skip {
            num_blocks.saturating_mul(12)
        } else {
            0
        };
        let valid = num_blocks > 0 && (!separated_skip || skip_table_bytes <= data.len());
        let global_max = if zero_surp_block_ub > 0.0 {
            zero_surp_block_ub
        } else {
            raw_global_max * score_scale
        };
        let mut c = Self {
            data,
            separated_skip,
            skip_table_bytes,
            total_df,
            num_blocks,
            block_idx: 0,
            block_offset: 0,
            score_scale,
            zero_surp_block_ub,
            global_max,
            surprisal,
            decoded_block_idx: None,
            block_docs: Vec::with_capacity(BLOCK_SIZE),
            in_block_pos: 0,
            cur_block_last: 0,
            cur_block_max: 0.0,
            cur_block_next_off: 0,
            exhausted: !valid,
        };
        if !c.exhausted {
            c.read_current_block_header();
            c.decode_current_block();
        }
        c
    }

    #[inline]
    fn has_doc(&self) -> bool {
        !self.exhausted
    }

    #[inline]
    fn cur_doc(&self) -> u32 {
        self.block_docs[self.in_block_pos]
    }

    #[inline]
    fn v2_skip_last_doc(&self, idx: usize) -> u32 {
        read_u32_le(self.data, idx * 12)
    }

    #[inline]
    fn scale_block_max(&self, raw: f32) -> f32 {
        if self.zero_surp_block_ub > 0.0 {
            self.zero_surp_block_ub
        } else {
            raw * self.score_scale
        }
    }

    #[inline]
    fn v2_skip_max_score(&self, idx: usize) -> f32 {
        self.scale_block_max(f32::from_bits(read_u32_le(self.data, idx * 12 + 4)))
    }

    #[inline]
    fn v2_payload_bounds(&self, idx: usize) -> Option<(usize, usize)> {
        let rel_start = if idx == 0 {
            0usize
        } else {
            read_u32_le(self.data, (idx - 1) * 12 + 8) as usize
        };
        let rel_end = read_u32_le(self.data, idx * 12 + 8) as usize;
        let abs_start = self.skip_table_bytes.checked_add(rel_start)?;
        let abs_end = self.skip_table_bytes.checked_add(rel_end)?;
        if abs_start <= abs_end && abs_end <= self.data.len() {
            Some((abs_start, abs_end))
        } else {
            None
        }
    }

    /// Galloping (exponential) + binary search over contiguous 12B `BlockSkipEntry[]`
    /// starting at `start_idx` ($O(\log \Delta B)$, zero varint payload page touches).
    #[inline]
    fn v2_find_block_from(&self, start_idx: usize, target_doc: u32) -> Option<usize> {
        if start_idx >= self.num_blocks {
            return None;
        }
        if self.v2_skip_last_doc(start_idx) >= target_doc {
            return Some(start_idx);
        }
        let mut prev = start_idx;
        let mut step = 1usize;
        let mut hi = start_idx + 1;
        while hi < self.num_blocks && self.v2_skip_last_doc(hi) < target_doc {
            prev = hi;
            step = step.saturating_mul(2);
            hi = start_idx.saturating_add(step);
        }
        let mut lo = prev + 1;
        let mut right = hi.min(self.num_blocks - 1) + 1;
        while lo < right {
            let mid = lo + (right - lo) / 2;
            if self.v2_skip_last_doc(mid) < target_doc {
                lo = mid + 1;
            } else {
                right = mid;
            }
        }
        if lo < self.num_blocks && self.v2_skip_last_doc(lo) >= target_doc {
            Some(lo)
        } else {
            None
        }
    }

    fn read_current_block_header(&mut self) {
        if self.block_idx >= self.num_blocks {
            self.exhausted = true;
            return;
        }
        if self.separated_skip {
            self.cur_block_last = self.v2_skip_last_doc(self.block_idx);
            self.cur_block_max = self.v2_skip_max_score(self.block_idx);
        } else {
            if self.block_offset + 12 > self.data.len() {
                self.exhausted = true;
                return;
            }
            let off = self.block_offset;
            self.cur_block_last = read_u32_le(self.data, off);
            self.cur_block_max = self.scale_block_max(f32::from_bits(read_u32_le(self.data, off + 4)));
            let payload_len = read_u16_le(self.data, off + 10) as usize;
            self.cur_block_next_off = off + 12 + payload_len;
        }
    }

    fn decode_current_block(&mut self) {
        if self.exhausted || self.decoded_block_idx == Some(self.block_idx) {
            return;
        }
        self.block_docs.clear();
        self.in_block_pos = 0;
        if self.separated_skip {
            let Some((p_start, p_end)) = self.v2_payload_bounds(self.block_idx) else {
                self.exhausted = true;
                return;
            };
            let payload = &self.data[p_start..p_end];
            let expected_count = if self.block_idx + 1 < self.num_blocks {
                BLOCK_SIZE
            } else {
                self.total_df
                    .saturating_sub(self.block_idx * BLOCK_SIZE)
                    .min(BLOCK_SIZE)
            };
            let mut pos = 0usize;
            let mut prev = 0u32;
            let mut i = 0usize;
            while pos < payload.len() && (expected_count == 0 || i < expected_count) {
                let Some(delta) = read_varint(payload, &mut pos) else {
                    break;
                };
                let doc = if i == 0 {
                    delta
                } else {
                    let Some(next_doc) = prev.checked_add(delta) else {
                        self.exhausted = true;
                        break;
                    };
                    next_doc
                };
                self.block_docs.push(doc);
                prev = doc;
                i += 1;
            }
        } else {
            let off = self.block_offset;
            if off.checked_add(12).is_none_or(|e| e > self.data.len()) {
                self.exhausted = true;
                return;
            }
            let count = read_u16_le(self.data, off + 8) as usize;
            let payload_len = read_u16_le(self.data, off + 10) as usize;
            let Some(end) = (off + 12).checked_add(payload_len) else {
                self.exhausted = true;
                return;
            };
            if end > self.data.len() {
                self.exhausted = true;
                return;
            }
            let payload = &self.data[off + 12..end];
            let mut pos = 0usize;
            let mut prev = 0u32;
            for i in 0..count {
                if let Some(delta) = read_varint(payload, &mut pos) {
                    let doc = if i == 0 {
                        delta
                    } else {
                        let Some(next_doc) = prev.checked_add(delta) else {
                            self.exhausted = true;
                            break;
                        };
                        next_doc
                    };
                    self.block_docs.push(doc);
                    prev = doc;
                } else {
                    break;
                }
            }
        }
        self.decoded_block_idx = Some(self.block_idx);
        if self.block_docs.is_empty() {
            self.exhausted = true;
        }
    }

    /// Shallowly inspect the block header covering `target_doc` without decoding
    /// intermediate blocks ($O(\log \Delta B)$ binary/galloping lookup on `.bpack` v2).
    fn shallow_block_for(&self, target_doc: u32, _stats: &mut SearchStats) -> Option<(f32, u32)> {
        if self.exhausted {
            return None;
        }
        if self.separated_skip {
            let b_idx = self.v2_find_block_from(self.block_idx, target_doc)?;
            return Some((self.v2_skip_max_score(b_idx), self.v2_skip_last_doc(b_idx)));
        }
        let mut b_idx = self.block_idx;
        let mut off = self.block_offset;
        while b_idx < self.num_blocks && off + 12 <= self.data.len() {
            let last_doc = read_u32_le(self.data, off);
            let b_max = self.scale_block_max(f32::from_bits(read_u32_le(self.data, off + 4)));
            let payload_len = read_u16_le(self.data, off + 10) as usize;
            if last_doc >= target_doc {
                return Some((b_max, last_doc));
            }
            off += 12 + payload_len;
            b_idx += 1;
        }
        None
    }

    fn advance_one(&mut self, stats: &mut SearchStats) {
        if self.exhausted {
            return;
        }
        self.in_block_pos += 1;
        if self.in_block_pos < self.block_docs.len() {
            return;
        }
        self.block_idx += 1;
        if !self.separated_skip {
            self.block_offset = self.cur_block_next_off;
        }
        if self.block_idx >= self.num_blocks {
            self.exhausted = true;
            return;
        }
        self.read_current_block_header();
        if !self.exhausted {
            stats.blocks_decoded += 1;
            self.decode_current_block();
        }
    }

    fn advance_to(&mut self, target_doc: u32, stats: &mut SearchStats) {
        if self.exhausted || self.cur_doc() >= target_doc {
            return;
        }
        if self.cur_block_last < target_doc {
            if self.separated_skip {
                match self.v2_find_block_from(self.block_idx + 1, target_doc) {
                    Some(target_idx) => {
                        stats.blocks_skipped += target_idx - self.block_idx;
                        self.block_idx = target_idx;
                        self.read_current_block_header();
                    }
                    None => {
                        stats.blocks_skipped += self.num_blocks - self.block_idx;
                        self.exhausted = true;
                        return;
                    }
                }
            } else {
                while !self.exhausted && self.cur_block_last < target_doc {
                    self.block_idx += 1;
                    self.block_offset = self.cur_block_next_off;
                    stats.blocks_skipped += 1;
                    if self.block_idx >= self.num_blocks {
                        self.exhausted = true;
                        return;
                    }
                    self.read_current_block_header();
                }
            }
        }
        if self.exhausted {
            return;
        }
        if self.decoded_block_idx != Some(self.block_idx) {
            stats.blocks_decoded += 1;
            self.decode_current_block();
        }
        if self.exhausted || self.in_block_pos >= self.block_docs.len() {
            self.exhausted = true;
            return;
        }
        let slice = &self.block_docs[self.in_block_pos..];
        match slice.binary_search(&target_doc) {
            Ok(rel) => self.in_block_pos += rel,
            Err(rel) => {
                self.in_block_pos += rel;
                if self.in_block_pos >= self.block_docs.len() {
                    self.advance_one(stats);
                }
            }
        }
    }
}


// ============================================================================
// Phase 2: Zero-Retokenize K-Way Binary Streaming Merge (`merge_bpacks*`)
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct FactMergeHead {
    fact_id_hash: u64,
    shard_idx: usize,
    dense_id: u32,
    meta: FactMetaV2,
    is_live: bool,
}

impl PartialEq for FactMergeHead {
    fn eq(&self, other: &Self) -> bool {
        self.fact_id_hash == other.fact_id_hash && self.shard_idx == other.shard_idx
    }
}
impl Eq for FactMergeHead {}

impl PartialOrd for FactMergeHead {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FactMergeHead {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Min-heap on `fact_id_hash` ascending; on tie, NEWER shard (`shard_idx` higher) pops first.
        other
            .fact_id_hash
            .cmp(&self.fact_id_hash)
            .then_with(|| self.shard_idx.cmp(&other.shard_idx))
    }
}

fn next_shard_fact(
    pack: &Bpack,
    tomb: Option<&Tombstone>,
    mut start_dense: u32,
) -> Option<(u32, FactMetaV2, bool)> {
    let n = pack.num_facts();
    while start_dense < n {
        let d = start_dense;
        start_dense += 1;
        let Some(meta) = pack.fact_meta_v2(d) else {
            continue;
        };
        let is_live = !tomb.is_some_and(|t| t.is_dead(d)) && !meta.is_superseded();
        return Some((d, meta, is_live));
    }
    None
}

struct ShardDictIter<'a> {
    dict: &'a [u8],
    post: &'a [u8],
    stride: usize,
    separated_skip: bool,
    idx: usize,
    count: usize,
}

impl<'a> ShardDictIter<'a> {
    fn new(pack: &'a Bpack, dict_tag: u32, post_tag: u32) -> Self {
        let dict = pack.section_slice(dict_tag);
        let post = pack.section_slice(post_tag);
        let stride = if pack.version() >= BPACK_VERSION { 40 } else { 32 };
        let count = dict.len() / stride;
        Self {
            dict,
            post,
            stride,
            separated_skip: pack.has_separated_skip(),
            idx: 0,
            count,
        }
    }

    #[inline]
    fn current_entry(&self) -> Option<PostingDictEntryV2> {
        if self.idx >= self.count {
            return None;
        }
        let base = self.idx * self.stride;
        if self.stride == 40 {
            Some(decode_dict_entry_v2(&self.dict[base..base + 40]))
        } else {
            Some(decode_dict_entry_v1_as_v2(&self.dict[base..base + 32]))
        }
    }

    #[inline]
    fn advance(&mut self) {
        self.idx += 1;
    }

    fn decode_remapped_into(&self, entry: &PostingDictEntryV2, remap: &[u32], out: &mut Vec<u32>) {
        if entry.num_blocks == 0 || entry.df == 0 {
            return;
        }
        let Some(start) = usize::try_from(entry.offset).ok() else {
            return;
        };
        let Some(blen) = usize::try_from(entry.byte_len).ok() else {
            return;
        };
        let Some(end) = start.checked_add(blen) else {
            return;
        };
        if end > self.post.len() {
            return;
        }
        let data = &self.post[start..end];
        let num_blocks = entry.num_blocks as usize;
        let total_df = entry.df as usize;

        if self.separated_skip {
            let Some(skip_bytes) = num_blocks.checked_mul(12) else {
                return;
            };
            if skip_bytes > data.len() {
                return;
            }
            for b in 0..num_blocks {
                let rel_start = if b == 0 {
                    0usize
                } else {
                    read_u32_le(data, (b - 1) * 12 + 8) as usize
                };
                let rel_end = read_u32_le(data, b * 12 + 8) as usize;
                let Some(abs_start) = skip_bytes.checked_add(rel_start) else {
                    break;
                };
                let Some(abs_end) = skip_bytes.checked_add(rel_end) else {
                    break;
                };
                if abs_start > abs_end || abs_end > data.len() {
                    break;
                }
                let payload = &data[abs_start..abs_end];
                let expected = if b + 1 < num_blocks {
                    BLOCK_SIZE
                } else {
                    total_df.saturating_sub(b * BLOCK_SIZE).min(BLOCK_SIZE)
                };
                let mut pos = 0usize;
                let mut prev = 0u32;
                let mut i = 0usize;
                while pos < payload.len() && (expected == 0 || i < expected) {
                    let Some(delta) = read_varint(payload, &mut pos) else {
                        break;
                    };
                    let doc = if i == 0 { delta } else { prev.saturating_add(delta) };
                    prev = doc;
                    i += 1;
                    if let Some(&new_d) = remap.get(doc as usize) {
                        if new_d != u32::MAX {
                            out.push(new_d);
                        }
                    }
                }
            }
        } else {
            let mut off = 0usize;
            for _ in 0..num_blocks {
                if off.checked_add(12).is_none_or(|e| e > data.len()) {
                    break;
                }
                let count = read_u16_le(data, off + 8) as usize;
                let plen = read_u16_le(data, off + 10) as usize;
                let Some(p_end) = (off + 12).checked_add(plen) else {
                    break;
                };
                if p_end > data.len() {
                    break;
                }
                let payload = &data[off + 12..p_end];
                let mut pos = 0usize;
                let mut prev = 0u32;
                for i in 0..count {
                    let Some(delta) = read_varint(payload, &mut pos) else {
                        break;
                    };
                    let doc = if i == 0 { delta } else { prev.saturating_add(delta) };
                    prev = doc;
                    if let Some(&new_d) = remap.get(doc as usize) {
                        if new_d != u32::MAX {
                            out.push(new_d);
                        }
                    }
                }
                off = p_end;
            }
        }
    }
}

/// K-way streaming merge of one Block-Max dictionary + postings channel without building
/// a corpus-wide `HashMap<u64, Vec<u32>>`. Holds at most one term's postings in RAM at a time.
fn merge_posting_channel_streaming(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    remap: &[Vec<u32>],
    dict_tag: u32,
    post_tag: u32,
    new_doc_count: u64,
    fact_kind_weights: &[f32],
) -> (Vec<u8>, Vec<u8>, u32) {
    let mut iters: Vec<ShardDictIter<'_>> = inputs
        .iter()
        .map(|(pack, _)| ShardDictIter::new(pack, dict_tag, post_tag))
        .collect();
    let mut heap: BinaryHeap<std::cmp::Reverse<(u64, usize)>> =
        BinaryHeap::with_capacity(iters.len());
    for (s, it) in iters.iter().enumerate() {
        if let Some(e) = it.current_entry() {
            heap.push(std::cmp::Reverse((e.key, s)));
        }
    }

    let mut dict_bytes = Vec::new();
    let mut post_bytes = Vec::new();
    let mut distinct_keys = 0u32;

    let mut merged_docs: Vec<u32> = Vec::new();
    let mut skip_buf: Vec<u8> = Vec::new();
    let mut payload_buf: Vec<u8> = Vec::new();
    let n = new_doc_count.max(1) as f64;

    while let Some(std::cmp::Reverse((key, _))) = heap.peek().copied() {
        merged_docs.clear();
        while let Some(std::cmp::Reverse((k2, s))) = heap.peek().copied() {
            if k2 != key {
                break;
            }
            heap.pop();
            if let Some(entry) = iters[s].current_entry() {
                iters[s].decode_remapped_into(&entry, &remap[s], &mut merged_docs);
            }
            iters[s].advance();
            if let Some(next_e) = iters[s].current_entry() {
                heap.push(std::cmp::Reverse((next_e.key, s)));
            }
        }

        if merged_docs.is_empty() {
            continue;
        }
        merged_docs.sort_unstable();
        merged_docs.dedup();
        distinct_keys = distinct_keys.saturating_add(1);

        let df = merged_docs.len() as u32;
        let surprisal = (n / df as f64).log2() as f32;
        let start_off = post_bytes.len() as u64;
        let mut global_max: f32 = 0.0;
        let num_blocks = merged_docs.len().div_ceil(BLOCK_SIZE) as u32;

        skip_buf.clear();
        skip_buf.reserve((num_blocks as usize) * 12);
        payload_buf.clear();
        payload_buf.reserve(merged_docs.len() * 2);

        for chunk in merged_docs.chunks(BLOCK_SIZE) {
            let last_doc = *chunk.last().unwrap();
            let mut block_max: f32 = 0.0;
            for &d in chunk {
                let s = surprisal * fact_kind_weights[d as usize];
                if s > block_max {
                    block_max = s;
                }
            }
            if block_max > global_max {
                global_max = block_max;
            }
            let mut prev = 0u32;
            for (i, &d) in chunk.iter().enumerate() {
                let delta = if i == 0 { d } else { d - prev };
                write_varint(delta, &mut payload_buf);
                prev = d;
            }
            let rel_payload_end = payload_buf.len().min(u32::MAX as usize) as u32;
            skip_buf.extend_from_slice(&last_doc.to_le_bytes());
            skip_buf.extend_from_slice(&block_max.to_bits().to_le_bytes());
            skip_buf.extend_from_slice(&rel_payload_end.to_le_bytes());
        }

        post_bytes.extend_from_slice(&skip_buf);
        post_bytes.extend_from_slice(&payload_buf);

        let byte_len = post_bytes.len() as u64 - start_off;
        encode_dict_entry_v2(
            &PostingDictEntryV2 {
                key,
                offset: start_off,
                byte_len,
                df,
                num_blocks,
                max_score_bits: global_max.to_bits(),
                reserved: 0,
            },
            &mut dict_bytes,
        );
    }

    (dict_bytes, post_bytes, distinct_keys)
}

fn remap_phonetic_subtable_into(
    sub: &ParsedPhoneticSub<'_>,
    shard_remap: &[u32],
    dest: &mut HashMap<String, Vec<u32>>,
) {
    let mut local_ids = Vec::new();
    for sid in 0..(sub.num_skels as u32) {
        let Some((skel_str, df, post_bytes)) = sub.skel_record(sid) else {
            continue;
        };
        local_ids.clear();
        let mut pos = 0usize;
        let mut prev = 0u32;
        let mut idx = 0u32;
        while idx < df && pos < post_bytes.len() {
            let Some(delta) = read_varint(post_bytes, &mut pos) else {
                break;
            };
            let old_d = if idx == 0 { delta } else { prev.saturating_add(delta) };
            prev = old_d;
            idx += 1;
            if let Some(&new_d) = shard_remap.get(old_d as usize) {
                if new_d != u32::MAX {
                    local_ids.push(new_d);
                }
            }
        }
        if !local_ids.is_empty() {
            dest.entry(skel_str.to_string())
                .or_default()
                .extend_from_slice(&local_ids);
        }
    }
}

type V1DecodeFn<'a> = &'a dyn Fn(&[TokenId]) -> String;

fn merge_bpacks_core(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    v1_decode_fn: Option<V1DecodeFn<'_>>,
    opts: &BuildOptions,
    opaque_policy: OpaqueExtensionMergePolicy,
) -> io::Result<Vec<u8>> {
    if inputs.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "merge_bpacks requires at least one input .bpack",
        ));
    }

    // Validate and stage Phase 21 Infinite Context extension sections (Tags 21..=24) up front
    // so corrupted envelopes or non-remappable opaque extensions fail closed before any write.
    let mut shard_epoch_views: Vec<Option<BitemporalEpochSectionView<'_>>> =
        Vec::with_capacity(inputs.len());
    let mut any_bitemporal_epoch = false;
    let mut merged_epoch_flags: u16 = 0;
    let mut opaque_owners: Vec<(usize, u32, InfiniteSectionView<'_>)> = Vec::new();
    for (s_idx, &(pack, _)) in inputs.iter().enumerate() {
        if let Some(view) = pack.try_bitemporal_epoch_view()? {
            any_bitemporal_epoch = true;
            merged_epoch_flags |= view.flags();
            shard_epoch_views.push(Some(view));
        } else {
            shard_epoch_views.push(None);
        }
        for tag in OPAQUE_INFINITE_SECTION_TAGS {
            if let Some(view) = pack.try_infinite_section_view(tag)? {
                opaque_owners.push((s_idx, tag, view));
            }
        }
    }

    let mut non_empty_tok_hash: Option<u64> = None;
    for &(pack, _) in inputs {
        if pack.num_facts() > 0 {
            let h = pack.header().tokenizer_hash;
            match non_empty_tok_hash {
                None => non_empty_tok_hash = Some(h),
                Some(prev) if prev != h => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "cannot merge .bpack shards compiled with different tokenizers",
                    ));
                }
                _ => {}
            }
        }
    }
    let tokenizer_hash = non_empty_tok_hash.unwrap_or_else(|| inputs[0].0.header().tokenizer_hash);

    // 1. Build unified FacetTable & per-shard O(1) `(new_source_pack_id, new_facet_mask)` lookup.
    // Explicit `opts.pack_facets` bits are honored; auto-assigned packs receive deterministic
    // non-colliding `(idx % 64)` bits across the merged sorted pack list rather than reusing
    // each shard's local `bit = 0`.
    let mut pack_to_bit: HashMap<String, u8> = opts.pack_facets.clone();
    let mut all_pack_names: Vec<String> = opts.pack_facets.keys().cloned().collect();
    for &(pack, _) in inputs {
        for &(_bit, ref name) in pack.facet_names() {
            all_pack_names.push(name.clone());
        }
    }
    all_pack_names.sort();
    all_pack_names.dedup();

    let mut used_bits: u64 = 0;
    for &b in pack_to_bit.values() {
        used_bits |= 1u64 << (b & 63);
    }
    let mut next_free_bit = 0usize;

    let mut pack_to_new_id: HashMap<String, u32> = HashMap::with_capacity(all_pack_names.len());
    let mut facet_table_entries: Vec<(u8, String)> = Vec::with_capacity(all_pack_names.len());
    for (idx, name) in all_pack_names.iter().enumerate() {
        let bit = if let Some(&explicit) = pack_to_bit.get(name) {
            explicit
        } else {
            let mut assigned = (next_free_bit % 64) as u8;
            if used_bits != u64::MAX {
                for _ in 0..64 {
                    let cand = (next_free_bit % 64) as u8;
                    next_free_bit += 1;
                    if (used_bits & (1u64 << cand)) == 0 {
                        assigned = cand;
                        used_bits |= 1u64 << cand;
                        break;
                    }
                }
            } else {
                next_free_bit += 1;
            }
            pack_to_bit.insert(name.clone(), assigned);
            assigned
        };
        pack_to_new_id.insert(name.clone(), idx as u32);
        facet_table_entries.push((bit, name.clone()));
    }

    let mut shard_pack_lookup: Vec<Vec<(u32, u64)>> = Vec::with_capacity(inputs.len());
    for &(pack, _) in inputs {
        let mut table = Vec::with_capacity(pack.facet_names().len());
        for &(_old_bit, ref name) in pack.facet_names() {
            let nid = *pack_to_new_id.get(name).unwrap_or(&0);
            let nbit = *pack_to_bit.get(name).unwrap_or(&0);
            table.push((nid, 1u64 << (nbit & 63)));
        }
        shard_pack_lookup.push(table);
    }

    // 2. Determine `use_u24` in O(K) when all shards already use u24; scan only non-u24 shards.
    let mut use_u24 = true;
    let mut tok_scratch: Vec<TokenId> = Vec::new();
    for &(pack, tomb) in inputs {
        if pack.num_facts() == 0 || pack.is_u24_arena() {
            continue;
        }
        for d in 0..pack.num_facts() {
            if tomb.is_some_and(|t| t.is_dead(d)) {
                continue;
            }
            pack.fact_tokens_into(d, &mut tok_scratch);
            if tok_scratch.iter().any(|&t| t > U24_MAX) {
                use_u24 = false;
                break;
            }
        }
        if !use_u24 {
            break;
        }
    }

    // 3. Pass 1: K-way merge over sorted `FactMeta` streams (0 BPE decodes on .bpack v2 shards).
    // Include tombstoned/superseded entries in the heap so a newer shard's tombstone or
    // supersession properly shadows older shards with the same `fact_id_hash`.
    let mut remap: Vec<Vec<u32>> = inputs
        .iter()
        .map(|(p, _)| vec![u32::MAX; p.num_facts() as usize])
        .collect();
    let mut heap: BinaryHeap<FactMergeHead> = BinaryHeap::with_capacity(inputs.len());
    for (s, &(pack, tomb)) in inputs.iter().enumerate() {
        if let Some((d, meta, is_live)) = next_shard_fact(pack, tomb, 0) {
            heap.push(FactMergeHead {
                fact_id_hash: meta.fact_id_hash,
                shard_idx: s,
                dense_id: d,
                meta,
                is_live,
            });
        }
    }

    let mut string_pool: Vec<u8> = Vec::new();
    let mut token_arena: Vec<u8> = Vec::new();
    let mut fact_metas: Vec<u8> = Vec::new();
    let mut span_scope_bytes: Vec<u8> = Vec::new();
    let mut bitemporal_epoch_bytes: Vec<u8> = Vec::new();
    let mut ext_span_lens: Vec<(u32, u64)> = Vec::new();
    let mut fact_kind_weights: Vec<f32> = Vec::new();
    let mut alias_offsets: Vec<u64> = Vec::new();
    let mut alias_payload: Vec<u8> = Vec::new();
    let mut v1_kata_phon: HashMap<String, Vec<u32>> = HashMap::new();
    let mut v1_ascii_phon: HashMap<String, Vec<u32>> = HashMap::new();
    let mut phonetic_complete = true;

    let mut token_word_offset: u64 = 0;
    let mut next_new_dense: u32 = 0;

    while let Some(winner) = heap.pop() {
        if let Some((nd, nmeta, nlive)) =
            next_shard_fact(inputs[winner.shard_idx].0, inputs[winner.shard_idx].1, winner.dense_id + 1)
        {
            heap.push(FactMergeHead {
                fact_id_hash: nmeta.fact_id_hash,
                shard_idx: winner.shard_idx,
                dense_id: nd,
                meta: nmeta,
                is_live: nlive,
            });
        }
        // Discard older shard duplicates with the exact same `fact_id_hash`.
        while let Some(dup) = heap.peek().copied() {
            if dup.fact_id_hash != winner.fact_id_hash {
                break;
            }
            heap.pop();
            if let Some((nd, nmeta, nlive)) =
                next_shard_fact(inputs[dup.shard_idx].0, inputs[dup.shard_idx].1, dup.dense_id + 1)
            {
                heap.push(FactMergeHead {
                    fact_id_hash: nmeta.fact_id_hash,
                    shard_idx: dup.shard_idx,
                    dense_id: nd,
                    meta: nmeta,
                    is_live: nlive,
                });
            }
        }
        // If the newest version of this `fact_id_hash` is tombstoned or superseded, drop it
        // (and all shadowed older copies already popped above).
        if !winner.is_live {
            continue;
        }

        let new_dense_id = next_new_dense;
        next_new_dense = next_new_dense.checked_add(1).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "merged fact count exceeds u32::MAX")
        })?;
        remap[winner.shard_idx][winner.dense_id as usize] = new_dense_id;

        let src_pack = inputs[winner.shard_idx].0;
        let wm = winner.meta;
        fact_kind_weights.push(kind_weight(wm.kind()) as f32);

        // Stream-copy 16B TAG_SPAN_SCOPE record (or safe 16B zero default for legacy v1/v2 shards).
        match src_pack.raw_span_scope_record_bytes(winner.dense_id) {
            Some(rec_bytes) => span_scope_bytes.extend_from_slice(rec_bytes),
            None => span_scope_bytes.extend_from_slice(&[0u8; SPAN_SCOPE_RECORD_BYTES]),
        }

        // Stream-remap 8B TAG_BITEMPORAL_EPOCH record (filling `[0, u32::MAX)` default for legacy
        // shards without Tag 22 when merging mixed shards).
        if any_bitemporal_epoch {
            let win = match shard_epoch_views[winner.shard_idx] {
                Some(ref view) => view.dense_window_8b(winner.dense_id).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "missing TAG_BITEMPORAL_EPOCH row for shard {} dense_id {}",
                            winner.shard_idx, winner.dense_id
                        ),
                    )
                })?,
                None => BitemporalEpochWindow::default(),
            };
            bitemporal_epoch_bytes.extend_from_slice(&win.valid_from.to_le_bytes());
            bitemporal_epoch_bytes.extend_from_slice(&win.invalid_at.to_le_bytes());
        }

        // Direct binary copy of TokenArena slice (zero BPE decode).
        let block_off64 = token_word_offset.min(U48_MAX);
        let count = wm.block_len as usize;
        let mut written_tokens = 0u64;
        if count > 0 {
            let src_arena = src_pack.raw_token_arena_slice();
            let src_off = usize::try_from(wm.block_offset()).unwrap_or(usize::MAX);
            if src_pack.is_u24_arena() && use_u24 {
                let b_start = src_off.checked_mul(3);
                let b_end = b_start.and_then(|bs| count.checked_mul(3).and_then(|n| bs.checked_add(n)));
                if let (Some(bs), Some(be)) = (b_start, b_end) {
                    if be <= src_arena.len() {
                        token_arena.extend_from_slice(&src_arena[bs..be]);
                        written_tokens = count as u64;
                    } else {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "corrupted u24 TokenArena slice in input .bpack",
                        ));
                    }
                } else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "u24 TokenArena offset overflow in input .bpack",
                    ));
                }
            } else if !src_pack.is_u24_arena() && !use_u24 {
                let b_start = src_off.checked_mul(4);
                let b_end = b_start.and_then(|bs| count.checked_mul(4).and_then(|n| bs.checked_add(n)));
                if let (Some(bs), Some(be)) = (b_start, b_end) {
                    if be <= src_arena.len() {
                        token_arena.extend_from_slice(&src_arena[bs..be]);
                        written_tokens = count as u64;
                    } else {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "corrupted u32 TokenArena slice in input .bpack",
                        ));
                    }
                } else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "u32 TokenArena offset overflow in input .bpack",
                    ));
                }
            } else {
                src_pack.fact_tokens_into(winner.dense_id, &mut tok_scratch);
                written_tokens = tok_scratch.len() as u64;
                if use_u24 {
                    for &tok in &tok_scratch {
                        let le = tok.to_le_bytes();
                        token_arena.push(le[0]);
                        token_arena.push(le[1]);
                        token_arena.push(le[2]);
                    }
                } else {
                    for &tok in &tok_scratch {
                        token_arena.extend_from_slice(&tok.to_le_bytes());
                    }
                }
            }
        }
        token_word_offset = token_word_offset.saturating_add(written_tokens);

        // Direct binary copy of StringPool title bytes.
        let raw_title = src_pack.raw_title_bytes(&wm);
        let (title_off, title_len) = if !raw_title.is_empty() {
            let off = string_pool.len().min(u32::MAX as usize) as u32;
            let len = raw_title.len().min(u16::MAX as usize);
            string_pool.extend_from_slice(&raw_title[..len]);
            (off, len as u16)
        } else {
            (0, 0)
        };

        // Direct binary copy of AliasCsr raw token sequence slice.
        alias_offsets.push(alias_payload.len() as u64);
        let raw_aliases = src_pack.raw_alias_payload_slice(winner.dense_id);
        if !raw_aliases.is_empty() {
            alias_payload.extend_from_slice(raw_aliases);
        }

        // Remap source_pack_id & facet_mask.
        let (new_source_pack_id, new_facet_mask) = shard_pack_lookup[winner.shard_idx]
            .get(wm.source_pack_id as usize)
            .copied()
            .unwrap_or((0, wm.facet_mask));

        // Preserve 40-bit content Bloom directly on v2 shards; upgrade v1 shards cleanly
        // (including entity/predicate alias token sequences so Bloom stays zero-false-negative).
        let needs_phonetic = !src_pack.has_phonetic_index();
        let content_bloom40 = if src_pack.has_content_bloom() {
            if needs_phonetic {
                if let Some(dec) = v1_decode_fn {
                    src_pack.fact_tokens_into(winner.dense_id, &mut tok_scratch);
                    if !tok_scratch.is_empty() {
                        let decoded = dec(&tok_scratch);
                        for pt in crate::reasoning::extract_phonetic_tokens(&decoded) {
                            if pt.is_katakana {
                                v1_kata_phon.entry(pt.skeleton).or_default().push(new_dense_id);
                            } else {
                                v1_ascii_phon.entry(pt.skeleton).or_default().push(new_dense_id);
                            }
                        }
                    }
                } else {
                    phonetic_complete = false;
                }
            }
            wm.content_bloom40()
        } else if let Some(dec) = v1_decode_fn {
            src_pack.fact_tokens_into(winner.dense_id, &mut tok_scratch);
            let mut bloom = if tok_scratch.is_empty() {
                0
            } else {
                let decoded = dec(&tok_scratch);
                if needs_phonetic {
                    for pt in crate::reasoning::extract_phonetic_tokens(&decoded) {
                        if pt.is_katakana {
                            v1_kata_phon.entry(pt.skeleton).or_default().push(new_dense_id);
                        } else {
                            v1_ascii_phon.entry(pt.skeleton).or_default().push(new_dense_id);
                        }
                    }
                }
                crate::reasoning::compute_fact_content_bloom40(&decoded)
            };
            for (_, seq) in src_pack.fact_alias_token_seqs(winner.dense_id) {
                if !seq.is_empty() {
                    let alias_txt = dec(&seq);
                    bloom |= crate::reasoning::compute_fact_content_bloom40(&alias_txt);
                }
            }
            bloom
        } else {
            if needs_phonetic {
                phonetic_complete = false;
            }
            (1u64 << 40) - 1
        };

        let span_len24 = if (wm.kind_flags & FLAG_SPAN_LEN_OVERFLOW) != 0 {
            if let Some(full_len) = src_pack.ext_span_len(winner.dense_id) {
                ext_span_lens.push((new_dense_id, full_len));
            }
            0u64
        } else {
            (wm.span_len() as u64).min(U24_MAX as u64)
        };
        let new_meta = FactMetaV2 {
            fact_id_hash: wm.fact_id_hash,
            facet_mask: new_facet_mask,
            block_off_lo: (block_off64 & 0xffff_ffff) as u32,
            block_off_hi: ((block_off64 >> 32) & 0xffff) as u16,
            block_len: written_tokens.min(u16::MAX as u64) as u16,
            kind_flags: wm.kind_flags & !FLAG_SUPERSEDED,
            title_len,
            source_pack_id: new_source_pack_id,
            valid_from: wm.valid_from,
            valid_to: wm.valid_to,
            recorded_at: wm.recorded_at,
            title_off,
            span_start: wm.span_start,
            content_bloom_and_span_len: (content_bloom40 << 24) | span_len24,
        };
        encode_fact_meta_v2(&new_meta, &mut fact_metas);
    }

    if use_u24 && !token_arena.is_empty() {
        token_arena.push(0);
    }

    alias_offsets.push(alias_payload.len() as u64);
    let alias_u64 = alias_payload.len() > (u32::MAX as usize);
    let mut alias_csr = Vec::with_capacity(
        alias_offsets.len() * if alias_u64 { 8 } else { 4 } + alias_payload.len(),
    );
    if alias_u64 {
        for off in alias_offsets {
            alias_csr.extend_from_slice(&off.to_le_bytes());
        }
    } else {
        for off in alias_offsets {
            alias_csr.extend_from_slice(&(off as u32).to_le_bytes());
        }
    }
    alias_csr.extend_from_slice(&alias_payload);

    // 4. Pass 2: K-way streaming dictionary & postings merge across Token, Word, and Entity channels.
    let new_num_facts = next_new_dense;
    let new_doc_count = new_num_facts as u64;

    // Resolve opaque Infinite Context sections (Tags 21, 23, 24):
    // - Single-owner lossless identity compaction (0 deleted/remapped facts, unchanged arena width)
    //   preserves the verified framed sections verbatim.
    // - Multi-shard merge or tombstone/supersession deletion fails closed with `Unsupported`
    //   (before touching any output file) unless `DropOpaqueWhenRemapped` was explicitly opted into.
    let mut preserved_opaque: [Option<Vec<u8>>; 4] = [None, None, None, None];
    if !opaque_owners.is_empty() {
        let first_owner = opaque_owners[0].0;
        let single_owner = opaque_owners.iter().all(|&(s, _, _)| s == first_owner);
        let owner_pack = inputs[first_owner].0;
        let identity_facts = single_owner
            && new_num_facts == owner_pack.num_facts()
            && owner_pack.is_u24_arena() == use_u24
            && remap[first_owner]
                .iter()
                .enumerate()
                .all(|(old_d, &new_d)| new_d as usize == old_d);

        if identity_facts {
            for &(_s, tag, view) in &opaque_owners {
                if let Some(slot) = crate::bpack_infinite_wire::slot_for_tag(tag) {
                    preserved_opaque[slot] = Some(view.raw_section().to_vec());
                }
            }
        } else if opaque_policy == OpaqueExtensionMergePolicy::FailClosed {
            let desc: Vec<String> = opaque_owners
                .iter()
                .map(|&(s, tag, _)| {
                    let name = crate::bpack_infinite_wire::infinite_section_tag_name(tag)
                        .unwrap_or("INFINITE_EXT");
                    format!("shard#{s}:{name}(tag={tag})")
                })
                .collect();
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "cannot losslessly binary-merge opaque Infinite Context extension section(s) [{}] across remapped or deleted dense_ids without re-indexing; rebuild extension sections or explicitly opt into OpaqueExtensionMergePolicy::DropOpaqueWhenRemapped",
                    desc.join(", ")
                ),
            ));
        }
    }

    let (tok_dict, tok_post, _) = merge_posting_channel_streaming(
        inputs,
        &remap,
        TAG_TOKEN_DICT,
        TAG_TOKEN_POSTINGS,
        new_doc_count,
        &fact_kind_weights,
    );
    let (word_dict, word_post, _) = merge_posting_channel_streaming(
        inputs,
        &remap,
        TAG_WORD_DICT,
        TAG_WORD_POSTINGS,
        new_doc_count,
        &fact_kind_weights,
    );
    let (ent_dict, ent_post, num_entities) = merge_posting_channel_streaming(
        inputs,
        &remap,
        TAG_ENTITY_DICT,
        TAG_ENTITY_POSTINGS,
        new_doc_count,
        &fact_kind_weights,
    );

    // 5. Pass 3: Remap RelationCsr and PhoneticIndex without BPE decoding on v2 shards.
    let mut rel_edges: Vec<CompactRelationEdge> = Vec::new();
    for (s, &(pack, _)) in inputs.iter().enumerate() {
        let sec = pack.section_slice(TAG_RELATION_CSR);
        let n = sec.len() / 24;
        for idx in 0..n {
            let off = idx * 24;
            let old_d = read_u32_le(sec, off + 16);
            if let Some(&new_d) = remap[s].get(old_d as usize) {
                if new_d != u32::MAX {
                    rel_edges.push(CompactRelationEdge {
                        src_entity_hash: read_u64_le(sec, off),
                        dst_entity_hash: read_u64_le(sec, off + 8),
                        fact_dense_id: new_d,
                        rel_kind: sec[off + 20],
                        direction: sec[off + 21],
                        edge_flags: read_u16_le(sec, off + 22),
                    });
                }
            }
        }
    }
    rel_edges.sort_unstable_by_key(|e| {
        (
            e.src_entity_hash,
            e.direction,
            e.fact_dense_id,
            e.dst_entity_hash,
            e.rel_kind,
            e.edge_flags,
        )
    });
    rel_edges.dedup();
    let mut rel_csr = Vec::with_capacity(rel_edges.len() * 24);
    for e in &rel_edges {
        rel_csr.extend_from_slice(&e.src_entity_hash.to_le_bytes());
        rel_csr.extend_from_slice(&e.dst_entity_hash.to_le_bytes());
        rel_csr.extend_from_slice(&e.fact_dense_id.to_le_bytes());
        rel_csr.push(e.rel_kind);
        rel_csr.push(e.direction);
        rel_csr.extend_from_slice(&e.edge_flags.to_le_bytes());
    }

    let phonetic_sec = if phonetic_complete {
        let mut kata_phon_map = v1_kata_phon;
        let mut ascii_phon_map = v1_ascii_phon;
        for (s, &(pack, _)) in inputs.iter().enumerate() {
            if !pack.has_phonetic_index() {
                continue;
            }
            let sec = pack.section_slice(TAG_PHONETIC_INDEX);
            if sec.len() < 16 {
                continue;
            }
            let Ok(kata_len) = usize::try_from(read_u64_le(sec, 0)) else {
                continue;
            };
            let Ok(ascii_len) = usize::try_from(read_u64_le(sec, 8)) else {
                continue;
            };
            let Some(kata_end) = 16usize.checked_add(kata_len) else {
                continue;
            };
            let Some(ascii_end) = kata_end.checked_add(ascii_len) else {
                continue;
            };
            if ascii_end > sec.len() {
                continue;
            }
            if let Some(ksub) = ParsedPhoneticSub::parse(&sec[16..kata_end]) {
                remap_phonetic_subtable_into(&ksub, &remap[s], &mut kata_phon_map);
            }
            if let Some(asub) = ParsedPhoneticSub::parse(&sec[kata_end..ascii_end]) {
                remap_phonetic_subtable_into(&asub, &remap[s], &mut ascii_phon_map);
            }
        }
        for list in kata_phon_map.values_mut() {
            list.sort_unstable();
            list.dedup();
        }
        for list in ascii_phon_map.values_mut() {
            list.sort_unstable();
            list.dedup();
        }
        let sec = encode_phonetic_section(&kata_phon_map, &ascii_phon_map);
        Some((sec, kata_phon_map, ascii_phon_map))
    } else {
        None
    };
    let merged_tok_keys = (0..(tok_dict.len() / 40)).map(|i| read_u64_le(&tok_dict, i * 40));
    let shard_bloom = match &phonetic_sec {
        Some((_, kata_phon_map, ascii_phon_map)) => build_shard_bloom_from_maps(
            merged_tok_keys,
            kata_phon_map.keys(),
            ascii_phon_map.keys(),
        ),
        None => build_shard_bloom_from_maps(
            merged_tok_keys,
            std::iter::empty::<&String>(),
            std::iter::empty::<&String>(),
        ),
    };

    // 6. Facet table & final `.bpack` v2 assembly.
    let mut facet_table = Vec::new();
    facet_table.extend_from_slice(&(facet_table_entries.len() as u32).to_le_bytes());
    for (bit, name) in &facet_table_entries {
        let nb = truncate_utf8_bytes(name, u16::MAX as usize);
        facet_table.push(*bit);
        facet_table.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        facet_table.extend_from_slice(nb);
    }

    let mut sections_data: Vec<(u32, Vec<u8>)> = vec![
        (TAG_FACT_META, fact_metas),
        (TAG_TOKEN_ARENA, token_arena),
        (TAG_TOKEN_DICT, tok_dict),
        (TAG_TOKEN_POSTINGS, tok_post),
        (TAG_WORD_DICT, word_dict),
        (TAG_WORD_POSTINGS, word_post),
        (TAG_ENTITY_DICT, ent_dict),
        (TAG_ENTITY_POSTINGS, ent_post),
        (TAG_ALIAS_CSR, alias_csr),
        (TAG_RELATION_CSR, rel_csr),
        (TAG_STRING_POOL, string_pool),
        (TAG_FACET_TABLE, facet_table),
    ];
    if let Some((sec, _, _)) = phonetic_sec {
        sections_data.push((TAG_PHONETIC_INDEX, sec));
    }
    sections_data.push((TAG_SHARD_BLOOM, shard_bloom));
    sections_data.push((TAG_SPAN_SCOPE, span_scope_bytes));
    if !ext_span_lens.is_empty() {
        sections_data.push((TAG_EXT_SPAN_LEN, encode_ext_span_len_section(&ext_span_lens)));
    }
    if let Some(sec21) = preserved_opaque[0].take() {
        sections_data.push((TAG_SUMMARY_DAG, sec21));
    }
    if any_bitemporal_epoch {
        let framed_epoch = encode_infinite_section(
            TAG_BITEMPORAL_EPOCH,
            merged_epoch_flags,
            new_num_facts,
            &bitemporal_epoch_bytes,
        )?;
        sections_data.push((TAG_BITEMPORAL_EPOCH, framed_epoch));
    }
    if let Some(sec23) = preserved_opaque[2].take() {
        sections_data.push((TAG_POLAR_QJL_INDEX, sec23));
    }
    if let Some(sec24) = preserved_opaque[3].take() {
        sections_data.push((TAG_SUFFIX_AUTOMATON, sec24));
    }

    let num_sections = sections_data.len() as u32;
    let dir_end = 64 + sections_data.len() * 24;
    let mut out = vec![0u8; dir_end];
    pad_to_align(&mut out, SECTION_ALIGN);

    let mut dir_entries: Vec<SectionEntry> = Vec::with_capacity(sections_data.len());
    for (tag, data) in sections_data {
        pad_to_align(&mut out, SECTION_ALIGN);
        let offset = out.len() as u64;
        let length = data.len() as u64;
        out.extend_from_slice(&data);
        dir_entries.push(SectionEntry {
            tag,
            reserved: 0,
            offset,
            length,
        });
    }

    for (i, entry) in dir_entries.iter().enumerate() {
        let base = 64 + i * 24;
        out[base..base + 4].copy_from_slice(&entry.tag.to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&entry.reserved.to_le_bytes());
        out[base + 8..base + 16].copy_from_slice(&entry.offset.to_le_bytes());
        out[base + 16..base + 24].copy_from_slice(&entry.length.to_le_bytes());
    }

    let mut hdr_flags = BPACK_FLAG_SEPARATED_SKIP | BPACK_FLAG_HEADER_CRC_O1;
    if use_u24 {
        hdr_flags |= BPACK_FLAG_ARENA_U24;
    }
    if alias_u64 {
        hdr_flags |= BPACK_FLAG_ALIAS_U64;
    }

    let mut header = BpackHeader {
        magic: BPACK_MAGIC,
        version: BPACK_VERSION,
        flags: hdr_flags,
        tokenizer_hash,
        num_facts: new_num_facts,
        num_entities,
        num_sections,
        reserved: 0,
        doc_count: new_doc_count,
        checksum: 0,
        pad: 0,
    };
    write_header(&header, &mut out[0..64]);
    header.checksum = compute_v2_header_checksum(&out, dir_end);
    header.pad = compute_v2_payload_checksum(&out, dir_end);
    write_header(&header, &mut out[0..64]);
    Ok(out)
}

/// Zero-retokenize K-way binary merge of `inputs` (ordered oldest `0` to newest `K - 1`,
/// so newer shards win on `FactId` collisions) into `.bpack` v2 bytes without requiring a `Tokenizer`.
pub fn merge_bpacks_to_bytes(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    opts: &BuildOptions,
) -> io::Result<Vec<u8>> {
    merge_bpacks_core(inputs, None, opts, OpaqueExtensionMergePolicy::FailClosed)
}

/// Zero-retokenize K-way binary merge of `inputs` with explicit [`OpaqueExtensionMergePolicy`].
pub fn merge_bpacks_to_bytes_with_policy<T: Tokenizer>(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    tokenizer: Option<&T>,
    opts: &BuildOptions,
    opaque_policy: OpaqueExtensionMergePolicy,
) -> io::Result<Vec<u8>> {
    match tokenizer {
        Some(tok) => {
            let dec = |toks: &[TokenId]| tok.decode(toks);
            merge_bpacks_core(inputs, Some(&dec), opts, opaque_policy)
        }
        None => merge_bpacks_core(inputs, None, opts, opaque_policy),
    }
}

/// Zero-retokenize K-way binary merge of `inputs` written atomically to `out_path` with explicit
/// [`OpaqueExtensionMergePolicy`].
pub fn merge_bpacks_with_policy<T: Tokenizer>(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    out_path: &Path,
    tokenizer: Option<&T>,
    opts: &BuildOptions,
    opaque_policy: OpaqueExtensionMergePolicy,
) -> io::Result<usize> {
    let bytes = merge_bpacks_to_bytes_with_policy(inputs, tokenizer, opts, opaque_policy)?;
    write_atomic_bytes(out_path, &bytes)?;
    Ok(bytes.len())
}

/// Zero-retokenize K-way binary merge of `inputs` written atomically to `out_path` (no `Tokenizer` required).
pub fn merge_bpacks(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    out_path: &Path,
    opts: &BuildOptions,
) -> io::Result<usize> {
    let bytes = merge_bpacks_core(inputs, None, opts, OpaqueExtensionMergePolicy::FailClosed)?;
    write_atomic_bytes(out_path, &bytes)?;
    Ok(bytes.len())
}

/// Zero-retokenize K-way binary merge into `.bpack` v2 bytes. `.bpack` v2 shards incur zero
/// `tokenizer.decode` calls; optional `tokenizer` is used strictly to upgrade legacy `.bpack` v1
/// shards with exact 40-bit content Bloom masks and phonetic postings.
pub fn merge_bpacks_to_bytes_with_tokenizer<T: Tokenizer>(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    tokenizer: Option<&T>,
    opts: &BuildOptions,
) -> io::Result<Vec<u8>> {
    merge_bpacks_to_bytes_with_policy(
        inputs,
        tokenizer,
        opts,
        OpaqueExtensionMergePolicy::FailClosed,
    )
}

/// Zero-retokenize K-way binary merge written atomically to `out_path` (`.bpack` v2 shards incur
/// zero `tokenizer.decode` calls).
pub fn merge_bpacks_with_tokenizer<T: Tokenizer>(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    out_path: &Path,
    tokenizer: Option<&T>,
    opts: &BuildOptions,
) -> io::Result<usize> {
    let bytes = merge_bpacks_to_bytes_with_tokenizer(inputs, tokenizer, opts)?;
    write_atomic_bytes(out_path, &bytes)?;
    Ok(bytes.len())
}

// ============================================================================
// Phase 3: Shared-Theta Multi-Shard Block-Max WAND, Shard Bloom Pruning &
//          Size-Capped Partitioned Binary Merge
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct MultiHeapHit {
    shard_idx: usize,
    dense_id: u32,
    fact_id: FactId,
    score: f64,
}

impl MultiHeapHit {
    fn better_than(&self, other: &Self) -> bool {
        match self
            .score
            .partial_cmp(&other.score)
            .unwrap_or(std::cmp::Ordering::Equal)
        {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Equal => self.fact_id < other.fact_id,
        }
    }
}

impl PartialEq for MultiHeapHit {
    fn eq(&self, other: &Self) -> bool {
        self.fact_id == other.fact_id && self.score.to_bits() == other.score.to_bits()
    }
}
impl Eq for MultiHeapHit {}

impl PartialOrd for MultiHeapHit {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MultiHeapHit {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .score
            .partial_cmp(&self.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| self.fact_id.cmp(&other.fact_id))
    }
}

/// Exact Top-K retrieval across multiple `.bpack` shards (`shards[0]` = oldest .. `shards[S - 1]` = newest)
/// combining:
/// 1. **Per-Shard 64-Kbit Bloom Pruning** (skipping cold shards in $O(|Q|)$ without dictionary `mmap` reads),
/// 2. **Exact Unified Global IDF** (`global_doc_count` & summed `global_df`), and
/// 3. **Shared-Theta Block-Max WAND** (carrying one monotonic Top-$K$ threshold `theta` from newest to oldest shards,
///    skipping whole shards whose total upper bound `<= theta` and skipping blocks in $O(\log \Delta B)$).
pub fn search_multi_shard_block_max_wand(
    shards: &[(&Bpack, Option<&Tombstone>)],
    query_tokens: &[TokenId],
    facet_filter: Option<u64>,
    top_k: usize,
) -> (Vec<MultiShardHit>, MultiShardSearchStats) {
    let mut mstats = MultiShardSearchStats::default();
    if top_k == 0 || query_tokens.is_empty() || shards.is_empty() {
        return (Vec::new(), mstats);
    }

    if shards.len() == 1 {
        let (pack, tomb) = shards[0];
        if !pack.bloom_might_match_tokens(query_tokens) {
            if pack.num_facts() > 0 {
                mstats.shards_bloom_pruned = 1;
            }
            return (Vec::new(), mstats);
        }
        let (hits, st) = pack.search_block_max_wand(query_tokens, facet_filter, tomb, top_k);
        mstats.stats = st;
        if pack.num_facts() > 0 {
            mstats.shards_evaluated = 1;
        }
        let out = hits
            .into_iter()
            .map(|h| MultiShardHit {
                shard_idx: 0,
                dense_id: h.dense_id,
                fact_id: h.fact_id,
                score: h.score,
            })
            .collect();
        return (out, mstats);
    }

    let mut uniq: Vec<TokenId> = query_tokens.to_vec();
    uniq.sort_unstable();
    uniq.dedup();

    let mut global_doc_count: u64 = 0;
    let mut shard_live_docs: Vec<u64> = Vec::with_capacity(shards.len());
    for &(pack, tomb) in shards {
        let dead = tomb.map_or(0u64, |t| t.dead_count() as u64);
        let live = if pack.num_facts() == 0 || dead >= pack.num_facts() as u64 {
            0
        } else {
            pack.doc_count().saturating_sub(dead)
        };
        shard_live_docs.push(live);
        global_doc_count = global_doc_count.saturating_add(live);
    }
    global_doc_count = global_doc_count.max(1);

    let mut global_df = vec![0u64; uniq.len()];
    let mut shard_entries: Vec<Vec<(usize, PostingDictEntryV2)>> =
        Vec::with_capacity(shards.len());

    for (s_idx, &(pack, _)) in shards.iter().enumerate() {
        let live = shard_live_docs[s_idx];
        if pack.num_facts() == 0 || live == 0 {
            shard_entries.push(Vec::new());
            continue;
        }
        let mut matched_terms = Vec::new();
        for (q_idx, &tok) in uniq.iter().enumerate() {
            if !pack.bloom_contains_token(tok) {
                continue;
            }
            if let Some(entry) = pack.lookup_dict(TAG_TOKEN_DICT, tok as u64) {
                if entry.df > 0 && entry.num_blocks > 0 {
                    // Cap each shard's df contribution by its live document count so
                    // tombstoned shards cannot inflate global_df past global_doc_count.
                    let df_contrib = (entry.df as u64).min(live);
                    global_df[q_idx] = global_df[q_idx].saturating_add(df_contrib);
                    matched_terms.push((q_idx, entry));
                }
            }
        }
        if matched_terms.is_empty() {
            mstats.shards_bloom_pruned += 1;
        }
        shard_entries.push(matched_terms);
    }

    let mut global_surprisal = vec![0.0f64; uniq.len()];
    for (q_idx, &gdf) in global_df.iter().enumerate() {
        if gdf > 0 {
            let n_eff = global_doc_count.max(gdf);
            global_surprisal[q_idx] = ((n_eff as f64) / (gdf as f64)).log2();
        }
    }

    let mut heap: BinaryHeap<MultiHeapHit> =
        BinaryHeap::with_capacity(top_k.min(global_doc_count as usize).saturating_add(1));
    let mut theta: f64 = 0.0;
    let mut seen_fact_ids: std::collections::HashSet<FactId> = std::collections::HashSet::new();

    // Evaluate from newest shard (S - 1) down to oldest shard (0) so newer L1 shards
    // win on FactId overlap and raise `theta` early before entering large L2 base shards.
    for s_idx in (0..shards.len()).rev() {
        let terms = &shard_entries[s_idx];
        if terms.is_empty() {
            continue;
        }
        let (pack, tombstone) = shards[s_idx];
        let post_sec = pack.section_slice(TAG_TOKEN_POSTINGS);
        let separated_skip = pack.has_separated_skip();
        let shard_doc_n = pack.doc_count().max(1) as f64;

        let mut cursors: Vec<BlockCursor<'_>> = Vec::with_capacity(terms.len());
        let mut shard_ub_sum = 0.0f64;

        for &(q_idx, ref entry) in terms {
            let Some(start) = usize::try_from(entry.offset).ok() else {
                continue;
            };
            let Some(blen) = usize::try_from(entry.byte_len).ok() else {
                continue;
            };
            let Some(end) = start.checked_add(blen) else {
                continue;
            };
            if end > post_sec.len() {
                continue;
            }
            let g_surp = global_surprisal[q_idx];
            let local_surp = (shard_doc_n / (entry.df.max(1) as f64)).log2() as f32;
            let (scale, zero_ub) = if local_surp > 1e-6 {
                ((g_surp as f32) / local_surp, 0.0f32)
            } else {
                (1.0f32, (g_surp as f32) * MAX_KIND_WEIGHT_F32)
            };
            let c = BlockCursor::new_scaled(
                &post_sec[start..end],
                entry.num_blocks as usize,
                entry.df as usize,
                entry.max_score(),
                g_surp,
                scale,
                zero_ub,
                separated_skip,
            );
            if c.has_doc() {
                shard_ub_sum += c.global_max as f64;
                cursors.push(c);
            }
        }

        if cursors.is_empty() {
            continue;
        }
        if heap.len() >= top_k && shard_ub_sum + wand_score_eps(theta) < theta {
            mstats.shards_theta_pruned += 1;
            continue;
        }
        mstats.shards_evaluated += 1;

        loop {
            cursors.retain(|c| c.has_doc());
            if cursors.is_empty() {
                break;
            }
            cursors.sort_unstable_by_key(|c| c.cur_doc());

            let eps = wand_score_eps(theta);
            let mut ub_sum = 0.0f64;
            let mut pivot_idx = None;
            for (i, c) in cursors.iter().enumerate() {
                ub_sum += c.global_max as f64;
                if heap.len() < top_k || (ub_sum > 0.0 && ub_sum + eps >= theta) {
                    pivot_idx = Some(i);
                    break;
                }
            }
            let Some(p_idx) = pivot_idx else {
                break;
            };
            let pivot_doc = cursors[p_idx].cur_doc();

            let mut p_end = p_idx;
            while p_end + 1 < cursors.len() && cursors[p_end + 1].cur_doc() == pivot_doc {
                p_end += 1;
            }

            let mut bm_sum = 0.0f64;
            let mut min_block_end = u32::MAX;
            for c in &mut cursors[..=p_end] {
                if let Some((b_max, b_end)) = c.shallow_block_for(pivot_doc, &mut mstats.stats) {
                    bm_sum += b_max as f64;
                    if b_end < min_block_end {
                        min_block_end = b_end;
                    }
                }
            }

            if heap.len() >= top_k && bm_sum + eps < theta {
                let next_after_pivot = if p_end + 1 < cursors.len() {
                    cursors[p_end + 1].cur_doc()
                } else {
                    u32::MAX
                };
                let next_target = min_block_end
                    .saturating_add(1)
                    .min(next_after_pivot)
                    .max(pivot_doc.saturating_add(1));
                let mut best_c = 0usize;
                for i in 1..=p_end {
                    if cursors[i].global_max > cursors[best_c].global_max {
                        best_c = i;
                    }
                }
                if cursors[best_c].cur_doc() < next_target {
                    cursors[best_c].advance_to(next_target, &mut mstats.stats);
                } else {
                    cursors[best_c].advance_one(&mut mstats.stats);
                }
                continue;
            }

            if cursors[0].cur_doc() == pivot_doc {
                let mut base_score = 0.0f64;
                for c in &mut cursors[..=p_end] {
                    if c.cur_doc() == pivot_doc {
                        base_score += c.surprisal;
                        c.advance_one(&mut mstats.stats);
                    }
                }

                if let Some(meta) = pack.fact_meta_v2(pivot_doc) {
                    let fid = meta.fact_id_hash;
                    if seen_fact_ids.insert(fid) {
                        let dead = tombstone.is_some_and(|t| t.is_dead(pivot_doc));
                        let facet_ok = facet_filter
                            .is_none_or(|mask| (meta.facet_mask & mask) != 0);
                        if !dead
                            && !meta.is_superseded()
                            && facet_ok
                            && !is_shadowed_by_newer_shard(shards, s_idx, fid)
                        {
                            mstats.stats.docs_scored += 1;
                            let final_score = base_score * kind_weight(meta.kind());
                            let candidate = MultiHeapHit {
                                shard_idx: s_idx,
                                dense_id: pivot_doc,
                                fact_id: fid,
                                score: final_score,
                            };
                            if heap.len() < top_k {
                                heap.push(candidate);
                                if heap.len() == top_k {
                                    theta = heap.peek().unwrap().score;
                                }
                            } else if let Some(worst) = heap.peek() {
                                if candidate.better_than(worst) {
                                    heap.pop();
                                    heap.push(candidate);
                                    theta = heap.peek().unwrap().score;
                                }
                            }
                        }
                    }
                }
            } else {
                for c in &mut cursors[..p_idx] {
                    if c.cur_doc() < pivot_doc {
                        c.advance_to(pivot_doc, &mut mstats.stats);
                    }
                }
            }
        }
    }

    let mut results: Vec<MultiShardHit> = heap
        .into_iter()
        .map(|h| MultiShardHit {
            shard_idx: h.shard_idx,
            dense_id: h.dense_id,
            fact_id: h.fact_id,
            score: h.score,
        })
        .collect();
    results.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.fact_id.cmp(&b.fact_id))
    });
    (results, mstats)
}

#[inline]
fn is_shadowed_by_newer_shard(
    shards: &[(&Bpack, Option<&Tombstone>)],
    s_idx: usize,
    fact_id: FactId,
) -> bool {
    shards[s_idx + 1..]
        .iter()
        .any(|(newer, _)| newer.contains_fact_id(fact_id))
}

/// Multi-shard cross-script Katakana ↔ ASCII phonetic search with per-shard 64-Kbit Bloom pruning.
pub fn search_multi_shard_phonetic_cross_script(
    shards: &[(&Bpack, Option<&Tombstone>)],
    q_phon: &[PhoneticToken],
    facet_filter: Option<u64>,
    top_k: usize,
) -> Vec<MultiShardHit> {
    if q_phon.is_empty() || top_k == 0 || shards.is_empty() {
        return Vec::new();
    }
    let global_docs: u64 = shards
        .iter()
        .map(|(p, t)| {
            let dead = t.map_or(0u64, |tb| tb.dead_count() as u64);
            (p.num_facts() as u64).saturating_sub(dead)
        })
        .sum::<u64>()
        .max(2);
    let mut by_fid: HashMap<FactId, MultiShardHit> = HashMap::new();
    for s_idx in (0..shards.len()).rev() {
        let (pack, tomb) = shards[s_idx];
        if !pack.bloom_might_match_phonetics(q_phon) {
            continue;
        }
        for ph in pack.search_phonetic_cross_script_with_doc_count(
            q_phon,
            facet_filter,
            tomb,
            top_k,
            global_docs,
        ) {
            if by_fid.contains_key(&ph.fact_id)
                || is_shadowed_by_newer_shard(shards, s_idx, ph.fact_id)
            {
                continue;
            }
            by_fid.insert(
                ph.fact_id,
                MultiShardHit {
                    shard_idx: s_idx,
                    dense_id: ph.dense_id,
                    fact_id: ph.fact_id,
                    score: ph.score,
                },
            );
        }
    }
    let mut out: Vec<MultiShardHit> = by_fid.into_values().collect();
    out.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.fact_id.cmp(&b.fact_id))
    });
    out.truncate(top_k);
    out
}

/// Partitioned K-way zero-retokenize binary merge: when total surviving facts exceed
/// `max_facts_per_shard`, splits the merged output into multiple size-capped `.bpack` v2 partitions
/// (`<= max_facts_per_shard` each), lifting the single-file `u32` (`4.29B` fact) ceiling.
pub fn merge_bpacks_partitioned_with_tokenizer<T: Tokenizer>(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    max_facts_per_shard: u32,
    tokenizer: Option<&T>,
    opts: &BuildOptions,
) -> io::Result<Vec<Vec<u8>>> {
    let cap = max_facts_per_shard.max(1);
    let total_upper: u64 = inputs
        .iter()
        .map(|(p, t)| {
            let dead = t.map_or(0u64, |tb| tb.dead_count() as u64);
            (p.num_facts() as u64).saturating_sub(dead)
        })
        .sum();
    if total_upper <= cap as u64 {
        return Ok(vec![merge_bpacks_to_bytes_with_tokenizer(
            inputs, tokenizer, opts,
        )?]);
    }

    // Deduplicate surviving `(shard_idx, dense_id)` winners in `fact_id_hash` order,
    // then slice into `<= cap` partition tombstones and emit each partition via `merge_bpacks_to_bytes_with_tokenizer`.
    let mut heap: BinaryHeap<FactMergeHead> = BinaryHeap::with_capacity(inputs.len());
    for (s, &(pack, tomb)) in inputs.iter().enumerate() {
        if let Some((d, meta, is_live)) = next_shard_fact(pack, tomb, 0) {
            heap.push(FactMergeHead {
                fact_id_hash: meta.fact_id_hash,
                shard_idx: s,
                dense_id: d,
                meta,
                is_live,
            });
        }
    }
    let mut winners: Vec<(usize, u32)> = Vec::new();
    while let Some(w) = heap.pop() {
        if let Some((nd, nm, nlive)) =
            next_shard_fact(inputs[w.shard_idx].0, inputs[w.shard_idx].1, w.dense_id + 1)
        {
            heap.push(FactMergeHead {
                fact_id_hash: nm.fact_id_hash,
                shard_idx: w.shard_idx,
                dense_id: nd,
                meta: nm,
                is_live: nlive,
            });
        }
        while let Some(dup) = heap.peek().copied() {
            if dup.fact_id_hash != w.fact_id_hash {
                break;
            }
            heap.pop();
            if let Some((nd, nm, nlive)) = next_shard_fact(
                inputs[dup.shard_idx].0,
                inputs[dup.shard_idx].1,
                dup.dense_id + 1,
            ) {
                heap.push(FactMergeHead {
                    fact_id_hash: nm.fact_id_hash,
                    shard_idx: dup.shard_idx,
                    dense_id: nd,
                    meta: nm,
                    is_live: nlive,
                });
            }
        }
        if !w.is_live {
            continue;
        }
        winners.push((w.shard_idx, w.dense_id));
    }

    if winners.len() <= cap as usize {
        return Ok(vec![merge_bpacks_to_bytes_with_tokenizer(
            inputs, tokenizer, opts,
        )?]);
    }

    // Splitting across >= 2 output shards remaps dense_ids across partitions; fail closed before
    // partitioning if any input shard carries opaque global sections (Tags 21, 23, 24).
    for (s_idx, &(pack, _)) in inputs.iter().enumerate() {
        for tag in OPAQUE_INFINITE_SECTION_TAGS {
            if pack.has_infinite_section(tag) {
                pack.try_infinite_section_view(tag)?;
                let name = crate::bpack_infinite_wire::infinite_section_tag_name(tag)
                    .unwrap_or("INFINITE_EXT");
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!(
                        "cannot split shard#{s_idx}:{name}(tag={tag}) across multiple size-capped .bpack partitions without invalidating shard-global extension references"
                    ),
                ));
            }
        }
    }

    let mut partitions = Vec::new();
    for chunk in winners.chunks(cap as usize) {
        let mut part_tombs: Vec<Tombstone> = inputs
            .iter()
            .map(|(p, _)| {
                let mut t = Tombstone::new(p.num_facts());
                for d in 0..p.num_facts() {
                    t.mark_dead(d);
                }
                t
            })
            .collect();
        for &(s_idx, d_id) in chunk {
            part_tombs[s_idx].revive(d_id);
        }
        let part_inputs: Vec<(&Bpack, Option<&Tombstone>)> = inputs
            .iter()
            .enumerate()
            .map(|(s, &(p, _))| (p, Some(&part_tombs[s])))
            .collect();
        partitions.push(merge_bpacks_to_bytes_with_tokenizer(
            &part_inputs,
            tokenizer,
            opts,
        )?);
    }
    Ok(partitions)
}

// ============================================================================
// U3: .bsrc Verbatim Source Sidecar (mmap) & High-Confidence Verbatim Promotion
// ============================================================================

const BSRC_MAGIC: [u8; 8] = *b"BSRC\x00\x01\x00\x00";

/// Decode `.bsrc` file bytes into raw UTF-8 source payload bytes.
///
/// Accepts both canonical `BsrcStore` files (prefixed with `BSRC\x00\x01\x00\x00`,
/// validated via [`BsrcStore::from_bytes`]) and raw headerless source text files for
/// backward compatibility. Shared by CLI `verify-proof` and MCP `sigma_rpc` so both
/// hash identical page bytes.
pub fn decode_bsrc_payload_bytes(raw_bytes: Vec<u8>) -> io::Result<Vec<u8>> {
    if raw_bytes.len() >= BSRC_MAGIC.len() && raw_bytes[..8] == BSRC_MAGIC {
        let store = BsrcStore::from_bytes(raw_bytes)?;
        return Ok(store.as_str().as_bytes().to_vec());
    }
    Ok(raw_bytes)
}
const BSRC_HEADER_LEN: usize = 24;

/// 8-byte magic identifying a raw binary/multimodal `.bsrc` media sidecar
/// (image/SVG fragments, audio frames, spatial metadata).
pub const BSRC_MEDIA_MAGIC: [u8; 8] = *b"BSRM\x00\x01\x00\x00";

/// Zero-copy `.bsrc` raw media span anchor pairing a modality framing/anchor token
/// (`0xF0_0010` or `0xF1_0000..=0xFF_FFFE`) with the fact's 64-bit `.bsrc` byte span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BsrcMediaAnchor {
    /// Fact dense ID inside the `.bpack` shard.
    pub dense_id: u32,
    /// Position of the anchor token inside the fact's `TokenBlock`.
    pub token_offset: usize,
    /// Anchor `u24` token (`BSRC_MEDIA_REF` or `0xF1_0000..=0xFF_FFFE`).
    pub anchor_token: TokenId,
    /// Decoded media span index when `anchor_token` is in `0xF1_0000..=0xFF_FFFE`.
    pub media_index: Option<u32>,
    /// Fact's 64-bit `.bsrc` byte span `(start, end)` from `FactMetaV2`, if present.
    pub bsrc_span: Option<(usize, usize)>,
}

/// Zero-copy `mmap`-backed verbatim source text and raw media store (`.bsrc` sidecar).
/// Pairs with `.bpack` `FactMeta` byte spans `(span_start, span_end)` so
/// high-confidence facts can be promoted to exact verbatim excerpts or raw media bytes on demand.
pub struct BsrcStore {
    backing: Backing,
    text_len: usize,
    is_binary_media: bool,
}

impl BsrcStore {
    /// Atomically write UTF-8 verbatim source text to a `.bsrc` file with FNV-1a checksum.
    pub fn write(path: &Path, source_text: &str) -> io::Result<usize> {
        let bytes = source_text.as_bytes();
        let checksum = fnv1a(bytes);
        let mut buf = Vec::with_capacity(BSRC_HEADER_LEN + bytes.len());
        buf.extend_from_slice(&BSRC_MAGIC);
        buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf.extend_from_slice(bytes);
        write_atomic_bytes(path, &buf)?;
        Ok(buf.len())
    }

    /// Serialize raw binary/multimodal media bytes into a `.bsrc` media sidecar (`BSRM\x00\x01\x00\x00`)
    /// with FNV-1a checksum.
    pub fn to_media_bytes(raw_bytes: &[u8]) -> Vec<u8> {
        let checksum = fnv1a(raw_bytes);
        let mut buf = Vec::with_capacity(BSRC_HEADER_LEN + raw_bytes.len());
        buf.extend_from_slice(&BSRC_MEDIA_MAGIC);
        buf.extend_from_slice(&(raw_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf.extend_from_slice(raw_bytes);
        buf
    }

    /// Atomically write raw binary/multimodal media bytes to a `.bsrc` sidecar file.
    pub fn write_media(path: &Path, raw_bytes: &[u8]) -> io::Result<usize> {
        let buf = Self::to_media_bytes(raw_bytes);
        write_atomic_bytes(path, &buf)?;
        Ok(buf.len())
    }

    /// Open a `.bsrc` file (UTF-8 text or binary media) via zero-copy `mmap` and verify magic + checksum.
    pub fn open(path: &Path) -> io::Result<Self> {
        let backing = mmap_readonly(path)?;
        Self::from_backing(backing)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> io::Result<Self> {
        Self::from_backing(Backing::Owned(bytes))
    }

    fn from_backing(backing: Backing) -> io::Result<Self> {
        let slice = backing.as_slice();
        if slice.len() < BSRC_HEADER_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid .bsrc magic or truncated header",
            ));
        }
        let is_binary_media = if slice[..8] == BSRC_MAGIC {
            false
        } else if slice[..8] == BSRC_MEDIA_MAGIC {
            true
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid .bsrc magic or truncated header",
            ));
        };
        let raw_text_len = u64::from_le_bytes(slice[8..16].try_into().unwrap());
        let expected_crc = u64::from_le_bytes(slice[16..24].try_into().unwrap());
        let Some(text_len) = usize::try_from(raw_text_len).ok() else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "overflow in .bsrc payload length",
            ));
        };
        let Some(payload_end) = BSRC_HEADER_LEN.checked_add(text_len) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "overflow in .bsrc payload end",
            ));
        };
        if slice.len() != payload_end {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                if slice.len() < payload_end {
                    "truncated .bsrc payload"
                } else {
                    "trailing bytes after .bsrc payload"
                },
            ));
        }
        let payload = &slice[BSRC_HEADER_LEN..payload_end];
        if fnv1a(payload) != expected_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                ".bsrc checksum mismatch",
            ));
        }
        if !is_binary_media && std::str::from_utf8(payload).is_err() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                ".bsrc payload is not valid UTF-8",
            ));
        }
        Ok(Self {
            backing,
            text_len,
            is_binary_media,
        })
    }

    /// True if this `.bsrc` sidecar stores raw binary/multimodal media (`BSRM\x00\x01\x00\x00`).
    #[inline]
    pub fn is_binary_media(&self) -> bool {
        self.is_binary_media
    }

    /// Zero-copy borrow of the full `.bsrc` payload byte slice.
    #[inline]
    pub fn raw_bytes(&self) -> &[u8] {
        let slice = self.backing.as_slice();
        let Some(end) = BSRC_HEADER_LEN.checked_add(self.text_len) else {
            return &[];
        };
        slice.get(BSRC_HEADER_LEN..end).unwrap_or(&[])
    }

    /// Zero-copy borrow of a bounds-checked raw media byte span `(start, end)`.
    #[inline]
    pub fn raw_span(&self, span: (usize, usize)) -> Option<&[u8]> {
        let (s, e) = span;
        let full = self.raw_bytes();
        if s < e && e <= full.len() {
            Some(&full[s..e])
        } else {
            None
        }
    }

    /// Borrow the entire verbatim source text safely (returns `""` if binary or externally corrupted).
    pub fn as_str(&self) -> &str {
        if self.is_binary_media() {
            return "";
        }
        std::str::from_utf8(self.raw_bytes()).unwrap_or("")
    }

    /// Slice a bounds- and char-boundary-checked verbatim excerpt in $O(\text{span})$ time.
    pub fn excerpt(&self, span: (usize, usize)) -> Option<&str> {
        if self.is_binary_media() {
            return None;
        }
        let (s, e) = span;
        if s >= e || e > self.text_len {
            return None;
        }
        let slice = self.backing.as_slice();
        let end = BSRC_HEADER_LEN.checked_add(self.text_len)?;
        let payload = slice.get(BSRC_HEADER_LEN..end)?;
        // Reject `e` landing on a UTF-8 continuation byte; `from_utf8` checks `s` and the slice itself.
        if e < payload.len() && (payload[e] & 0xC0) == 0x80 {
            return None;
        }
        std::str::from_utf8(payload.get(s..e)?).ok()
    }
}

impl Bpack {
    /// Scan a fact's `TokenBlock` for `.bsrc` raw media anchor tokens (`BSRC_MEDIA_REF` or
    /// `0xF1_0000..=0xFF_FFFE`) and pair them with the fact's 64-bit `.bsrc` byte span.
    pub fn fact_media_anchors(&self, dense_id: u32) -> Vec<BsrcMediaAnchor> {
        use crate::tokenizer::multimodal::{
            decode_bsrc_media_anchor, BSRC_MEDIA_ANCHOR_BASE, BSRC_MEDIA_ANCHOR_END, BSRC_MEDIA_REF,
        };
        let toks = self.fact_tokens(dense_id);
        let bsrc_span = self.fact_span(dense_id);
        let mut out = Vec::new();
        for (idx, &t) in toks.iter().enumerate() {
            if t == BSRC_MEDIA_REF || (BSRC_MEDIA_ANCHOR_BASE..=BSRC_MEDIA_ANCHOR_END).contains(&t) {
                out.push(BsrcMediaAnchor {
                    dense_id,
                    token_offset: idx,
                    anchor_token: t,
                    media_index: decode_bsrc_media_anchor(t),
                    bsrc_span,
                });
            }
        }
        out
    }

    /// Zero-copy resolution of a fact's raw media byte span from `bsrc` using `FactMetaV2`'s
    /// 64-bit `.bsrc` offset.
    pub fn resolve_media_span<'a>(&self, dense_id: u32, bsrc: &'a BsrcStore) -> Option<&'a [u8]> {
        let span = self.fact_span(dense_id)?;
        bsrc.raw_span(span)
    }

    /// Cross-modal Block-Max WAND & Query-by-Example search over interleaved text + upper `u24`
    /// multimodal tokens (visual patches, Morton BBox, acoustic fingerprints, RVQ, voxels,
    /// shapelets, and external VQ codes).
    ///
    /// - When `plane_filter` is `Some(plane)`, only query tokens belonging to `plane` are used.
    /// - When `plane_filter` is `None`, framing/sentinel tokens (`0xF0_0000..=0xFF_FFFF`) are
    ///   automatically stripped unless the query consists exclusively of framing tokens.
    pub fn search_cross_modal_wand(
        &self,
        query_tokens: &[TokenId],
        plane_filter: Option<crate::tokenizer::ModalityPlane>,
        facet_filter: Option<u64>,
        tombstone: Option<&Tombstone>,
        top_k: usize,
    ) -> (Vec<BpackHit>, SearchStats) {
        use crate::tokenizer::ModalityPlane;
        if query_tokens.is_empty() || top_k == 0 {
            return (Vec::new(), SearchStats::default());
        }
        let filtered: Vec<TokenId> = match plane_filter {
            Some(plane) => query_tokens
                .iter()
                .copied()
                .filter(|&t| ModalityPlane::classify(t) == Some(plane))
                .collect(),
            None => {
                let non_framing: Vec<TokenId> = query_tokens
                    .iter()
                    .copied()
                    .filter(|&t| !ModalityPlane::is_framing_or_anchor(t) && !ModalityPlane::is_sentinel(t))
                    .collect();
                if non_framing.is_empty() {
                    query_tokens.to_vec()
                } else {
                    non_framing
                }
            }
        };
        if filtered.is_empty() {
            return (Vec::new(), SearchStats::default());
        }
        self.search_block_max_wand(&filtered, facet_filter, tombstone, top_k)
    }

    /// Pack top hits within `budget_tokens`, promoting the highest-confidence hit(s)
    /// to their exact verbatim source excerpt from `bsrc` whenever the verbatim span
    /// fits within the remaining token budget (U3).
    pub fn pack_with_verbatim_promotion<T: Tokenizer>(
        &self,
        tokenizer: &T,
        hits: &[BpackHit],
        budget_tokens: usize,
        bsrc: Option<&BsrcStore>,
        max_promoted: usize,
    ) -> Vec<TokenId> {
        let delim = tokenizer.delimiter();
        let mut out = Vec::new();
        let mut used = 0usize;
        let mut promoted = 0usize;
        let mut tok_buf = Vec::new();

        for hit in hits {
            let mut candidate_tokens: Option<Vec<TokenId>> = None;
            if promoted < max_promoted {
                if let Some(src) = bsrc {
                    if let Some(span) = self.fact_span(hit.dense_id) {
                        if let Some(excerpt) = src.excerpt(span) {
                            let enc = tokenizer.encode_text(excerpt);
                            if !enc.is_empty() {
                                let cost = enc.len() + usize::from(!out.is_empty());
                                if used + cost <= budget_tokens {
                                    candidate_tokens = Some(enc);
                                    promoted += 1;
                                }
                            }
                        }
                    }
                }
            }

            let toks: &[TokenId] = if let Some(ref c) = candidate_tokens {
                c.as_slice()
            } else {
                self.fact_tokens_into(hit.dense_id, &mut tok_buf);
                tok_buf.as_slice()
            };
            if toks.is_empty() {
                continue;
            }
            let cost = toks.len() + usize::from(!out.is_empty());
            if used + cost > budget_tokens {
                continue;
            }
            if !out.is_empty() {
                out.push(delim);
            }
            out.extend_from_slice(toks);
            used += cost;
        }
        out
    }
}


/// Filesystem-independent 4KiB paged `.bpack` edge view for `wasm32-unknown-unknown`,
/// browsers, and Cloudflare Workers (Phase 14, Sub-Issue #95).
///
/// Opens a remote or virtual `.bpack` artifact via [`crate::tokenizer::paged_backing::PagedCacheBacking`]
/// using $O(1)$ header + section directory verification without downloading untouched payload
/// pages, enforcing the `< 300 KB` resident cache budget (`48 x 4 KiB = 192 KiB` default) and
/// per-page FNV-1a integrity verification on every fetched page.
pub struct PagedBpackEdgeView<F: crate::tokenizer::paged_backing::PageFetcher> {
    backing: crate::tokenizer::paged_backing::PagedCacheBacking<F>,
    header: BpackHeader,
    sections: HashMap<u32, (usize, usize)>,
}

impl<F: crate::tokenizer::paged_backing::PageFetcher> PagedBpackEdgeView<F> {
    /// Open a `.bpack` (v1 or v2) over an existing [`crate::tokenizer::paged_backing::PagedCacheBacking`],
    /// fetching only the 64-byte header and section directory (typically 1 single 4KiB page).
    pub fn open(
        backing: crate::tokenizer::paged_backing::PagedCacheBacking<F>,
    ) -> io::Result<Self> {
        let total_len = backing.total_len();
        if total_len < 64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated .bpack header",
            ));
        }
        let hdr_bytes = backing.read_range(0, 64)?;
        let header = parse_header(&hdr_bytes)?;

        let dir_end = (header.num_sections as usize)
            .checked_mul(24)
            .and_then(|n| n.checked_add(64))
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "section directory overflow")
            })?;
        if dir_end > total_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated section directory",
            ));
        }

        let dir_buf = backing.read_range(0, dir_end)?;
        if header.version >= BPACK_VERSION {
            let expected_hdr_crc = compute_v2_header_checksum_with_total_len(&dir_buf, dir_end, total_len);
            if header.checksum != expected_hdr_crc {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "corrupted .bpack v2 header/directory checksum",
                ));
            }
        }

        let mut sections = HashMap::with_capacity(header.num_sections as usize);
        for i in 0..(header.num_sections as usize) {
            let base = 64 + i * 24;
            let tag = read_u32_le(&dir_buf, base);
            let raw_off = read_u64_le(&dir_buf, base + 8);
            let raw_len = read_u64_le(&dir_buf, base + 16);
            let off = usize::try_from(raw_off).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("section {tag} offset overflow"),
                )
            })?;
            let len = usize::try_from(raw_len).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("section {tag} length overflow"),
                )
            })?;
            if off < dir_end || off.checked_add(len).is_none_or(|end| end > total_len) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("section {tag} out of bounds"),
                ));
            }
            if sections.insert(tag, (off, len)).is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("duplicate section tag {tag}"),
                ));
            }
        }
        reject_overlapping_sections(sections.values().copied())?;

        for tag in ALL_INFINITE_SECTION_TAGS {
            if let Some(&(_off, len)) = sections.get(&tag) {
                if header.version < BPACK_VERSION || len < INFINITE_SECTION_HEADER_BYTES {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid or truncated infinite section {tag} in paged .bpack"),
                    ));
                }
                if tag == TAG_BITEMPORAL_EPOCH {
                    let expected_len = (header.num_facts as usize)
                        .checked_mul(BITEMPORAL_EPOCH_RECORD_BYTES)
                        .and_then(|p| p.checked_add(INFINITE_SECTION_HEADER_BYTES))
                        .ok_or_else(|| {
                            io::Error::new(
                                io::ErrorKind::InvalidData,
                                "TAG_BITEMPORAL_EPOCH length overflow in paged .bpack",
                            )
                        })?;
                    if len != expected_len {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "TAG_BITEMPORAL_EPOCH length {len} != 16 + num_facts * {BITEMPORAL_EPOCH_RECORD_BYTES} ({expected_len}) in paged .bpack"
                            ),
                        ));
                    }
                }
            }
        }

        Ok(Self {
            backing,
            header,
            sections,
        })
    }

    /// Convenience constructor enforcing the `< 300 KB` `wasm32` resident cache budget
    /// (`DEFAULT_WASM32_CACHE_PAGES = 48` pages = `192 KiB`) with per-4KiB-page FNV-1a verification.
    pub fn open_with_wasm32_budget(
        fetcher: F,
        expected_page_hashes: Vec<u64>,
    ) -> io::Result<Self> {
        let backing = crate::tokenizer::paged_backing::PagedCacheBacking::with_wasm32_budget(
            fetcher,
            expected_page_hashes,
        )?;
        Self::open(backing)
    }

    /// Parsed `.bpack` header.
    #[inline]
    pub fn header(&self) -> &BpackHeader {
        &self.header
    }

    /// Total number of facts indexed in this `.bpack`.
    #[inline]
    pub fn num_facts(&self) -> u32 {
        self.header.num_facts
    }

    /// Whether the token arena uses 3-byte `u24` packed token IDs.
    #[inline]
    pub fn is_u24_arena(&self) -> bool {
        (self.header.flags & BPACK_FLAG_ARENA_U24) != 0
    }

    /// Borrow the underlying [`crate::tokenizer::paged_backing::PagedCacheBacking`].
    #[inline]
    pub fn backing(&self) -> &crate::tokenizer::paged_backing::PagedCacheBacking<F> {
        &self.backing
    }

    /// Mutably borrow the underlying [`crate::tokenizer::paged_backing::PagedCacheBacking`].
    #[inline]
    pub fn backing_mut(&mut self) -> &mut crate::tokenizer::paged_backing::PagedCacheBacking<F> {
        &mut self.backing
    }

    /// Current resident 4KiB page cache footprint in bytes.
    #[inline]
    pub fn resident_cache_bytes(&self) -> usize {
        self.backing.resident_cache_bytes()
    }

    /// Cumulative number of physical 4KiB pages fetched so far.
    #[inline]
    pub fn pages_fetched(&self) -> usize {
        self.backing.pages_fetched()
    }

    /// On-demand 4KiB paged lookup of a fact's `FactMetaV2` record by dense ID.
    pub fn fact_meta_v2(&self, dense_id: u32) -> io::Result<Option<FactMetaV2>> {
        if dense_id >= self.header.num_facts {
            return Ok(None);
        }
        let Some(&(sec_off, sec_len)) = self.sections.get(&TAG_FACT_META) else {
            return Ok(None);
        };
        if self.header.version >= BPACK_VERSION {
            let Some(rel) = (dense_id as usize).checked_mul(64) else {
                return Ok(None);
            };
            if rel.checked_add(64).is_none_or(|end| end > sec_len) {
                return Ok(None);
            }
            let bytes = self.backing.read_range(sec_off + rel, 64)?;
            Ok(Some(decode_fact_meta_v2(&bytes)))
        } else {
            let Some(rel) = (dense_id as usize).checked_mul(56) else {
                return Ok(None);
            };
            if rel.checked_add(56).is_none_or(|end| end > sec_len) {
                return Ok(None);
            }
            let bytes = self.backing.read_range(sec_off + rel, 56)?;
            let m = decode_fact_meta_v1(&bytes);
            let span_len = m.span_end.saturating_sub(m.span_start).min(U24_MAX) as u64;
            Ok(Some(FactMetaV2 {
                fact_id_hash: m.fact_id_hash,
                facet_mask: m.facet_mask,
                block_off_lo: m.block_off,
                block_off_hi: 0,
                block_len: m.block_len,
                kind_flags: m.kind_flags,
                title_len: m.title_len,
                source_pack_id: m.source_pack_id as u32,
                valid_from: m.valid_from,
                valid_to: m.valid_to,
                recorded_at: m.recorded_at,
                title_off: m.title_off,
                span_start: m.span_start as u64,
                content_bloom_and_span_len: span_len,
            }))
        }
    }

    /// On-demand $O(\log N)$ binary search over `TAG_FACT_META`, fetching only the 4KiB pages
    /// touched along the search path.
    pub fn contains_fact_id(&self, fact_id: FactId) -> io::Result<bool> {
        let mut lo = 0u32;
        let mut hi = self.header.num_facts;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let Some(meta) = self.fact_meta_v2(mid)? else {
                return Ok(false);
            };
            match meta.fact_id_hash.cmp(&fact_id) {
                std::cmp::Ordering::Equal => return Ok(true),
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        Ok(false)
    }

    /// On-demand 4KiB paged read of a fact's BPE token sequence (`u24` or `u32` `TokenArena`).
    /// Returns `Ok(true)` if the fact existed and its tokens were populated into `out`.
    pub fn fact_tokens_into(&self, dense_id: u32, out: &mut Vec<TokenId>) -> io::Result<bool> {
        out.clear();
        let Some(meta) = self.fact_meta_v2(dense_id)? else {
            return Ok(false);
        };
        let Some(&(arena_off, arena_len)) = self.sections.get(&TAG_TOKEN_ARENA) else {
            return Ok(false);
        };
        let count = meta.block_len as usize;
        if count == 0 {
            return Ok(true);
        }
        let Ok(off_elems) = usize::try_from(meta.block_offset()) else {
            return Ok(false);
        };

        if self.is_u24_arena() {
            let Some(start) = off_elems.checked_mul(3) else {
                return Ok(false);
            };
            let Some(byte_len) = count.checked_mul(3) else {
                return Ok(false);
            };
            if start.checked_add(byte_len).is_none_or(|end| end > arena_len) {
                return Ok(false);
            }
            let raw = self.backing.read_range(arena_off + start, byte_len)?;
            out.reserve(count);
            for chunk in raw.chunks_exact(3) {
                out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], 0]));
            }
        } else {
            let Some(start) = off_elems.checked_mul(4) else {
                return Ok(false);
            };
            let Some(byte_len) = count.checked_mul(4) else {
                return Ok(false);
            };
            if start.checked_add(byte_len).is_none_or(|end| end > arena_len) {
                return Ok(false);
            }
            let raw = self.backing.read_range(arena_off + start, byte_len)?;
            out.reserve(count);
            for chunk in raw.chunks_exact(4) {
                out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        Ok(true)
    }

    /// On-demand 4KiB paged check of the 8KiB `TAG_SHARD_BLOOM` filter (at most 2-3 pages)
    /// to prune non-matching shards before fetching any postings or token arena pages.
    pub fn bloom_might_match_tokens(&self, query_tokens: &[TokenId]) -> io::Result<bool> {
        if self.header.num_facts == 0 {
            return Ok(false);
        }
        let Some(&(sec_off, sec_len)) = self.sections.get(&TAG_SHARD_BLOOM) else {
            return Ok(true);
        };
        if sec_len < SHARD_BLOOM_BYTES {
            return Ok(true);
        }
        let bloom = self.backing.read_range(sec_off, SHARD_BLOOM_BYTES)?;
        Ok(query_tokens
            .iter()
            .any(|&t| shard_bloom_test(&bloom, 1, t as u64)))
    }

    /// On-demand 4KiB paged lookup of all compact relation edges incident on `entity_surface`
    /// (`wasm32-unknown-unknown` compatible, fetching only pages touched along the binary search).
    pub fn relation_edges(&self, entity_surface: &str) -> io::Result<Vec<CompactRelationEdge>> {
        let key = fnv1a(entity_surface.to_lowercase().as_bytes());
        self.relation_edges_by_hash(key)
    }

    /// On-demand 4KiB paged binary search over `TAG_RELATION_CSR` for pre-hashed entity `key`,
    /// preserving all 3 `rel_kind` namespaces and `edge_flags: u16` (Phase 15, #117).
    pub fn relation_edges_by_hash(&self, key: u64) -> io::Result<Vec<CompactRelationEdge>> {
        let Some(&(sec_off, sec_len)) = self.sections.get(&TAG_RELATION_CSR) else {
            return Ok(Vec::new());
        };
        let n = sec_len / 24;
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut lo = 0usize;
        let mut hi = n;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let raw = self.backing.read_range(sec_off + mid * 24, 8)?;
            let k = read_u64_le(&raw, 0);
            if k < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let mut out = Vec::new();
        let mut idx = lo;
        while idx < n {
            let raw = self.backing.read_range(sec_off + idx * 24, 24)?;
            let k = read_u64_le(&raw, 0);
            if k != key {
                break;
            }
            let d = read_u32_le(&raw, 16);
            if self.fact_meta_v2(d)?.is_some_and(|m| !m.is_superseded()) {
                out.push(CompactRelationEdge {
                    src_entity_hash: k,
                    dst_entity_hash: read_u64_le(&raw, 8),
                    fact_dense_id: d,
                    rel_kind: raw[20],
                    direction: raw[21],
                    edge_flags: read_u16_le(&raw, 22),
                });
            }
            idx += 1;
        }
        Ok(out)
    }

    /// On-demand 4KiB paged lookup over `TAG_RELATION_CSR` filtered by [`EdgeFilterMask`].
    pub fn relation_edges_by_hash_filtered(
        &self,
        key: u64,
        mask: &EdgeFilterMask,
    ) -> io::Result<Vec<CompactRelationEdge>> {
        Ok(self
            .relation_edges_by_hash(key)?
            .into_iter()
            .filter(|e| e.matches_filter(mask))
            .collect())
    }
}

#[cfg(test)]
mod u3_tests {
    use super::*;
    use crate::index::Index;
    use crate::store::Store;
    use crate::tokenizer::O200kTokenizer;

    #[test]
    fn u3_bsrc_sidecar_roundtrip_and_verbatim_promotion() {
        let tok = O200kTokenizer::new();
        let source = "Reactor-7 nominal pressure is 14.82 MPa at 312.5 K under steady load.";
        let mut store = Store::new();
        let mut index = Index::new();
        crate::ingest::ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[crate::ingest::RawFact {
                statement: "Reactor-7 nominal pressure spec".to_string(),
                source_span: (0, source.len()),
                aliases: vec![],
                title: None,
                ..Default::default()
            }],
            "spec",
            20000,
        );

        let dir = std::env::temp_dir().join(format!("babelea_u3_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let bpack_path = dir.join("test.bpack");
        let bsrc_path = dir.join("test.bsrc");

        write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();
        BsrcStore::write(&bsrc_path, source).unwrap();

        let pack = Bpack::open(&bpack_path).unwrap();
        let bsrc = BsrcStore::open(&bsrc_path).unwrap();
        assert_eq!(bsrc.as_str(), source);

        let qt = tok.encode_text("Reactor-7 nominal pressure");
        let (hits, _) = pack.search_block_max_wand(&qt, None, None, 5);
        assert!(!hits.is_empty());
        let promoted = pack.pack_with_verbatim_promotion(&tok, &hits, 200, Some(&bsrc), 1);
        let text = tok.decode(&promoted);
        assert!(text.contains("14.82 MPa"), "verbatim excerpt should be promoted, got: {text}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupted_tag_span_scope_length_is_rejected_on_open() {
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        crate::ingest::ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[crate::ingest::RawFact {
                statement: "Unless disabled, node retries.".to_string(),
                source_span: (0, 30),
                aliases: vec![],
                title: None,
                ..Default::default()
            }],
            "spec",
            20000,
        );
        let mut bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
        assert!(Bpack::from_bytes(bytes.clone()).is_ok());

        // Locate TAG_SPAN_SCOPE (tag = 15) in the section directory, shrink its length by 1 byte,
        // and recompute both v2 checksums so only the record-count check triggers.
        let num_sec = read_u32_le(&bytes, 32) as usize;
        let dir_end = 64 + num_sec * 24;
        let mut found = false;
        for i in 0..num_sec {
            let base = 64 + i * 24;
            if read_u32_le(&bytes, base) == TAG_SPAN_SCOPE {
                let len = read_u64_le(&bytes, base + 16);
                assert_eq!(len, 16);
                bytes[base + 16..base + 24].copy_from_slice(&15u64.to_le_bytes());
                found = true;
                break;
            }
        }
        assert!(found, "TAG_SPAN_SCOPE must be emitted in v2 compile_to_bytes");
        let hdr_crc = compute_v2_header_checksum(&bytes, dir_end);
        let pay_crc = compute_v2_payload_checksum(&bytes, dir_end);
        bytes[48..56].copy_from_slice(&hdr_crc.to_le_bytes());
        bytes[56..64].copy_from_slice(&pay_crc.to_le_bytes());
        assert!(Bpack::from_bytes(bytes).is_err());
    }

    #[test]
    fn malformed_overflow_headers_return_invalid_data_without_panic() {
        // Malformed .bsrc with u64::MAX length
        let mut bad_bsrc = Vec::new();
        bad_bsrc.extend_from_slice(&BSRC_MAGIC);
        bad_bsrc.extend_from_slice(&u64::MAX.to_le_bytes());
        bad_bsrc.extend_from_slice(&0u64.to_le_bytes());
        assert!(BsrcStore::from_bytes(bad_bsrc).is_err());

        // Malformed .bmem with u64::MAX stem_dir_offset
        let mut bad_bmem = vec![0u8; 48];
        bad_bmem[..8].copy_from_slice(b"BMEM\x00\x02\x00\x00");
        bad_bmem[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(crate::memory::MappedMemoryPack::from_bytes(bad_bmem).is_err());
    }

    #[test]
    fn validate_mmap_len_enforces_nonzero_and_isize_max_bound() {
        let empty = validate_mmap_len(0).unwrap_err();
        assert_eq!(empty.kind(), io::ErrorKind::InvalidData);

        assert_eq!(validate_mmap_len(1).unwrap(), 1);
        assert_eq!(
            validate_mmap_len(isize::MAX as u64).unwrap(),
            isize::MAX as usize
        );

        let too_large = validate_mmap_len((isize::MAX as u64) + 1).unwrap_err();
        assert_eq!(too_large.kind(), io::ErrorKind::InvalidData);

        let max_u64 = validate_mmap_len(u64::MAX).unwrap_err();
        assert_eq!(max_u64.kind(), io::ErrorKind::InvalidData);
    }

    #[cfg(unix)]
    #[test]
    fn mmap_readonly_rejects_empty_and_maps_valid_file() {
        let dir = std::env::temp_dir().join(format!("babelea_issue62_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        let empty_path = dir.join("empty.bpack");
        std::fs::write(&empty_path, b"").unwrap();
        let err = mmap_readonly(&empty_path).err().expect("empty file must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        let valid_path = dir.join("valid.bpack");
        std::fs::write(&valid_path, b"BPACK-TEST").unwrap();
        let backing = mmap_readonly(&valid_path).unwrap();
        assert_eq!(backing.as_slice(), b"BPACK-TEST");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bsrc_excerpt_handles_utf8_boundaries_and_rejects_mid_char() {
        let source = "alpha 東京 beta";
        let payload = source.as_bytes();
        let crc = fnv1a(payload);
        let mut wire = Vec::with_capacity(BSRC_HEADER_LEN + payload.len());
        wire.extend_from_slice(&BSRC_MAGIC);
        wire.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        wire.extend_from_slice(&crc.to_le_bytes());
        wire.extend_from_slice(payload);
        let bsrc = BsrcStore::from_bytes(wire).unwrap();

        let tokyo_start = source.find("東京").unwrap();
        let tokyo_end = tokyo_start + "東京".len();
        assert_eq!(bsrc.excerpt((tokyo_start, tokyo_end)), Some("東京"));
        assert_eq!(bsrc.excerpt((tokyo_start + 1, tokyo_end)), None);
        assert_eq!(bsrc.excerpt((tokyo_start, tokyo_start + 2)), None);
        assert_eq!(bsrc.excerpt((0, source.len() + 1)), None);
    }

    #[test]
    fn compile_deduplicates_repeated_phonetic_tokens_per_fact() {
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        crate::ingest::ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[crate::ingest::RawFact {
                statement: "キャッシュ キャッシュ キャッシュは高速です。".to_string(),
                source_span: (0, 60),
                aliases: vec![],
                title: None,
                ..Default::default()
            }],
            "ops",
            20000,
        );
        let bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
        let pack = Bpack::from_bytes(bytes).unwrap();
        let phon = pack.section_slice(TAG_PHONETIC_INDEX);
        assert!(phon.len() >= 16);
        let kata_len = read_u64_le(phon, 0) as usize;
        let kata_sub = ParsedPhoneticSub::parse(&phon[16..16 + kata_len]).unwrap();
        assert!(kata_sub.num_skels >= 1);
        for i in 0..kata_sub.num_skels {
            let df = read_u32_le(kata_sub.skel_entries, i * 24 + 4);
            assert_eq!(df, 1, "repeated phonetic token in one fact must emit df=1");
        }
    }

    #[test]
    fn bpack_rejects_directory_overlap_duplicate_tag_and_fact_meta_mismatch() {
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        crate::ingest::ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[crate::ingest::RawFact {
                statement: "Primary cluster runs in Tokyo.".to_string(),
                source_span: (0, 30),
                aliases: vec![],
                title: None,
                ..Default::default()
            }],
            "ops",
            20000,
        );
        let base_bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
        let num_sec = read_u32_le(&base_bytes, 32) as usize;
        let dir_end = 64 + num_sec * 24;

        // 1. Overlapping header/directory offset (`off < dir_end`)
        let mut overlap = base_bytes.clone();
        overlap[64 + 8..64 + 16].copy_from_slice(&32u64.to_le_bytes());
        let hdr_crc = compute_v2_header_checksum(&overlap, dir_end);
        let pay_crc = compute_v2_payload_checksum(&overlap, dir_end);
        overlap[48..56].copy_from_slice(&hdr_crc.to_le_bytes());
        overlap[56..64].copy_from_slice(&pay_crc.to_le_bytes());
        assert!(Bpack::from_bytes(overlap).is_err());

        // 2. Duplicate section tag
        let mut dup = base_bytes.clone();
        dup[64 + 24..64 + 28].copy_from_slice(&TAG_FACT_META.to_le_bytes());
        let hdr_crc = compute_v2_header_checksum(&dup, dir_end);
        let pay_crc = compute_v2_payload_checksum(&dup, dir_end);
        dup[48..56].copy_from_slice(&hdr_crc.to_le_bytes());
        dup[56..64].copy_from_slice(&pay_crc.to_le_bytes());
        assert!(Bpack::from_bytes(dup).is_err());

        // 3. TAG_FACT_META length mismatch
        let mut bad_meta = base_bytes;
        bad_meta[64 + 16..64 + 24].copy_from_slice(&63u64.to_le_bytes());
        let hdr_crc = compute_v2_header_checksum(&bad_meta, dir_end);
        let pay_crc = compute_v2_payload_checksum(&bad_meta, dir_end);
        bad_meta[48..56].copy_from_slice(&hdr_crc.to_le_bytes());
        bad_meta[56..64].copy_from_slice(&pay_crc.to_le_bytes());
        assert!(Bpack::from_bytes(bad_meta).is_err());
    }
}
