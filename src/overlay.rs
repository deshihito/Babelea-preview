//! Hierarchical 3-tier LSM overlay engine:
//! - `L0`: live in-memory `Store`/`Index` delta + crash-safe `.bwal` write-ahead log,
//! - `L1`: immutable `mmap`-backed minor `.bpack` v2 delta shards flushed in $O(|\Delta|)$ without rewriting `L2`,
//! - `L2+`: size-tiered / partitioned `mmap`-backed `.bpack` v2 base shards tracked by CRC-verified `.bmanifest`,
//!   queried via per-shard 64-Kbit Bloom pruning + Unified Global IDF + Shared-Theta Multi-Shard Block-Max WAND.

use crate::bpack::{
    path_with_suffix,
    compile_to_bytes, merge_bpacks_partitioned_with_tokenizer, merge_bpacks_with_tokenizer,
    search_multi_shard_block_max_wand, search_multi_shard_phonetic_cross_script, write_bpack,
    Bpack, BuildOptions, SearchStats, Tombstone,
};
use crate::entities::extract_entities;
use crate::fact::{fnv1a, CodeEdgeKind, Day, Fact, FactId, TokenId, TypedRelationEdge};
use crate::index::Index;
use crate::ingest::biba_manifest::{
    evaluate_biba_write, search_trusted_shards_block_max_wand, shard_matches_trust_mask,
    BibaResolution, BmanifestV3, BmanifestV3Entry, TrustTier, BMAN_V3_MAGIC,
    TRUST_MASK_VERIFIED_DEFAULT,
};
use crate::ingest::{ingest_raw_facts, ingest_raw_facts_guarded, relations_coexist, RawFact};
use crate::memory::{
    content_stems, merge_bmem_shards, retrieve_and_pack_multi_shard, MappedMemoryPack,
    MemoryConfig, MemoryIndex, MemoryPack, MultiShardMemoryStats,
};
use crate::repack::RepackRequest;
use crate::retrieve::candidates_for_query;
use crate::store::Store;
use crate::tokenizer::Tokenizer;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const BWAL_MAGIC: [u8; 8] = *b"BWAL\x00\x01\x00\x00";
const WAL_TAG_UPSERT: u8 = 1;
const WAL_TAG_TOMBSTONE: u8 = 2;
const WAL_TAG_MEMORY_TURN: u8 = 3;
const WAL_TAG_UPSERT_V2: u8 = 4;
const WAL_TAG_UPSERT_V3: u8 = 5;

const BMAN_V1_MAGIC: [u8; 8] = *b"BMAN\x00\x01\x00\x00";
const BMAN_V2_MAGIC: [u8; 8] = *b"BMAN\x00\x02\x00\x00";
const MAX_MANIFEST_SHARDS: usize = 4096;

/// Origin of a hit returned by [`OverlayEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlaySource {
    Base { dense_id: u32 },
    Shard { shard_idx: u16, dense_id: u32 },
    Delta,
}

#[inline]
fn make_shard_source(shard_idx: usize, dense_id: u32) -> OverlaySource {
    if shard_idx == 0 {
        OverlaySource::Base { dense_id }
    } else {
        OverlaySource::Shard {
            shard_idx: shard_idx.min(u16::MAX as usize) as u16,
            dense_id,
        }
    }
}

#[inline]
fn shard_and_dense_of(src: OverlaySource) -> Option<(usize, u32)> {
    match src {
        OverlaySource::Base { dense_id } => Some((0, dense_id)),
        OverlaySource::Shard {
            shard_idx,
            dense_id,
        } => Some((shard_idx as usize, dense_id)),
        OverlaySource::Delta => None,
    }
}

/// One merged search hit from either an immutable `.bpack` shard or the live delta layer.
#[derive(Clone, Debug)]
pub struct OverlayHit {
    pub fact_id: FactId,
    pub source: OverlaySource,
    pub score: f64,
    pub anchor_matched: bool,
}

/// Diagnostic stats for an [`OverlayEngine`] search call.
#[derive(Clone, Copy, Debug, Default)]
pub struct OverlaySearchStats {
    pub base_stats: SearchStats,
    pub shards_evaluated: usize,
    pub shards_bloom_pruned: usize,
    pub shards_theta_pruned: usize,
    pub delta_candidates: usize,
    pub elapsed_us: u128,
}

/// Configuration for hierarchical 3-tier LSM multi-shard compaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LsmConfig {
    /// Consecutive same-tier shard count triggering a logarithmic Size-Tiered Merge (default `4`).
    pub tier_merge_fanout: usize,
    /// Size ratio (`older.live <= combined_newer.live * size_tier_ratio`) for cascading into older tiers (default `4`).
    pub size_tier_ratio: usize,
    /// Maximum surviving facts per `.bpack` v2 partition during major `L2` consolidation (default `64_000_000`).
    pub max_shard_facts: u32,
}

impl Default for LsmConfig {
    fn default() -> Self {
        Self {
            tier_merge_fanout: 4,
            size_tier_ratio: 4,
            max_shard_facts: 64_000_000,
        }
    }
}

/// One `.bpack` shard record inside a CRC-verified `.bmanifest` directory file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BmanifestEntry {
    pub shard_id: u64,
    pub level: u8,
    pub bpack_rel: String,
    pub btomb_rel: String,
}

/// One `.bmem` v3 `mmap` conversational shard record inside `.bmanifest` (`BMAN v2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BmemManifestEntry {
    pub mem_shard_id: u64,
    pub level: u8,
    pub bmem_rel: String,
}

/// CRC-verified multi-shard LSM manifest (`<stem>.bmanifest`, `BMAN v2` with `v1` read compatibility).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bmanifest {
    pub generation: u64,
    pub next_shard_id: u64,
    pub entries: Vec<BmanifestEntry>,
    pub next_mem_shard_id: u64,
    pub mem_entries: Vec<BmemManifestEntry>,
}

/// Strictly validates that `name` is a single normal basename with zero directory traversal.
pub fn is_safe_manifest_filename(name: &str) -> bool {
    if name.is_empty()
        || name.len() > 255
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
    {
        return false;
    }
    let mut comps = Path::new(name).components();
    matches!(comps.next(), Some(std::path::Component::Normal(_))) && comps.next().is_none()
}

/// Derive the `.bmanifest` path corresponding to an anchor `.bpack` path.
pub fn manifest_path_for(bpack_path: &Path) -> PathBuf {
    if bpack_path.extension().and_then(|e| e.to_str()) == Some("bpack") {
        bpack_path.with_extension("bmanifest")
    } else {
        path_with_suffix(bpack_path, ".bmanifest")
    }
}

/// Derive the primary `L2` `.bmem` sidecar path corresponding to an anchor `.bpack` path.
pub fn bmem_path_for(bpack_path: &Path) -> PathBuf {
    if bpack_path.extension().and_then(|e| e.to_str()) == Some("bpack") {
        bpack_path.with_extension("bmem")
    } else {
        path_with_suffix(bpack_path, ".bmem")
    }
}

fn anchor_parent_dir(anchor_path: &Path) -> PathBuf {
    match anchor_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

fn anchor_stem_prefix(anchor_path: &Path) -> io::Result<String> {
    let fname = anchor_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid anchor .bpack filename"))?;
    if !is_safe_manifest_filename(fname) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "unsafe anchor .bpack filename",
        ));
    }
    Ok(fname.strip_suffix(".bpack").unwrap_or(fname).to_string())
}

fn shard_bpack_rel(anchor_path: &Path, shard_id: u64) -> io::Result<String> {
    let stem = anchor_stem_prefix(anchor_path)?;
    Ok(format!("{stem}.s{shard_id:08x}.bpack"))
}

fn shard_btomb_rel(anchor_path: &Path, shard_id: u64) -> io::Result<String> {
    let stem = anchor_stem_prefix(anchor_path)?;
    Ok(format!("{stem}.s{shard_id:08x}.btomb"))
}

fn mem_shard_rel(anchor_path: &Path, mem_shard_id: u64) -> io::Result<String> {
    let stem = anchor_stem_prefix(anchor_path)?;
    Ok(format!("{stem}.m{mem_shard_id:08x}.bmem"))
}

impl Bmanifest {
    pub fn encode(&self) -> io::Result<Vec<u8>> {
        if self.entries.is_empty()
            || self.entries.len() > MAX_MANIFEST_SHARDS
            || self.mem_entries.len() > MAX_MANIFEST_SHARDS
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid shard count in .bmanifest",
            ));
        }
        let mut buf =
            Vec::with_capacity(64 + (self.entries.len() + self.mem_entries.len()) * 64);
        buf.extend_from_slice(&BMAN_V2_MAGIC);
        buf.extend_from_slice(&self.generation.to_le_bytes());
        buf.extend_from_slice(&self.next_shard_id.to_le_bytes());
        buf.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.mem_entries.len() as u32).to_le_bytes());
        for e in &self.entries {
            if !is_safe_manifest_filename(&e.bpack_rel)
                || (!e.btomb_rel.is_empty() && !is_safe_manifest_filename(&e.btomb_rel))
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "unsafe shard filename in .bmanifest",
                ));
            }
            buf.extend_from_slice(&e.shard_id.to_le_bytes());
            buf.push(e.level);
            write_str(&mut buf, &e.bpack_rel);
            write_str(&mut buf, &e.btomb_rel);
        }
        buf.extend_from_slice(&self.next_mem_shard_id.to_le_bytes());
        for me in &self.mem_entries {
            if !is_safe_manifest_filename(&me.bmem_rel) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "unsafe .bmem filename in .bmanifest",
                ));
            }
            buf.extend_from_slice(&me.mem_shard_id.to_le_bytes());
            buf.push(me.level);
            write_str(&mut buf, &me.bmem_rel);
        }
        let crc = fnv1a(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        Ok(buf)
    }

    pub fn decode(buf: &[u8]) -> io::Result<Self> {
        if buf.len() >= 48 && buf[..8] == BMAN_V3_MAGIC {
            return BmanifestV3::decode(buf).map(|v3| v3.to_legacy_bmanifest());
        }
        let is_v1 = buf.len() >= 40 && buf[..8] == BMAN_V1_MAGIC;
        let is_v2 = buf.len() >= 48 && buf[..8] == BMAN_V2_MAGIC;
        if !is_v1 && !is_v2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid .bmanifest magic or truncated header",
            ));
        }
        let payload_end = buf.len() - 8;
        let expected_crc = u64::from_le_bytes(buf[payload_end..].try_into().unwrap());
        if fnv1a(&buf[..payload_end]) != expected_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                ".bmanifest checksum mismatch",
            ));
        }
        let mut pos = 8usize;
        let generation = read_u64(buf, &mut pos).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "truncated .bmanifest generation")
        })?;
        let next_shard_id = read_u64(buf, &mut pos).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "truncated .bmanifest next_shard_id")
        })?;
        let num_shards = read_u32(buf, &mut pos).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "truncated .bmanifest num_shards")
        })? as usize;
        let num_mem_or_res = read_u32(buf, &mut pos).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "truncated .bmanifest header field")
        })? as usize;
        let num_mem_shards = if is_v2 { num_mem_or_res } else { 0 };
        if num_shards == 0
            || num_shards > MAX_MANIFEST_SHARDS
            || num_mem_shards > MAX_MANIFEST_SHARDS
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "out-of-range shard count in .bmanifest",
            ));
        }
        let mut entries = Vec::with_capacity(num_shards);
        for _ in 0..num_shards {
            let shard_id = read_u64(buf, &mut pos).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "truncated .bmanifest shard_id")
            })?;
            let level = read_u8(buf, &mut pos).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "truncated .bmanifest level")
            })?;
            let bpack_rel = read_str(buf, &mut pos).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "truncated .bmanifest bpack_rel")
            })?;
            let btomb_rel = read_str(buf, &mut pos).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "truncated .bmanifest btomb_rel")
            })?;
            if pos > payload_end {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "corrupt .bmanifest entry bounds",
                ));
            }
            if !is_safe_manifest_filename(&bpack_rel)
                || (!btomb_rel.is_empty() && !is_safe_manifest_filename(&btomb_rel))
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unsafe shard path in .bmanifest",
                ));
            }
            entries.push(BmanifestEntry {
                shard_id,
                level: level.max(1),
                bpack_rel,
                btomb_rel,
            });
        }

        let mut next_mem_shard_id = 1u64;
        let mut mem_entries = Vec::with_capacity(num_mem_shards);
        if is_v2 {
            next_mem_shard_id = read_u64(buf, &mut pos).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated .bmanifest next_mem_shard_id",
                )
            })?;
            for _ in 0..num_mem_shards {
                let mem_shard_id = read_u64(buf, &mut pos).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "truncated .bmanifest mem_shard_id")
                })?;
                let level = read_u8(buf, &mut pos).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "truncated .bmanifest mem level")
                })?;
                let bmem_rel = read_str(buf, &mut pos).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "truncated .bmanifest bmem_rel")
                })?;
                if pos > payload_end {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "corrupt .bmanifest mem_entry bounds",
                    ));
                }
                if !is_safe_manifest_filename(&bmem_rel) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unsafe .bmem path in .bmanifest",
                    ));
                }
                mem_entries.push(BmemManifestEntry {
                    mem_shard_id,
                    level: level.max(1),
                    bmem_rel,
                });
            }
        }

        if pos != payload_end {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "trailing bytes in .bmanifest payload",
            ));
        }
        Ok(Self {
            generation,
            next_shard_id,
            entries,
            next_mem_shard_id,
            mem_entries,
        })
    }

    pub fn load_from_path(path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::decode(&bytes)
    }

    pub fn save_atomic(&self, path: &Path) -> io::Result<()> {
        let bytes = self.encode()?;
        crate::bpack::write_atomic_bytes(path, &bytes)
    }
}

/// One immutable `mmap`-backed `.bpack` shard + per-shard `.btomb` bitset in [`OverlayEngine`].
pub struct OverlayShard {
    pub shard_id: u64,
    pub level: u8,
    pub trust_tier: TrustTier,
    pub origin_domain_bloom: u64,
    pub bpack: std::sync::Arc<Bpack>,
    pub bpack_path: Option<PathBuf>,
    pub tombstone: Tombstone,
    pub tombstone_path: Option<PathBuf>,
    mirror_tombstone_path: Option<PathBuf>,
    last_bpack_sig: Option<FileSig>,
    last_tomb_sig: Option<FileSig>,
    last_mirror_tomb_sig: Option<FileSig>,
    phonetic_index: std::sync::OnceLock<crate::reasoning::PhoneticBpackIndex>,
}

impl OverlayShard {
    pub fn live_facts(&self) -> usize {
        (self.bpack.num_facts() as usize).saturating_sub(self.tombstone.dead_count())
    }

    fn save_tombstone_paths(&self) -> io::Result<()> {
        if let Some(ref tp) = self.tombstone_path {
            self.tombstone.save_to_path(tp)?;
        }
        if let Some(ref mtp) = self.mirror_tombstone_path {
            if self.tombstone_path.as_deref() != Some(mtp.as_path()) {
                self.tombstone.save_to_path(mtp)?;
            }
        }
        Ok(())
    }

    fn refresh_tomb_sigs(&mut self) {
        self.last_tomb_sig = self.tombstone_path.as_deref().and_then(file_signature);
        self.last_mirror_tomb_sig = self
            .mirror_tombstone_path
            .as_deref()
            .and_then(file_signature);
    }

    fn merge_external_tombstones(&mut self) -> bool {
        let mut changed = false;
        if let Some(ref tp) = self.tombstone_path {
            if file_signature(tp) != self.last_tomb_sig && tp.exists() {
                if let Ok(ext_tomb) = Tombstone::load_from_path(tp) {
                    let ext_tomb = align_tombstone_to_facts(ext_tomb, self.bpack.num_facts());
                    for d in 0..self.bpack.num_facts() {
                        if ext_tomb.is_dead(d) && !self.tombstone.is_dead(d) {
                            self.tombstone.mark_dead(d);
                        }
                    }
                    changed = true;
                }
                self.last_tomb_sig = file_signature(tp);
            }
        }
        if let Some(ref mtp) = self.mirror_tombstone_path {
            if self.tombstone_path.as_deref() != Some(mtp.as_path())
                && file_signature(mtp) != self.last_mirror_tomb_sig
                && mtp.exists()
            {
                if let Ok(ext_tomb) = Tombstone::load_from_path(mtp) {
                    let ext_tomb = align_tombstone_to_facts(ext_tomb, self.bpack.num_facts());
                    for d in 0..self.bpack.num_facts() {
                        if ext_tomb.is_dead(d) && !self.tombstone.is_dead(d) {
                            self.tombstone.mark_dead(d);
                        }
                    }
                    changed = true;
                }
                self.last_mirror_tomb_sig = file_signature(mtp);
            }
        }
        changed
    }
}

fn merged_shard_trust_and_bloom(shards: &[OverlayShard], has_delta: bool) -> (TrustTier, u64) {
    let bloom = shards
        .iter()
        .fold(0u64, |acc, sh| acc | sh.origin_domain_bloom);
    if shards.is_empty() {
        return (TrustTier::L2Verified, bloom);
    }
    let mut min_tier = shards[0].trust_tier;
    for sh in &shards[1..] {
        if sh.trust_tier < min_tier {
            min_tier = sh.trust_tier;
        }
    }
    if has_delta && TrustTier::L2Verified < min_tier {
        min_tier = TrustTier::L2Verified;
    }
    (min_tier, bloom)
}

/// Merge shard snapshots (with their trust tiers and domain Blooms) and per-tier delta packs into
/// partitions that each hold a single tier. `empty` labels the one partition of an empty store.
fn merge_partitions_by_tier<T: Tokenizer>(
    shard_tiers: &[(TrustTier, u64)],
    shard_snaps: &[(std::sync::Arc<Bpack>, Tombstone)],
    delta_bpacks: &[(TrustTier, Bpack)],
    empty: (TrustTier, u64),
    max_shard_facts: u32,
    tokenizer: &T,
    opts: &BuildOptions,
) -> io::Result<Vec<(TrustTier, u64, Vec<u8>)>> {
    // Partition live shards + live delta bpacks strictly by TrustTier so L0 facts never
    // promote to L2 and L3 facts never demote to L2 across compaction.
    // Use `shard_snaps` tombstones so retracted derived conclusions stay tombstoned.
    let mut active_tiers: std::collections::BTreeSet<u8> = std::collections::BTreeSet::new();
    for (&(shard_tier, _), (snap_bp, snap_tb)) in shard_tiers.iter().zip(shard_snaps) {
        let live = (snap_bp.num_facts() as usize).saturating_sub(snap_tb.dead_count());
        if live > 0 {
            active_tiers.insert(shard_tier.as_u8());
        }
    }
    for (tier, _) in delta_bpacks {
        active_tiers.insert(tier.as_u8());
    }

    let mut tiered_partitions: Vec<(TrustTier, u64, Vec<u8>)> = Vec::new();
    if active_tiers.is_empty() {
        // Empty pack: preserve a single empty shard (preserving any opaque extensions if shard 0
        // was already a 0-fact extension pack).
        let (empty_tier, empty_bloom) = empty;
        let empty_bytes = if shard_snaps.len() == 1
            && shard_snaps[0].0.num_facts() == 0
            && shard_snaps[0].0.has_opaque_infinite_extensions()
        {
            crate::bpack::merge_bpacks_to_bytes_with_tokenizer(
                &[(shard_snaps[0].0.as_ref(), None)],
                Some(tokenizer),
                opts,
            )?
        } else {
            compile_to_bytes(&Store::new(), &Index::new(), tokenizer, opts)
        };
        tiered_partitions.push((empty_tier, empty_bloom, empty_bytes));
    } else {
        // Order primary tier first (prefer L2Verified as anchor shard 0 when present).
        let mut ordered_tiers: Vec<TrustTier> = active_tiers
            .into_iter()
            .filter_map(TrustTier::from_u8)
            .collect();
        if let Some(pos) = ordered_tiers.iter().position(|&t| t == TrustTier::L2Verified) {
            let primary = ordered_tiers.remove(pos);
            ordered_tiers.insert(0, primary);
        }
        for tier in ordered_tiers {
            let mut tier_inputs: Vec<(&Bpack, Option<&Tombstone>)> = Vec::new();
            let mut tier_bloom = 0u64;
            for (&(shard_tier, shard_bloom), (snap_bp, snap_tb)) in shard_tiers.iter().zip(shard_snaps) {
                let live = (snap_bp.num_facts() as usize).saturating_sub(snap_tb.dead_count());
                if shard_tier == tier && live > 0 {
                    tier_inputs.push((snap_bp.as_ref(), Some(snap_tb)));
                    tier_bloom |= shard_bloom;
                }
            }
            for (dtier, dbp) in delta_bpacks {
                if *dtier == tier {
                    tier_inputs.push((dbp, None));
                }
            }
            if tier_inputs.is_empty() {
                continue;
            }
            let parts = merge_bpacks_partitioned_with_tokenizer(
                &tier_inputs,
                max_shard_facts,
                Some(tokenizer),
                opts,
            )?;
            for part_bytes in parts {
                tiered_partitions.push((tier, tier_bloom, part_bytes));
            }
        }
    }
    Ok(tiered_partitions)
}

/// One immutable `mmap`-backed `.bmem` v3 conversational memory shard in [`OverlayEngine`].
pub struct OverlayMemoryShard {
    pub mem_shard_id: u64,
    pub level: u8,
    pub bmem: std::sync::Arc<MappedMemoryPack>,
    pub bmem_path: Option<PathBuf>,
    last_bmem_sig: Option<FileSig>,
}

impl OverlayMemoryShard {
    pub fn num_turns(&self) -> usize {
        self.bmem.num_turns()
    }
}

/// Result of a fixed-budget pack or checkpoint repack over [`OverlayEngine`].
#[derive(Clone, Debug)]
pub struct OverlayPack {
    pub hits: Vec<OverlayHit>,
    pub tokens: Vec<TokenId>,
    pub text: String,
    pub total_tokens: usize,
    pub base_hits: usize,
    pub delta_hits: usize,
    pub gated_empty: bool,
    pub stats: OverlaySearchStats,
}

/// Unified semantic (`.bpack` + delta) + episodic (`MemoryIndex`) pack within one exact token budget.
#[derive(Clone, Debug)]
pub struct HybridPack {
    pub knowledge_pack: OverlayPack,
    pub memory_pack: MemoryPack,
    pub tokens: Vec<TokenId>,
    pub text: String,
    pub total_tokens: usize,
}

/// Summary statistics for the multi-shard LSM engine.
#[derive(Clone, Copy, Debug)]
pub struct OverlayStats {
    pub base_facts: u32,
    pub base_dead: usize,
    pub base_live: usize,
    pub delta_facts: usize,
    pub total_live: usize,
    pub memory_turns: usize,
}

/// Per-session monotonic resident KV & pre-conscious recall state (L1 + L2 + L3).
#[derive(Clone, Debug)]
pub struct OverlaySessionState {
    pub resident_anchors: Vec<(FactId, Vec<TokenId>)>,
    pub max_resident_anchors: usize,
    pub promotion_hits: usize,
    pub recency_decay: f64,
    pub seen_counts: HashMap<FactId, usize>,
    pub emitted_facts: HashSet<FactId>,
    pub seen_triggers: HashSet<String>,
    pub last_prefix_tokens: Vec<TokenId>,
    /// Phase 6B / Phase 12 monotonic Turn-1 KV-prefix pinning + Tail Δ-Frame ledger.
    pub kv_ledger: crate::repack::kv_delta::KvMonotonicSessionLedger,
}

impl Default for OverlaySessionState {
    fn default() -> Self {
        Self {
            resident_anchors: Vec::new(),
            max_resident_anchors: 12,
            promotion_hits: 2,
            recency_decay: 0.65,
            seen_counts: HashMap::new(),
            emitted_facts: HashSet::new(),
            seen_triggers: HashSet::new(),
            last_prefix_tokens: Vec::new(),
            kv_ledger: crate::repack::kv_delta::KvMonotonicSessionLedger::new(),
        }
    }
}

/// Search and filtering options for a KV-delta session turn.
#[derive(Clone, Copy, Debug)]
pub struct KvDeltaQueryOptions<'a> {
    pub anchors: &'a [String],
    pub multihop: bool,
    pub dedup: bool,
    pub dedup_threshold: f64,
}

impl Default for KvDeltaQueryOptions<'static> {
    fn default() -> Self {
        Self {
            anchors: &[],
            multihop: true,
            dedup: false,
            dedup_threshold: crate::text_norm::DEFAULT_DEDUP_THRESHOLD,
        }
    }
}

/// Output of one Phase 6B / Phase 12 monotonic KV-prefix + Tail Δ-Frame session turn.
#[derive(Clone, Debug)]
pub struct OverlayKvDeltaTurnResult {
    pub session_id: String,
    pub turn: u32,
    pub passthrough: bool,
    pub prefix_byte_identical: bool,
    pub prefix_retention_ratio: f64,
    pub prefix_text: String,
    pub prefix_tokens: usize,
    pub tail_delta_text: String,
    pub delta_tokens: usize,
    /// Exact text actually delivered for this turn (empty on passthrough / zero-budget).
    pub delivered_text: String,
    /// Exact token count of `delivered_text` (0 on passthrough / zero-budget).
    pub delivered_tokens: usize,
    /// Ephemeral known-unknown attribute boundary notice for this turn (never pinned in prefix).
    pub unknown_boundary: Option<String>,
    /// Assessed retrieval confidence for this query.
    pub confidence: crate::pack::PackConfidence,
    /// Query term coverage ratio in `[0.0, 1.0]`.
    pub query_coverage: f64,
    pub suppressed_duplicate_tokens: usize,
    pub suppressed_duplicate_facts: usize,
    pub total_suppressed_duplicate_tokens: usize,
    pub total_pinned_facts: usize,
    pub newly_emitted_fact_ids: Vec<FactId>,
    pub patch_count: usize,
    pub hits: Vec<OverlayHit>,
    pub elapsed_us: u128,
}

/// Outcome of a Biba-guarded write (`OverlayEngine::upsert_fact_with_biba_policy`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BibaUpsertReport {
    /// Fact IDs admitted into the live delta layer (empty if quarantined or disputed at `L0`).
    pub fact_ids: Vec<FactId>,
    /// Lower-or-equal-trust existing fact IDs superseded (tombstoned).
    pub superseded_ids: Vec<FactId>,
    /// Higher-trust existing fact IDs protected by Biba non-overwrite (`0%` `L0 -> L2/L3` overwrite).
    pub protected_ids: Vec<FactId>,
    /// `true` when `IngestGate` quarantined an embedded imperative / prompt-injection directive.
    pub quarantined_directive: bool,
    /// `true` when a lower-trust write conflicted with a higher-trust fact (`DISPUTED_BY` fork).
    pub disputed_fork: bool,
    /// Effective Biba [`TrustTier`] applied to this write.
    pub trust_tier: TrustTier,
}

/// Output of one stateful session turn (`OverlayEngine::session_turn`, L1 + L2).
#[derive(Clone, Debug)]
pub struct OverlaySessionTurnResult {
    pub session_id: String,
    pub passthrough: bool,
    pub premise: crate::reasoning::IntrinsicPremise,
    pub resident_prefix_tokens: Vec<TokenId>,
    pub resident_prefix_text: String,
    pub fleeting_tail_tokens: Vec<TokenId>,
    pub fleeting_tail_text: String,
    pub shared_prefix_tokens: usize,
    pub prefix_reused: bool,
    pub best_synthesis: Option<String>,
    pub elapsed_us: u128,
}

/// Output of sub-conscious stream / thought delta repack (`OverlayEngine::preconscious_delta_repack`, L3).
#[derive(Clone, Debug)]
pub struct PreconsciousDeltaResult {
    pub session_id: String,
    pub triggered: bool,
    pub novel_triggers: Vec<String>,
    pub delta_premise: String,
    pub delta_slots: Vec<String>,
    pub delta_tokens: usize,
    pub resident_prefix_tokens: usize,
    pub elapsed_us: u128,
}

/// Output of multi-wave Stigmergic Blackboard recall over [`OverlayEngine`] + optional peer shards.
#[derive(Clone, Debug)]
pub struct OverlayStigmergyResult {
    pub passthrough: bool,
    pub waves_fired: usize,
    pub activated_shards: Vec<(String, usize, f64)>,
    pub blackboard_symbols: Vec<String>,
    pub intrinsic_premise: String,
    pub slots: Vec<String>,
    pub total_tokens: usize,
    pub elapsed_us: u128,
}

#[derive(Clone, Debug)]
struct WalTurnEntry {
    day: Day,
    session_id: String,
    turn_id: String,
    text: String,
}

type FileSig = (u64, u64, i64, i64);

#[cfg(unix)]
fn file_signature(path: &Path) -> Option<FileSig> {
    use std::os::unix::fs::MetadataExt;
    let m = std::fs::metadata(path).ok()?;
    Some((m.ino(), m.size(), m.mtime(), m.mtime_nsec()))
}

#[cfg(not(unix))]
fn file_signature(path: &Path) -> Option<FileSig> {
    let m = std::fs::metadata(path).ok()?;
    let (sec, nsec) = m
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| (d.as_secs() as i64, d.subsec_nanos() as i64))
        .unwrap_or((0, 0));
    Some((0, m.len(), sec, nsec))
}

#[cfg(unix)]
fn wal_ino_and_len(path: &Path) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(path)
        .map(|m| (m.ino(), m.size()))
        .unwrap_or((0, 0))
}

#[cfg(not(unix))]
fn wal_ino_and_len(path: &Path) -> (u64, u64) {
    std::fs::metadata(path).map(|m| (0, m.len())).unwrap_or((0, 0))
}

fn lexical_clean_path(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    let is_abs = path.is_absolute();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                let can_pop = matches!(out.components().next_back(), Some(Component::Normal(_)));
                if can_pop {
                    out.pop();
                } else if !is_abs {
                    out.push(comp.as_os_str());
                }
            }
            Component::Normal(seg) => out.push(seg),
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

fn normalize_overlay_path_key(path: &Path) -> PathBuf {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return canon;
    }
    let joined = if path.is_relative() {
        if let Ok(cwd) = std::env::current_dir() {
            cwd.join(path)
        } else {
            path.to_path_buf()
        }
    } else {
        path.to_path_buf()
    };
    let cleaned = lexical_clean_path(&joined);
    if let (Some(parent), Some(fname)) = (cleaned.parent(), cleaned.file_name()) {
        let parent_check = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        if let Ok(canon_parent) = std::fs::canonicalize(parent_check) {
            return canon_parent.join(fname);
        }
    }
    cleaned
}

#[cfg(unix)]
fn same_existing_inode(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (std::fs::metadata(a), std::fs::metadata(b)) {
        (Ok(ma), Ok(mb)) => ma.dev() == mb.dev() && ma.ino() == mb.ino(),
        _ => false,
    }
}

#[cfg(not(unix))]
fn same_existing_inode(_a: &Path, _b: &Path) -> bool {
    false
}

fn paths_refer_to_same_file(a: &Path, b: &Path) -> bool {
    a == b
        || same_existing_inode(a, b)
        || normalize_overlay_path_key(a) == normalize_overlay_path_key(b)
}

fn insert_protected_path(
    keep_keys: &mut HashSet<PathBuf>,
    keep_raw: &mut Vec<PathBuf>,
    path: &Path,
) {
    keep_keys.insert(normalize_overlay_path_key(path));
    keep_raw.push(path.to_path_buf());
}

fn path_is_protected(
    candidate: &Path,
    keep_keys: &HashSet<PathBuf>,
    keep_raw: &[PathBuf],
) -> bool {
    let key = normalize_overlay_path_key(candidate);
    if keep_keys.contains(&key) {
        return true;
    }
    keep_raw.iter().any(|kp| same_existing_inode(candidate, kp))
}

pub(crate) struct StoreLockGuard {
    #[cfg(any(unix, windows))]
    _file: Option<File>,
    #[cfg(all(not(unix), not(windows)))]
    lock_path: Option<PathBuf>,
}

impl StoreLockGuard {
    pub(crate) fn acquire(anchor: Option<&Path>) -> io::Result<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            const LOCK_EX: i32 = 2;
            extern "C" {
                fn flock(fd: i32, operation: i32) -> i32;
            }
            if let Some(p) = anchor {
                let lock_path = path_with_suffix(p, ".lock");
                if let Some(parent) = lock_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                }
                let f = OpenOptions::new()
                    .create(true)
                    .truncate(false)
                    .read(true)
                    .write(true)
                    .open(&lock_path)?;
                loop {
                    let rc = unsafe { flock(f.as_raw_fd(), LOCK_EX) };
                    if rc == 0 {
                        break;
                    }
                    let err = io::Error::last_os_error();
                    if err.kind() != io::ErrorKind::Interrupted {
                        return Err(err);
                    }
                }
                return Ok(Self { _file: Some(f) });
            }
            Ok(Self { _file: None })
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x0000_0002;
            #[repr(C)]
            struct Overlapped {
                internal: usize,
                internal_high: usize,
                offset: u32,
                offset_high: u32,
                h_event: *mut std::ffi::c_void,
            }
            extern "system" {
                fn LockFileEx(
                    h_file: *mut std::ffi::c_void,
                    dw_flags: u32,
                    dw_reserved: u32,
                    n_number_of_bytes_to_lock_low: u32,
                    n_number_of_bytes_to_lock_high: u32,
                    lp_overlapped: *mut Overlapped,
                ) -> i32;
            }
            if let Some(p) = anchor {
                let lock_path = path_with_suffix(p, ".lock");
                if let Some(parent) = lock_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                }
                let f = OpenOptions::new()
                    .create(true)
                    .truncate(false)
                    .read(true)
                    .write(true)
                    .open(&lock_path)?;
                let mut ov = Overlapped {
                    internal: 0,
                    internal_high: 0,
                    offset: 0,
                    offset_high: 0,
                    h_event: std::ptr::null_mut(),
                };
                let ok = unsafe {
                    LockFileEx(
                        f.as_raw_handle(),
                        LOCKFILE_EXCLUSIVE_LOCK,
                        0,
                        u32::MAX,
                        u32::MAX,
                        &mut ov,
                    )
                };
                if ok == 0 {
                    return Err(io::Error::last_os_error());
                }
                return Ok(Self { _file: Some(f) });
            }
            Ok(Self { _file: None })
        }
        #[cfg(all(not(unix), not(windows)))]
        {
            const STALE_LOCK_TTL: std::time::Duration = std::time::Duration::from_secs(60);
            if let Some(p) = anchor {
                let lock_path = path_with_suffix(p, ".lock");
                if let Some(parent) = lock_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                }
                let deadline = Instant::now() + std::time::Duration::from_secs(30);
                loop {
                    match OpenOptions::new()
                        .create_new(true)
                        .write(true)
                        .open(&lock_path)
                    {
                        Ok(mut f) => {
                            let _ = writeln!(f, "{}", std::process::id());
                            return Ok(Self {
                                lock_path: Some(lock_path),
                            });
                        }
                        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                            let is_stale = std::fs::metadata(&lock_path)
                                .and_then(|m| m.modified())
                                .ok()
                                .and_then(|mt| SystemTime::now().duration_since(mt).ok())
                                .is_some_and(|age| age >= STALE_LOCK_TTL);
                            if is_stale {
                                let _ = std::fs::remove_file(&lock_path);
                                continue;
                            }
                            if Instant::now() >= deadline {
                                return Err(io::Error::new(
                                    io::ErrorKind::TimedOut,
                                    format!("timed out waiting for lock {}", lock_path.display()),
                                ));
                            }
                            std::thread::sleep(std::time::Duration::from_millis(5));
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
            Ok(Self { lock_path: None })
        }
    }
}

impl Drop for StoreLockGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            const LOCK_UN: i32 = 8;
            extern "C" {
                fn flock(fd: i32, operation: i32) -> i32;
            }
            if let Some(ref f) = self._file {
                unsafe {
                    let _ = flock(f.as_raw_fd(), LOCK_UN);
                }
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            #[repr(C)]
            struct Overlapped {
                internal: usize,
                internal_high: usize,
                offset: u32,
                offset_high: u32,
                h_event: *mut std::ffi::c_void,
            }
            extern "system" {
                fn UnlockFileEx(
                    h_file: *mut std::ffi::c_void,
                    dw_reserved: u32,
                    n_number_of_bytes_to_unlock_low: u32,
                    n_number_of_bytes_to_unlock_high: u32,
                    lp_overlapped: *mut Overlapped,
                ) -> i32;
            }
            if let Some(ref f) = self._file {
                let mut ov = Overlapped {
                    internal: 0,
                    internal_high: 0,
                    offset: 0,
                    offset_high: 0,
                    h_event: std::ptr::null_mut(),
                };
                unsafe {
                    let _ = UnlockFileEx(f.as_raw_handle(), 0, u32::MAX, u32::MAX, &mut ov);
                }
            }
        }
        #[cfg(all(not(unix), not(windows)))]
        {
            if let Some(ref lp) = self.lock_path {
                let _ = std::fs::remove_file(lp);
            }
        }
    }
}

const MAX_OVERLAY_SESSIONS: usize = 1024;

#[derive(Clone, Debug)]
struct WalUpsertEntry {
    ids: Vec<FactId>,
    day: Day,
    pack: String,
    title: Option<String>,
    aliases: Vec<(String, String)>,
    text: String,
    trust_tier: TrustTier,
    relation: Option<crate::fact::RelationEdge>,
    extra_relations: Vec<crate::fact::RelationEdge>,
    typed_edges: Vec<crate::fact::TypedRelationEdge>,
}

pub struct OverlayEngine {
    shards: Vec<OverlayShard>,
    mem_shards: Vec<OverlayMemoryShard>,
    bpack_path: Option<PathBuf>,
    tombstone_path: Option<PathBuf>,
    manifest_path: Option<PathBuf>,
    last_manifest_sig: Option<FileSig>,
    last_default_bmem_sig: Option<FileSig>,
    manifest_generation: u64,
    next_shard_id: u64,
    next_mem_shard_id: u64,
    allowed_trust_mask: u8,
    lsm_config: LsmConfig,
    wal_path: Option<PathBuf>,
    last_wal_ino: u64,
    wal_read_offset: u64,
    auto_compact: Option<(usize, PathBuf)>,
    auto_flush_memory: Option<usize>,
    mem_repo_path: Option<PathBuf>,
    delta_store: Store,
    delta_index: Index,
    delta_facets: HashMap<FactId, u64>,
    delta_tiers: HashMap<FactId, TrustTier>,
    /// Conflict signatures of statements compared with an upsert. A `FactId` fixes the text.
    conflict_signatures: HashMap<FactId, std::sync::Arc<ConflictSignature>>,
    delta_upsert_log: Vec<WalUpsertEntry>,
    memory: MemoryIndex,
    memory_turn_log: Vec<WalTurnEntry>,
    next_delta_salt: u64,
    pending_compaction: Option<PendingCompaction>,
    sessions: HashMap<String, OverlaySessionState>,
    peer_mounts: Vec<(String, crate::federated::PackDomain, OverlayEngine)>,
    /// Shard facts that died since the shard conclusions drawn from them were last checked.
    dead_shard_facts: Vec<FactId>,
    fact_supersedes: HashMap<FactId, FactId>,
    fact_versions: HashMap<FactId, u64>,
    next_fact_version: u64,
}

struct CompactionDiskBaseline {
    file_sigs: Vec<(PathBuf, Option<FileSig>)>,
    tomb_sigs: Vec<(PathBuf, Option<FileSig>)>,
    wal_state: Option<(PathBuf, u64, u64)>,
}

impl CompactionDiskBaseline {
    fn push_unique(list: &mut Vec<(PathBuf, Option<FileSig>)>, path: PathBuf) {
        if !list.iter().any(|(p, _)| p == &path) {
            let sig = file_signature(&path);
            list.push((path, sig));
        }
    }

    fn matches_disk(&self) -> bool {
        for (p, expected) in &self.file_sigs {
            if file_signature(p) != *expected {
                return false;
            }
        }
        for (p, expected) in &self.tomb_sigs {
            if file_signature(p) != *expected {
                return false;
            }
        }
        if let Some((ref wp, base_ino, base_len)) = self.wal_state {
            let (cur_ino, cur_len) = wal_ino_and_len(wp);
            if (base_len > 0 && cur_ino != base_ino) || cur_len < base_len {
                return false;
            }
        }
        true
    }
}

enum CompactionJob {
    Running(std::thread::JoinHandle<io::Result<AsyncCompactionOutput>>),
    Ready(Box<AsyncCompactionOutput>),
}

struct AsyncCompactionOutput {
    staged_anchor: (PathBuf, PathBuf),
    staged_extra_shards: Vec<(u64, PathBuf, PathBuf, PathBuf)>,
    staged_bmem: Option<(PathBuf, PathBuf)>,
    manifest_to_write: Option<BmanifestV3>,
    /// Trust tier and domain Bloom of the anchor and then of each extra shard.
    shard_tiers: Vec<(TrustTier, u64)>,
    manifest_generation: u64,
    next_shard_id: u64,
    next_mem_shard_id: u64,
    anchor_renamed: bool,
    extra_renamed: Vec<bool>,
    bmem_renamed: bool,
    manifest_committed: bool,
}

impl AsyncCompactionOutput {
    fn any_committed(&self) -> bool {
        self.anchor_renamed
            || self.bmem_renamed
            || self.manifest_committed
            || self.extra_renamed.iter().any(|&r| r)
    }

    fn cleanup_staged(&self) {
        if !self.anchor_renamed {
            let _ = std::fs::remove_file(&self.staged_anchor.0);
        }
        for (idx, (_, staged_bp, _, _)) in self.staged_extra_shards.iter().enumerate() {
            if !self.extra_renamed.get(idx).copied().unwrap_or(false) {
                let _ = std::fs::remove_file(staged_bp);
            }
        }
        if !self.bmem_renamed {
            if let Some((ref staged_m, _)) = self.staged_bmem {
                let _ = std::fs::remove_file(staged_m);
            }
        }
    }
}

struct PendingCompaction {
    job: Option<CompactionJob>,
    frozen_delta_ids: HashSet<FactId>,
    frozen_turn_count: usize,
    concurrent_tombstones: HashSet<FactId>,
    local_wal_frame_hashes: HashMap<u64, usize>,
    retired_shard_files: Vec<PathBuf>,
    baseline: CompactionDiskBaseline,
    external_conflict: bool,
}

/// Stated relations that conclusions are derived from.
struct DerivationPremises<'a> {
    /// Per shard, each dense id with whether the fact is a code call.
    shards: Vec<Vec<(u32, bool)>>,
    delta: Vec<&'a Fact>,
}

struct LoadedAnchorState {
    shards: Vec<OverlayShard>,
    mem_shards: Vec<OverlayMemoryShard>,
    manifest_sig: Option<FileSig>,
    manifest_generation: u64,
    next_shard_id: u64,
    next_mem_shard_id: u64,
}

fn today_day() -> Day {
    (SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
        / 86_400) as Day
}

/// Dense ids name different facts in different pack generations, so a sidecar with another fact
/// count was written for another generation and says nothing about this one.
fn align_tombstone_to_facts(loaded: Tombstone, num_facts: u32) -> Tombstone {
    if loaded.num_facts == num_facts {
        loaded
    } else {
        Tombstone::new(num_facts)
    }
}

// This heuristic only examines the final clause, so that an earlier
// qualifier does not mask a subsequent assertion. It cannot determine
// the scope of a negation or disambiguate every adjective.
fn has_nonassertive_ja_ending(text: &str) -> bool {
    let body = text.trim_end_matches(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '。' | '．' | '！' | '？' | '…' | '.' | '!' | '?'
                    | '」' | '』' | '）' | ')' | '】' | '］' | ']' | '"' | '\'' | '”' | '’'
            )
    });
    // Remove one final copula, as in との噂だ / との噂です.
    let stem = body
        .strip_suffix("です")
        .or_else(|| body.strip_suffix('だ'))
        .unwrap_or(body);
    if stem.ends_with("らしい") {
        // Lexical i-adjectives ending in らしい (not the hearsay auxiliary).
        const RASHII_ADJECTIVES: &[&str] = &[
            "素晴らしい",
            "すばらしい",
            "新しい",
            "あたらしい",
            "珍しい",
            "めずらしい",
            "愛らしい",
            "あいらしい",
            "誇らしい",
            "ほこらしい",
            "憎らしい",
            "にくらしい",
            "いじらしい",
            "みすぼらしい",
            "わざとらしい",
            "馬鹿らしい",
            "ばからしい",
            "バカらしい",
        ];
        return !RASHII_ADJECTIVES.iter().any(|adj| stem.ends_with(adj));
    }
    [
        "ではない",
        "ではありません",
        "ではありませんでした",
        "ではなかった",
        "ではなさそう",
        "じゃない",
        "じゃありません",
        "じゃありませんでした",
        "じゃなかった",
        "じゃなさそう",
        "かもしれない",
        "かもしれません",
        "かもしれませんでした",
        "かもしれなかった",
        "との噂",
        "だそう",
    ]
    .iter()
    .any(|suffix| stem.ends_with(suffix))
}

/// Whether the statement with these content stems, in text order, is about `subject`: the subject
/// comes before the first predicate word shared with the incoming fact. `Lyon is located in Rhone`
/// mentions `rhone` only as the object.
/// The first word of `text`, when `content_stems` gives it as its parts and the whole name: the
/// stem of the whole name and all the word's stems. `ShardNode8` gives `shardnode8` and `shard`,
/// `node8`, `shardnode8`; `node-8` gives `node8` and `node8`, `node`, `8`. A word split by `.` or
/// `_`, such as `api.example.com`, has no whole-name stem and gives nothing.
fn split_name(text: &str) -> Option<(String, Vec<String>)> {
    let word = text.split_whitespace().find(|w| !content_stems(w).is_empty())?;
    let stems = content_stems(word);
    let joined: String = word
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .collect::<String>()
        .to_ascii_lowercase();
    let whole = crate::text_norm::light_stem(&joined);
    (word.is_ascii() && stems.len() > 1 && stems.contains(&whole)).then_some((whole, stems))
}

/// What an upsert compares with a stored statement to find a conflict.
struct ConflictSignature {
    text: String,
    stems: Vec<String>,
    slot: std::sync::OnceLock<Option<(String, String)>>,
}

impl ConflictSignature {
    fn new(text: String) -> Self {
        Self {
            stems: content_stems(&text),
            text,
            slot: std::sync::OnceLock::new(),
        }
    }

    fn slot(&self) -> Option<&(String, String)> {
        self.slot
            .get_or_init(|| {
                crate::ingest::biba_manifest::BibaConflictTracker::slot_key_for_statement(&self.text)
            })
            .as_ref()
    }

    /// How many of `predicate` the statement shares.
    fn shared_stems(&self, predicate: &HashSet<String>) -> usize {
        predicate.iter().filter(|stem| self.stems.contains(stem)).count()
    }
}

fn is_about_subject(stems: &[String], subject: &str, shared_predicate: &HashSet<String>) -> bool {
    let names_subject =
        |stem: &String| stem == subject || (!subject.is_ascii() && stem.contains(subject));
    let Some(subject_pos) = stems.iter().position(names_subject) else {
        return false;
    };
    stems
        .iter()
        .position(|stem| stem != subject && shared_predicate.contains(stem))
        .is_some_and(|predicate_pos| subject_pos < predicate_pos)
}

fn find_bpack_dense_id(pack: &Bpack, fact_id: FactId) -> Option<u32> {
    let n = pack.num_facts();
    if n == 0 {
        return None;
    }
    let mut lo: u32 = 0;
    let mut hi: u32 = n;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let meta = pack.fact_meta(mid)?;
        if meta.fact_id_hash == fact_id {
            return Some(mid);
        } else if meta.fact_id_hash < fact_id {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    None
}

fn load_shards_for_anchor(
    bpack_path: &Path,
    primary_tomb_path: Option<&Path>,
    reuse_pool: Option<&[OverlayShard]>,
    reuse_mem_pool: Option<&[OverlayMemoryShard]>,
) -> io::Result<LoadedAnchorState> {
    let mpath = manifest_path_for(bpack_path);
    let try_reuse = |sp: &Path| -> io::Result<(std::sync::Arc<Bpack>, Option<FileSig>)> {
        let sig = file_signature(sp);
        if let (Some(pool), Some(cur_sig)) = (reuse_pool, sig) {
            for old in pool {
                if old
                    .bpack_path
                    .as_deref()
                    .is_some_and(|p| paths_refer_to_same_file(p, sp))
                    && old.last_bpack_sig == Some(cur_sig)
                {
                    return Ok((std::sync::Arc::clone(&old.bpack), sig));
                }
            }
        }
        Ok((std::sync::Arc::new(Bpack::open(sp)?), sig))
    };
    let try_reuse_bmem =
        |mp: &Path| -> io::Result<(std::sync::Arc<MappedMemoryPack>, Option<FileSig>)> {
            let sig = file_signature(mp);
            if let (Some(pool), Some(cur_sig)) = (reuse_mem_pool, sig) {
                for old in pool {
                    if old
                        .bmem_path
                        .as_deref()
                        .is_some_and(|p| paths_refer_to_same_file(p, mp))
                        && old.last_bmem_sig == Some(cur_sig)
                    {
                        return Ok((std::sync::Arc::clone(&old.bmem), sig));
                    }
                }
            }
            Ok((std::sync::Arc::new(MappedMemoryPack::open(mp)?), sig))
        };

    if mpath.exists() {
        let manifest = BmanifestV3::load_from_path(&mpath)?;
        let msig = file_signature(&mpath);
        let dir = anchor_parent_dir(bpack_path);
        let mut shards = Vec::with_capacity(manifest.entries.len());
        let mut max_sid = 0u64;

        for (idx, entry) in manifest.entries.iter().enumerate() {
            max_sid = max_sid.max(entry.shard_id);
            let sp = dir.join(&entry.bpack_rel);
            let (bpack, bsig) = try_reuse(&sp)?;
            let nfacts = bpack.num_facts();
            let manifest_tp = if entry.btomb_rel.is_empty() {
                None
            } else {
                Some(dir.join(&entry.btomb_rel))
            };
            let (effective_tp, mirror_tp) = if idx == 0 {
                match (&manifest_tp, primary_tomb_path) {
                    (Some(mtp), Some(ptp)) if !paths_refer_to_same_file(mtp, ptp) => {
                        (Some(mtp.clone()), Some(ptp.to_path_buf()))
                    }
                    (Some(mtp), _) => (Some(mtp.clone()), None),
                    (None, Some(ptp)) => (Some(ptp.to_path_buf()), None),
                    (None, None) => (None, None),
                }
            } else {
                (
                    manifest_tp.clone().or_else(|| {
                        shard_btomb_rel(bpack_path, entry.shard_id)
                            .ok()
                            .map(|r| dir.join(r))
                    }),
                    None,
                )
            };

            let mut tomb = match effective_tp.as_deref() {
                Some(p) if p.exists() => {
                    align_tombstone_to_facts(Tombstone::load_from_path(p)?, nfacts)
                }
                _ => Tombstone::new(nfacts),
            };
            if let Some(ref mtp) = mirror_tp {
                if mtp.exists() {
                    let extra = align_tombstone_to_facts(Tombstone::load_from_path(mtp)?, nfacts);
                    for d in 0..nfacts {
                        if extra.is_dead(d) {
                            tomb.mark_dead(d);
                        }
                    }
                }
            }
            let tsig = effective_tp.as_deref().and_then(file_signature);
            let mtsig = mirror_tp.as_deref().and_then(file_signature);
            shards.push(OverlayShard {
                shard_id: entry.shard_id,
                level: entry.level,
                trust_tier: entry.trust_tier,
                origin_domain_bloom: entry.origin_domain_bloom,
                bpack,
                bpack_path: Some(sp),
                tombstone: tomb,
                tombstone_path: effective_tp,
                mirror_tombstone_path: mirror_tp,
                last_bpack_sig: bsig,
                last_tomb_sig: tsig,
                last_mirror_tomb_sig: mtsig,
                phonetic_index: std::sync::OnceLock::new(),
            });
        }

        let mut mem_shards = Vec::with_capacity(manifest.mem_entries.len().max(1));
        let mut max_msid = 0u64;
        if !manifest.mem_entries.is_empty() {
            for me in &manifest.mem_entries {
                max_msid = max_msid.max(me.mem_shard_id);
                let mp = dir.join(&me.bmem_rel);
                if mp.exists() {
                    let (bmem, bmsig) = try_reuse_bmem(&mp)?;
                    mem_shards.push(OverlayMemoryShard {
                        mem_shard_id: me.mem_shard_id,
                        level: me.level,
                        bmem,
                        bmem_path: Some(mp),
                        last_bmem_sig: bmsig,
                    });
                }
            }
        } else {
            let default_bmem = bmem_path_for(bpack_path);
            if default_bmem.exists() {
                let (bmem, bmsig) = try_reuse_bmem(&default_bmem)?;
                mem_shards.push(OverlayMemoryShard {
                    mem_shard_id: 0,
                    level: 2,
                    bmem,
                    bmem_path: Some(default_bmem),
                    last_bmem_sig: bmsig,
                });
            }
        }

        let next_sid = manifest.next_shard_id.max(max_sid.saturating_add(1));
        let next_msid = manifest
            .next_mem_shard_id
            .max(max_msid.saturating_add(1))
            .max(1);
        Ok(LoadedAnchorState {
            shards,
            mem_shards,
            manifest_sig: msig,
            manifest_generation: manifest.generation,
            next_shard_id: next_sid,
            next_mem_shard_id: next_msid,
        })
    } else {
        let (bpack, bsig) = try_reuse(bpack_path)?;
        let nfacts = bpack.num_facts();
        let tombstone = match primary_tomb_path {
            Some(p) if p.exists() => {
                align_tombstone_to_facts(Tombstone::load_from_path(p)?, nfacts)
            }
            _ => Tombstone::new(nfacts),
        };
        let shard0 = OverlayShard {
            shard_id: 0,
            level: 2,
            trust_tier: TrustTier::L2Verified,
            origin_domain_bloom: 0,
            bpack,
            bpack_path: Some(bpack_path.to_path_buf()),
            tombstone,
            tombstone_path: primary_tomb_path.map(Path::to_path_buf),
            mirror_tombstone_path: None,
            last_bpack_sig: bsig,
            last_tomb_sig: primary_tomb_path.and_then(file_signature),
            last_mirror_tomb_sig: None,
            phonetic_index: std::sync::OnceLock::new(),
        };
        let mut mem_shards = Vec::new();
        let default_bmem = bmem_path_for(bpack_path);
        if default_bmem.exists() {
            let (bmem, bmsig) = try_reuse_bmem(&default_bmem)?;
            mem_shards.push(OverlayMemoryShard {
                mem_shard_id: 0,
                level: 2,
                bmem,
                bmem_path: Some(default_bmem),
                last_bmem_sig: bmsig,
            });
        }
        Ok(LoadedAnchorState {
            shards: vec![shard0],
            mem_shards,
            manifest_sig: None,
            manifest_generation: 0,
            next_shard_id: 1,
            next_mem_shard_id: 1,
        })
    }
}

fn write_bytes_atomic(target: &Path, bytes: &[u8], _tag: &str) -> io::Result<()> {
    crate::bpack::write_atomic_bytes(target, bytes)
}

fn copy_file_atomic_synced(src: &Path, dst: &Path) -> io::Result<()> {
    if let Some(parent) = dst.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let (mut dst_f, tmp) = crate::bpack::create_temp_beside(dst, false)?;
    let copy_res = File::open(src)
        .and_then(|mut src_f| std::io::copy(&mut src_f, &mut dst_f))
        .and_then(|_| dst_f.sync_all());
    drop(dst_f);
    if let Err(e) = copy_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, dst) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    crate::bpack::sync_parent_dir(dst)?;
    Ok(())
}

impl OverlayEngine {
    /// Open an immutable `.bpack` (and any companion `.bmanifest` LSM shard hierarchy)
    /// via `mmap` and attach an optional `.btomb` sidecar.
    pub fn open(bpack_path: &Path, tombstone_path: Option<&Path>) -> io::Result<Self> {
        let _lock = StoreLockGuard::acquire(Some(bpack_path))?;
        Self::open_locked(bpack_path, tombstone_path)
    }

    /// [`Self::open`] for inspection only: neither takes the store lock nor writes any file.
    pub fn open_read_only(bpack_path: &Path, tombstone_path: Option<&Path>) -> io::Result<Self> {
        Self::open_locked(bpack_path, tombstone_path)
    }

    fn open_locked(bpack_path: &Path, tombstone_path: Option<&Path>) -> io::Result<Self> {
        let loaded = load_shards_for_anchor(bpack_path, tombstone_path, None, None)?;
        let mpath = manifest_path_for(bpack_path);
        let default_bmem_sig = file_signature(&bmem_path_for(bpack_path));
        Ok(Self {
            shards: loaded.shards,
            mem_shards: loaded.mem_shards,
            bpack_path: Some(bpack_path.to_path_buf()),
            tombstone_path: tombstone_path.map(Path::to_path_buf),
            manifest_path: Some(mpath),
            last_manifest_sig: loaded.manifest_sig,
            last_default_bmem_sig: default_bmem_sig,
            manifest_generation: loaded.manifest_generation,
            next_shard_id: loaded.next_shard_id,
            next_mem_shard_id: loaded.next_mem_shard_id,
            allowed_trust_mask: TRUST_MASK_VERIFIED_DEFAULT,
            lsm_config: LsmConfig::default(),
            wal_path: None,
            last_wal_ino: 0,
            wal_read_offset: 0,
            auto_compact: None,
            auto_flush_memory: None,
            mem_repo_path: None,
            delta_store: Store::new(),
            delta_index: Index::new(),
            delta_facets: HashMap::new(),
            delta_tiers: HashMap::new(),
            conflict_signatures: HashMap::new(),
            delta_upsert_log: Vec::new(),
            memory: MemoryIndex::new(),
            memory_turn_log: Vec::new(),
            next_delta_salt: 1,
            pending_compaction: None,
            sessions: HashMap::new(),
            peer_mounts: Vec::new(),
            dead_shard_facts: Vec::new(),
            fact_supersedes: HashMap::new(),
            fact_versions: HashMap::new(),
            next_fact_version: 1,
        })
    }

    /// Open `.bpack` (and optional `.bmanifest` shard tree) with `.btomb` and crash-safe `.bwal`.
    /// Any committed records in `wal_path` are replayed deterministically into the live delta
    /// and episodic memory layers; torn trailing records at EOF are truncated cleanly so
    /// subsequent appends remain recoverable.
    pub fn open_with_wal<T: Tokenizer>(
        bpack_path: &Path,
        tombstone_path: Option<&Path>,
        wal_path: Option<&Path>,
        tokenizer: &T,
    ) -> io::Result<Self> {
        let _lock = StoreLockGuard::acquire(Some(bpack_path))?;
        let mut engine = Self::open_locked(bpack_path, tombstone_path)?;
        for shard in &engine.shards {
            if shard.bpack.num_facts() > 0 && !shard.bpack.verify_tokenizer(tokenizer) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "tokenizer '{}' does not match existing pack '{}' tokenizer hash; set {} to the matching .bvocab file, build with `--features tiktoken`, or rebuild the pack",
                        tokenizer.id(),
                        bpack_path.display(),
                        crate::tokenizer::BVOCAB_ENV_VAR
                    ),
                ));
            }
        }
        if let Some(wp) = wal_path {
            if let Some(parent) = wp.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            engine.wal_path = Some(wp.to_path_buf());
            if wp.exists() {
                let consumed = engine.replay_wal_from_offset(wp, 0, tokenizer)?;
                let (_, cur_len) = wal_ino_and_len(wp);
                if consumed < cur_len {
                    let _ = truncate_wal_to(wp, consumed);
                }
                let (ino, _) = wal_ino_and_len(wp);
                engine.last_wal_ino = ino;
                engine.wal_read_offset = consumed;
            }
        }
        engine.refresh_disk_signatures_preserving_wal();
        Ok(engine)
    }

    /// Ensure `bpack_path` exists on disk: if missing, create parent directories and atomically
    /// write a valid empty `.bpack` header + empty index for `tokenizer` under `StoreLockGuard`.
    /// Returns `Ok(true)` if newly created.
    pub fn ensure_bpack_exists<T: Tokenizer>(
        bpack_path: &Path,
        tokenizer: &T,
    ) -> io::Result<bool> {
        if bpack_path.exists() || manifest_path_for(bpack_path).exists() {
            return Ok(false);
        }
        if let Some(parent) = bpack_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let _lock = StoreLockGuard::acquire(Some(bpack_path))?;
        if bpack_path.exists() || manifest_path_for(bpack_path).exists() {
            return Ok(false);
        }
        let empty_store = Store::new();
        let empty_index = Index::new();
        write_bpack(
            bpack_path,
            &empty_store,
            &empty_index,
            tokenizer,
            &BuildOptions::default(),
        )?;
        Ok(true)
    }

    /// Zero-friction open: automatically initializes an empty `.bpack` (and parent directories)
    /// when `bpack_path` does not exist yet, then opens it with optional `.btomb` and `.bwal`.
    pub fn open_or_create_with_wal<T: Tokenizer>(
        bpack_path: &Path,
        tombstone_path: Option<&Path>,
        wal_path: Option<&Path>,
        tokenizer: &T,
    ) -> io::Result<Self> {
        Self::ensure_bpack_exists(bpack_path, tokenizer)?;
        if let Some(tp) = tombstone_path {
            if let Some(parent) = tp.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
        }
        Self::open_with_wal(bpack_path, tombstone_path, wal_path, tokenizer)
    }

    /// Configure automatic `L0 -> L1` shard flush (and logarithmic Size-Tiered Merge) anchored at
    /// `out_path` whenever `delta_store.len() >= max_delta_facts`.
    pub fn set_auto_compact(&mut self, max_delta_facts: usize, out_path: PathBuf) {
        if max_delta_facts > 0 {
            self.auto_compact = Some((max_delta_facts, out_path));
        } else {
            self.auto_compact = None;
        }
    }

    /// Configure 3-tier LSM compaction parameters (`tier_merge_fanout`, `size_tier_ratio`, `max_shard_facts`).
    pub fn set_lsm_config(&mut self, mut cfg: LsmConfig) {
        cfg.tier_merge_fanout = cfg.tier_merge_fanout.max(2);
        cfg.size_tier_ratio = cfg.size_tier_ratio.max(1);
        cfg.max_shard_facts = cfg.max_shard_facts.max(1);
        self.lsm_config = cfg;
    }

    pub fn lsm_config(&self) -> LsmConfig {
        self.lsm_config
    }

    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    pub fn shards(&self) -> &[OverlayShard] {
        &self.shards
    }

    pub fn shard_levels(&self) -> Vec<u8> {
        self.shards.iter().map(|s| s.level).collect()
    }

    /// Record `tier` as the trust tier of the anchor pack.
    pub fn set_base_trust_tier(&mut self, tier: TrustTier) -> io::Result<()> {
        let _lock = StoreLockGuard::acquire(self.lock_anchor_path().as_deref())?;
        let Some(anchor) = self.bpack_path.clone() else {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "the pack has no path"));
        };
        if let Some(base) = self.shards.first_mut() {
            base.trust_tier = tier;
        }
        self.persist_manifest_locked(&anchor)
    }

    pub fn shard_trust_tiers(&self) -> Vec<TrustTier> {
        self.shards.iter().map(|s| s.trust_tier).collect()
    }

    pub fn shard_origin_domain_blooms(&self) -> Vec<u64> {
        self.shards.iter().map(|s| s.origin_domain_bloom).collect()
    }

    pub fn allowed_trust_mask(&self) -> u8 {
        self.allowed_trust_mask
    }

    pub fn set_allowed_trust_mask(&mut self, mask: u8) {
        self.allowed_trust_mask = mask;
    }

    pub fn manifest_path(&self) -> Option<&Path> {
        self.manifest_path.as_deref()
    }

    pub fn manifest_generation(&self) -> u64 {
        self.manifest_generation
    }

    /// Configure automatic `L0 -> L1` `.bmem` v3 shard flush whenever live `self.memory.len() >= max_live_turns`.
    pub fn set_auto_flush_memory(&mut self, max_live_turns: usize) {
        self.auto_flush_memory = (max_live_turns > 0).then_some(max_live_turns);
    }

    pub fn num_memory_shards(&self) -> usize {
        self.mem_shards.len()
    }

    pub fn memory_shards(&self) -> &[OverlayMemoryShard] {
        &self.mem_shards
    }

    pub fn memory_shard_levels(&self) -> Vec<u8> {
        self.mem_shards.iter().map(|m| m.level).collect()
    }

    pub fn mapped_memory_turns(&self) -> usize {
        self.mem_shards.iter().map(OverlayMemoryShard::num_turns).sum()
    }

    pub fn total_memory_turns(&self) -> usize {
        self.mapped_memory_turns() + self.memory.len()
    }

    /// Construct an engine from an already-loaded [`Bpack`] (useful for tests).
    pub fn from_bpack(base: Bpack) -> Self {
        let num_facts = base.num_facts();
        let shard0 = OverlayShard {
            shard_id: 0,
            level: 2,
            trust_tier: TrustTier::L2Verified,
            origin_domain_bloom: 0,
            bpack: std::sync::Arc::new(base),
            bpack_path: None,
            tombstone: Tombstone::new(num_facts),
            tombstone_path: None,
            mirror_tombstone_path: None,
            last_bpack_sig: None,
            last_tomb_sig: None,
            last_mirror_tomb_sig: None,
            phonetic_index: std::sync::OnceLock::new(),
        };
        Self {
            shards: vec![shard0],
            mem_shards: Vec::new(),
            bpack_path: None,
            tombstone_path: None,
            manifest_path: None,
            last_manifest_sig: None,
            last_default_bmem_sig: None,
            manifest_generation: 0,
            next_shard_id: 1,
            next_mem_shard_id: 1,
            allowed_trust_mask: TRUST_MASK_VERIFIED_DEFAULT,
            lsm_config: LsmConfig::default(),
            wal_path: None,
            last_wal_ino: 0,
            wal_read_offset: 0,
            auto_compact: None,
            auto_flush_memory: None,
            mem_repo_path: None,
            delta_store: Store::new(),
            delta_index: Index::new(),
            delta_facets: HashMap::new(),
            delta_tiers: HashMap::new(),
            conflict_signatures: HashMap::new(),
            delta_upsert_log: Vec::new(),
            memory: MemoryIndex::new(),
            memory_turn_log: Vec::new(),
            next_delta_salt: 1,
            pending_compaction: None,
            sessions: HashMap::new(),
            peer_mounts: Vec::new(),
            dead_shard_facts: Vec::new(),
            fact_supersedes: HashMap::new(),
            fact_versions: HashMap::new(),
            next_fact_version: 1,
        }
    }

    pub fn memory(&self) -> &MemoryIndex {
        &self.memory
    }

    pub fn memory_mut(&mut self) -> &mut MemoryIndex {
        &mut self.memory
    }

    pub fn base(&self) -> &Bpack {
        &self.shards[0].bpack
    }

    pub fn bpack_path(&self) -> Option<&Path> {
        self.bpack_path.as_deref()
    }

    fn lock_anchor_path(&self) -> Option<PathBuf> {
        self.bpack_path.clone().or_else(|| self.wal_path.clone())
    }

    fn refresh_disk_signatures_preserving_wal(&mut self) {
        self.last_manifest_sig = self.manifest_path.as_deref().and_then(file_signature);
        self.last_default_bmem_sig = self
            .bpack_path
            .as_deref()
            .map(bmem_path_for)
            .and_then(|p| file_signature(&p));
        for sh in &mut self.shards {
            sh.last_bpack_sig = sh.bpack_path.as_deref().and_then(file_signature);
            sh.refresh_tomb_sigs();
        }
        for ms in &mut self.mem_shards {
            ms.last_bmem_sig = ms.bmem_path.as_deref().and_then(file_signature);
        }
    }

    fn refresh_disk_signatures(&mut self) {
        self.refresh_disk_signatures_preserving_wal();
        if let Some(ref wp) = self.wal_path {
            let (ino, len) = wal_ino_and_len(wp);
            self.last_wal_ino = ino;
            self.wal_read_offset = len;
        }
    }

    fn needs_external_sync(&self) -> bool {
        if let Some(ref mp) = self.manifest_path {
            if file_signature(mp) != self.last_manifest_sig {
                return true;
            }
        }
        if let Some(ref bp) = self.bpack_path {
            if file_signature(&bmem_path_for(bp)) != self.last_default_bmem_sig {
                return true;
            }
        }
        for sh in &self.shards {
            if let Some(ref sp) = sh.bpack_path {
                if file_signature(sp) != sh.last_bpack_sig {
                    return true;
                }
            }
            if let Some(ref tp) = sh.tombstone_path {
                if file_signature(tp) != sh.last_tomb_sig {
                    return true;
                }
            }
            if let Some(ref mtp) = sh.mirror_tombstone_path {
                if sh.tombstone_path.as_deref() != Some(mtp.as_path())
                    && file_signature(mtp) != sh.last_mirror_tomb_sig
                {
                    return true;
                }
            }
        }
        for ms in &self.mem_shards {
            if let Some(ref mp) = ms.bmem_path {
                if file_signature(mp) != ms.last_bmem_sig {
                    return true;
                }
            }
        }
        if let Some(ref wp) = self.wal_path {
            if wal_ino_and_len(wp) != (self.last_wal_ino, self.wal_read_offset) {
                return true;
            }
        }
        false
    }

    /// Synchronize any external updates (`.bwal` appends, per-shard `.btomb` bit flips,
    /// `.bmanifest` L1/L2 `.bpack`/`.bmem` shard flushes, or compaction swaps) committed by sibling processes.
    /// Fast-paths in ~1–3 µs (`stat` only, zero locking) when no external files changed.
    pub fn sync_external_changes<T: Tokenizer>(&mut self, tokenizer: &T) -> io::Result<bool> {
        if self.pending_compaction.is_some() || !self.needs_external_sync() {
            return Ok(false);
        }
        let _lock = StoreLockGuard::acquire(self.lock_anchor_path().as_deref())?;
        self.sync_external_changes_locked(tokenizer)
    }

    fn sync_external_changes_locked<T: Tokenizer>(&mut self, tokenizer: &T) -> io::Result<bool> {
        if self.pending_compaction.is_some() || !self.needs_external_sync() {
            return Ok(false);
        }
        let manifest_changed = self
            .manifest_path
            .as_deref()
            .is_some_and(|mp| file_signature(mp) != self.last_manifest_sig);
        let default_bmem_changed = self
            .bpack_path
            .as_deref()
            .is_some_and(|bp| file_signature(&bmem_path_for(bp)) != self.last_default_bmem_sig);
        let any_bpack_changed = self.shards.iter().any(|sh| {
            sh.bpack_path
                .as_deref()
                .is_some_and(|sp| file_signature(sp) != sh.last_bpack_sig)
        });
        let any_bmem_changed = self.mem_shards.iter().any(|ms| {
            ms.bmem_path
                .as_deref()
                .is_some_and(|mp| file_signature(mp) != ms.last_bmem_sig)
        });
        let (cur_wal_ino, cur_wal_len) = self
            .wal_path
            .as_deref()
            .map(wal_ino_and_len)
            .unwrap_or((0, 0));
        let wal_rotated = self.wal_path.is_some()
            && ((self.wal_read_offset > 0 && cur_wal_ino != self.last_wal_ino)
                || cur_wal_len < self.wal_read_offset);

        if manifest_changed
            || default_bmem_changed
            || any_bpack_changed
            || any_bmem_changed
            || wal_rotated
        {
            if let Some(bp) = self.bpack_path.clone() {
                if bp.exists() || manifest_path_for(&bp).exists() {
                    let loaded = load_shards_for_anchor(
                        &bp,
                        self.tombstone_path.as_deref(),
                        Some(&self.shards),
                        Some(&self.mem_shards),
                    )?;
                    self.shards = loaded.shards;
                    self.mem_shards = loaded.mem_shards;
                    self.last_manifest_sig = loaded.manifest_sig;
                    self.manifest_generation = loaded.manifest_generation;
                    self.next_shard_id = loaded.next_shard_id;
                    self.next_mem_shard_id = loaded.next_mem_shard_id;
                }
            }
            let saved_lex = self.memory.lexicon_clone();
            self.delta_store = Store::new();
            self.delta_index = Index::new();
            self.delta_facets.clear();
            self.delta_tiers.clear();
            self.delta_upsert_log.clear();
            self.memory = MemoryIndex::new();
            self.memory.set_lexicon(saved_lex);
            self.memory_turn_log.clear();
            if let Some(wp) = self.wal_path.clone() {
                if wp.exists() {
                    let consumed = self.replay_wal_from_offset(&wp, 0, tokenizer)?;
                    let (_, post_len) = wal_ino_and_len(&wp);
                    if consumed < post_len {
                        let _ = truncate_wal_to(&wp, consumed);
                    }
                    let (ino, _) = wal_ino_and_len(&wp);
                    self.last_wal_ino = ino;
                    self.wal_read_offset = consumed;
                } else {
                    self.last_wal_ino = 0;
                    self.wal_read_offset = 0;
                }
            }
            self.refresh_disk_signatures_preserving_wal();
            return Ok(true);
        }

        let mut changed = false;
        for sh in &mut self.shards {
            if sh.merge_external_tombstones() {
                changed = true;
            }
        }

        if let Some(wp) = self.wal_path.clone() {
            if wp.exists() && cur_wal_len > self.wal_read_offset {
                let start = if self.wal_read_offset >= 8 {
                    self.wal_read_offset
                } else {
                    0
                };
                let consumed = self.replay_wal_from_offset(&wp, start, tokenizer)?;
                let (_, post_len) = wal_ino_and_len(&wp);
                if consumed < post_len {
                    let _ = truncate_wal_to(&wp, consumed);
                }
                let (ino, _) = wal_ino_and_len(&wp);
                self.last_wal_ino = ino;
                self.wal_read_offset = consumed;
                if let Some(pending) = self.pending_compaction.as_mut() {
                    pending.local_wal_frame_hashes.clear();
                }
                changed = true;
            }
        }
        Ok(changed)
    }

    /// Attach a default Neveremem structural Markdown repository directory for MCP `babelea serve`.
    pub fn set_mem_repo(&mut self, path: PathBuf) {
        self.mem_repo_path = Some(path);
    }

    /// Returns the attached default Neveremem repository directory, if configured.
    pub fn mem_repo(&self) -> Option<&Path> {
        self.mem_repo_path.as_deref()
    }

    /// Attach a secondary `.bpack` shard for cross-shard Multi-Wave Stigmergic Blackboard recall.
    pub fn add_peer_mount(
        &mut self,
        name: impl Into<String>,
        domain: crate::federated::PackDomain,
        engine: OverlayEngine,
    ) {
        self.peer_mounts.push((name.into(), domain, engine));
    }

    /// Locate the live `(shard_idx, dense_id)` containing `fact_id` across all `mmap` shards.
    /// A newer copy, live or dead, shadows older copies of the same or a lower trust tier.
    pub fn find_shard_location(&self, fact_id: FactId) -> Option<(usize, u32)> {
        let mut found = None;
        let mut shadow_tier: Option<TrustTier> = None;
        for (s_idx, sh) in self.shards.iter().enumerate().rev() {
            if shadow_tier.is_some_and(|t| sh.trust_tier <= t) {
                continue;
            }
            let Some(d) = find_bpack_dense_id(&sh.bpack, fact_id) else {
                continue;
            };
            shadow_tier = Some(sh.trust_tier);
            if !sh.tombstone.is_dead(d)
                && sh.bpack.fact_meta_v2(d).is_some_and(|m| !m.is_superseded())
            {
                found = Some((s_idx, d));
            }
        }
        found
    }

    /// Highest trust tier among the live copies of `fact_id`, or `None` when it is not live.
    pub fn fact_trust_tier(&self, fact_id: FactId) -> Option<TrustTier> {
        let live = self
            .delta_store
            .get(fact_id)
            .filter(|f| f.superseded_by.is_none())
            .map(|_| self.delta_tier(fact_id));
        live.max(
            self.find_shard_location(fact_id)
                .map(|(s_idx, _)| self.shards[s_idx].trust_tier),
        )
    }

    /// Returns `true` if `fact_id` is currently live (not superseded/tombstoned) in `delta_store`
    /// or any `.bpack` shard.
    pub fn is_fact_alive(&self, fact_id: FactId) -> bool {
        if let Some(f) = self.delta_store.get(fact_id) {
            return f.superseded_by.is_none();
        }
        self.find_shard_location(fact_id).is_some()
    }

    pub fn tombstone(&self) -> &Tombstone {
        &self.shards[0].tombstone
    }

    pub fn delta_store(&self) -> &Store {
        &self.delta_store
    }

    pub fn stats(&self) -> OverlayStats {
        let mut base_facts: u64 = 0;
        let mut base_dead: usize = 0;
        for sh in &self.shards {
            base_facts += sh.bpack.num_facts() as u64;
            base_dead += sh.tombstone.dead_count();
        }
        let base_live = (base_facts as usize).saturating_sub(base_dead);
        let delta_facts = self.delta_store.active_facts().count();
        OverlayStats {
            base_facts: base_facts.min(u32::MAX as u64) as u32,
            base_dead,
            base_live,
            delta_facts,
            total_live: base_live + delta_facts,
            memory_turns: self.total_memory_turns(),
        }
    }

    /// Binary-search `FactMeta` in Shard 0 (`base`) for `fact_id` (`O(log N)`).
    pub fn find_base_dense_id(&self, fact_id: FactId) -> Option<u32> {
        find_bpack_dense_id(&self.shards[0].bpack, fact_id)
    }

    /// Resolve a pack/facet name to its bitmask across the multi-shard `.bpack` stack.
    pub fn facet_mask_for_pack(&self, pack_name: &str) -> Option<u64> {
        self.shards
            .iter()
            .rev()
            .find_map(|sh| sh.bpack.facet_mask_for_pack(pack_name))
    }

    /// Insert one live fact into the in-memory `L0` delta layer.
    ///
    /// If `supersede_base_fact_id` is provided, the old fact is marked dead across all shards atomically.
    pub fn upsert_fact<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        text: &str,
        pack: &str,
        title: Option<&str>,
        aliases: Vec<(String, String)>,
        supersede_base_fact_id: Option<FactId>,
    ) -> io::Result<Vec<FactId>> {
        let _lock = StoreLockGuard::acquire(self.lock_anchor_path().as_deref())?;
        let _ = self.sync_external_changes_locked(tokenizer)?;
        let ids =
            self.upsert_fact_locked(tokenizer, text, pack, title, aliases, supersede_base_fact_id)?;
        self.retract_shard_conclusions_locked(tokenizer)?;
        Ok(ids)
    }

    fn upsert_fact_locked<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        text: &str,
        pack: &str,
        title: Option<&str>,
        aliases: Vec<(String, String)>,
        supersede_base_fact_id: Option<FactId>,
    ) -> io::Result<Vec<FactId>> {
        self.upsert_fact_with_tier_locked(
            tokenizer,
            text,
            pack,
            title,
            aliases,
            supersede_base_fact_id,
            TrustTier::L2Verified,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn upsert_fact_with_tier_locked<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        text: &str,
        pack: &str,
        title: Option<&str>,
        aliases: Vec<(String, String)>,
        supersede_base_fact_id: Option<FactId>,
        trust_tier: TrustTier,
    ) -> io::Result<Vec<FactId>> {
        let raw = RawFact {
            statement: text.to_string(),
            source_span: (0, 0),
            aliases,
            title: title.map(str::to_string),
            ..Default::default()
        };
        self.upsert_raw_fact_with_tier_locked(
            tokenizer,
            raw,
            pack,
            supersede_base_fact_id,
            trust_tier,
        )
    }

    fn upsert_raw_fact_with_tier_locked<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        raw: RawFact,
        pack: &str,
        supersede_base_fact_id: Option<FactId>,
        trust_tier: TrustTier,
    ) -> io::Result<Vec<FactId>> {
        if let Some(old_id) = supersede_base_fact_id {
            self.tombstone_fact_locked(old_id)?;
        }
        let day = today_day();
        let wal_text = raw.statement.clone();
        let wal_title = raw.title.clone();
        let wal_aliases = raw.aliases.clone();
        let wal_relation = raw.relation.clone();
        let wal_extra_relations = raw.extra_relations.clone();
        let wal_typed_edges = raw.typed_edges.clone();
        let ids = self.upsert_raw_fact_internal_with_tier(tokenizer, raw, pack, day, trust_tier);
        if let Some(old_id) = supersede_base_fact_id {
            self.next_fact_version = self.next_fact_version.saturating_add(1);
            let ver = self.next_fact_version;
            for &new_id in ids.iter().filter(|&&id| id != old_id) {
                self.fact_supersedes.insert(new_id, old_id);
                self.fact_versions.insert(new_id, ver);
            }
        }
        if let Some(pending) = self.pending_compaction.as_mut() {
            // Re-inserting an ID during background compaction (e.g. `refresh_file_facts`)
            // supersedes any earlier frozen snapshot or tombstone for that ID.
            for &id in &ids {
                pending.frozen_delta_ids.remove(&id);
                pending.concurrent_tombstones.remove(&id);
            }
        }
        if let Some(wp) = self.wal_path.clone() {
            let wal_entry = WalUpsertEntry {
                ids: Vec::new(),
                day,
                pack: pack.to_string(),
                title: wal_title.clone(),
                aliases: wal_aliases.clone(),
                text: wal_text.clone(),
                trust_tier,
                relation: wal_relation,
                extra_relations: wal_extra_relations,
                typed_edges: wal_typed_edges,
            };
            append_wal_upsert_entry(&wp, &wal_entry)?;
            if let Some(pending) = self.pending_compaction.as_mut() {
                let h = fnv1a(&build_upsert_wal_frame(&wal_entry));
                *pending.local_wal_frame_hashes.entry(h).or_insert(0) += 1;
            }
        }
        if self.pending_compaction.is_none() {
            self.refresh_disk_signatures();
        }
        self.maybe_auto_compact_locked(tokenizer)?;
        Ok(ids)
    }

    fn upsert_raw_fact_internal_with_tier<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        raw: RawFact,
        pack: &str,
        day: Day,
        trust_tier: TrustTier,
    ) -> Vec<FactId> {
        let saved_title = raw.title.clone();
        let saved_aliases = raw.aliases.clone();
        let saved_text = raw.statement.clone();
        let saved_relation = raw.relation.clone();
        let saved_extra_relations = raw.extra_relations.clone();
        let saved_typed_edges = raw.typed_edges.clone();
        let tiers = &self.delta_tiers;
        let tier_of = |id: FactId| tiers.get(&id).copied().unwrap_or(trust_tier);
        let ids = ingest_raw_facts_guarded(
            &mut self.delta_store,
            &mut self.delta_index,
            tokenizer,
            &[raw],
            pack,
            day,
            &|newer, older| {
                evaluate_biba_write(tier_of(newer), tier_of(older)) == BibaResolution::Supersede
            },
        );
        let facet_bit = self.facet_mask_for_pack(pack).unwrap_or(u64::MAX);
        for &id in &ids {
            self.delta_facets.insert(id, facet_bit);
            let shard_tier = self
                .find_shard_location(id)
                .map(|(s_idx, _)| self.shards[s_idx].trust_tier);
            let tier = Some(trust_tier).max(shard_tier).max(self.delta_tiers.get(&id).copied());
            self.delta_tiers.extend(tier.map(|tier| (id, tier)));
        }
        if ids.iter().any(|&id| self.is_live_premise(id)) {
            self.refresh_derived_tiers();
        }
        if !ids.is_empty() {
            self.delta_upsert_log.push(WalUpsertEntry {
                ids: ids.clone(),
                day,
                pack: pack.to_string(),
                title: saved_title,
                aliases: saved_aliases,
                text: saved_text,
                trust_tier,
                relation: saved_relation,
                extra_relations: saved_extra_relations,
                typed_edges: saved_typed_edges,
            });
        }
        self.next_delta_salt = self.next_delta_salt.wrapping_add(1);
        ids
    }

    /// Whether `fact_id` is a live relation, the only kind of fact that conclusions are derived from.
    fn is_live_premise(&self, fact_id: FactId) -> bool {
        self.delta_store.get(fact_id).is_some_and(|f| f.relation.is_some())
    }

    /// Give every live conclusion the tier of the weakest premise of its best derivation.
    fn refresh_derived_tiers(&mut self) {
        let conclusions: HashMap<FactId, &[Vec<FactId>]> = self
            .delta_store
            .active_facts()
            .filter(|f| !f.derived_from.is_empty())
            .map(|f| (f.id, f.derived_from.as_slice()))
            .collect();
        let mut tiers: HashMap<FactId, TrustTier> = HashMap::new();
        loop {
            let mut changed = false;
            for (&id, &paths) in &conclusions {
                let premise_tier = |p: &FactId| {
                    if conclusions.contains_key(p) {
                        tiers.get(p).copied()
                    } else {
                        self.fact_trust_tier(*p)
                    }
                };
                // `None` (a premise without a tier yet) sorts below every tier.
                let best = paths
                    .iter()
                    .filter_map(|path| path.iter().map(premise_tier).min().flatten())
                    .max();
                if best > tiers.get(&id).copied() {
                    tiers.extend(best.map(|tier| (id, tier)));
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        self.delta_tiers.extend(tiers);
    }

    fn conflict_signature(
        &mut self,
        fact_id: FactId,
        text: impl FnOnce() -> String,
    ) -> std::sync::Arc<ConflictSignature> {
        const MAX_SHARD_SIGNATURES: usize = 4096;
        if self.conflict_signatures.len() > self.delta_store.len() * 2 + MAX_SHARD_SIGNATURES {
            let store = &self.delta_store;
            self.conflict_signatures.retain(|&id, _| store.get(id).is_some());
        }
        let signature = self
            .conflict_signatures
            .entry(fact_id)
            .or_insert_with(|| std::sync::Arc::new(ConflictSignature::new(text())));
        std::sync::Arc::clone(signature)
    }

    /// The live facts of `delta_store` in the order of their ids.
    fn delta_conflict_signatures<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
    ) -> Vec<(FactId, std::sync::Arc<ConflictSignature>)> {
        for f in self.delta_store.active_facts() {
            self.conflict_signatures.entry(f.id).or_insert_with(|| {
                std::sync::Arc::new(ConflictSignature::new(tokenizer.decode(&f.block.tokens)))
            });
        }
        let mut signatures: Vec<_> = self
            .delta_store
            .active_facts()
            .map(|f| (f.id, std::sync::Arc::clone(&self.conflict_signatures[&f.id])))
            .collect();
        signatures.sort_unstable_by_key(|&(id, _)| id);
        signatures
    }

    /// Insert a live fact and automatically tombstone older live facts across all `.bpack` shards
    /// and `delta_store` sharing the same primary entity and predicate stems.
    /// Skip the similarity-based deletion for certain Japanese negative
    /// and tentative endings. The new statement is still stored.
    pub fn upsert_fact_auto_supersede<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        text: &str,
        pack: &str,
        title: Option<&str>,
        aliases: Vec<(String, String)>,
    ) -> io::Result<(Vec<FactId>, Vec<FactId>)> {
        let _lock = StoreLockGuard::acquire(self.lock_anchor_path().as_deref())?;
        let _ = self.sync_external_changes_locked(tokenizer)?;
        if has_nonassertive_ja_ending(text) {
            let ids = self.upsert_fact_locked(tokenizer, text, pack, title, aliases, None)?;
            return Ok((ids, Vec::new()));
        }
        let day = today_day();
        let ordered_stems = content_stems(text);
        let new_stems: HashSet<String> = ordered_stems.iter().cloned().collect();
        let name = split_name(text);
        let mut subject_anchors: Vec<String> = Vec::new();
        if let Some(first_stem) = name.as_ref().map(|(whole, _)| whole).or(ordered_stems.first()) {
            subject_anchors.push(first_stem.clone());
        }
        for e in extract_entities(text, tokenizer) {
            let low = e.surface.to_ascii_lowercase();
            if !subject_anchors.contains(&low) {
                subject_anchors.push(low);
            }
        }

        let mut superseded = Vec::new();
        if let Some(primary_ent) = subject_anchors.first() {
            let mut ent_stems: HashSet<String> = content_stems(primary_ent).into_iter().collect();
            ent_stems.extend(name.iter().flat_map(|(_, stems)| stems.iter().cloned()));
            let pred_stems: HashSet<String> = new_stems.difference(&ent_stems).cloned().collect();
            let q_toks = tokenizer.encode_text(text);
            let mut cand_locs: Vec<(usize, u32, FactId)> = {
                let shard_refs: Vec<(&Bpack, Option<&Tombstone>)> = self
                    .shards
                    .iter()
                    .map(|s| (s.bpack.as_ref(), Some(&s.tombstone)))
                    .collect();
                let (cand_hits, _) =
                    search_multi_shard_block_max_wand(&shard_refs, &q_toks, None, 16);
                cand_hits
                    .into_iter()
                    .map(|h| (h.shard_idx, h.dense_id, h.fact_id))
                    .collect()
            };
            let total_shard_facts: u64 =
                self.shards.iter().map(|s| s.bpack.num_facts() as u64).sum();
            if cand_locs.is_empty() && total_shard_facts <= 64 {
                for (s_idx, sh) in self.shards.iter().enumerate() {
                    for d in 0..sh.bpack.num_facts() {
                        if !sh.tombstone.is_dead(d) {
                            if let Some(m) = sh.bpack.fact_meta(d) {
                                cand_locs.push((s_idx, d, m.fact_id_hash));
                            }
                        }
                    }
                }
            }
            for (s_idx, dense_id, fact_id) in cand_locs {
                let (recorded_at, base_toks) = {
                    let sh = &self.shards[s_idx];
                    let Some(meta) = sh.bpack.fact_meta(dense_id) else {
                        continue;
                    };
                    (meta.recorded_at, sh.bpack.fact_tokens(dense_id))
                };
                if (recorded_at as i64) > day {
                    continue;
                }
                let base = self.conflict_signature(fact_id, || tokenizer.decode(&base_toks));
                if base.text.trim().eq_ignore_ascii_case(text.trim())
                    || !is_about_subject(&base.stems, primary_ent, &pred_stems)
                {
                    continue;
                }
                let shared_pred = base.shared_stems(&pred_stems);
                if shared_pred >= 1
                    && (shared_pred * 2 >= pred_stems.len().min(4))
                    && evaluate_biba_write(
                        TrustTier::L2Verified,
                        self.fact_trust_tier(fact_id).unwrap_or(self.shards[s_idx].trust_tier),
                    )
                        == BibaResolution::Supersede
                    && !relations_coexist(&base.text, text)
                {
                    self.tombstone_fact_locked(fact_id)?;
                    superseded.push(fact_id);
                }
            }

            for (dfid, stored) in self.delta_conflict_signatures(tokenizer) {
                if stored.text.trim().eq_ignore_ascii_case(text.trim())
                    || !is_about_subject(&stored.stems, primary_ent, &pred_stems)
                {
                    continue;
                }
                let shared_pred = stored.shared_stems(&pred_stems);
                let existing_tier =
                    self.fact_trust_tier(dfid).unwrap_or(TrustTier::L2Verified);
                if shared_pred >= 1
                    && (shared_pred * 2 >= pred_stems.len().min(4))
                    && evaluate_biba_write(TrustTier::L2Verified, existing_tier)
                        == BibaResolution::Supersede
                    && !relations_coexist(&stored.text, text)
                {
                    self.tombstone_fact_locked(dfid)?;
                    superseded.push(dfid);
                }
            }
        }

        let ids = self.upsert_fact_locked(tokenizer, text, pack, title, aliases, None)?;
        if !superseded.is_empty() {
            self.next_fact_version = self.next_fact_version.saturating_add(1);
            let ver = self.next_fact_version;
            let primary_old = superseded[0];
            for &new_id in &ids {
                self.fact_supersedes.insert(new_id, primary_old);
                self.fact_versions.insert(new_id, ver);
            }
        }
        self.retract_shard_conclusions_locked(tokenizer)?;
        Ok((ids, superseded))
    }

    /// Insert a fact under Phase 6A / Phase 12 Biba integrity & `IngestGate` quarantine policy:
    /// - For `incoming_tier <= TrustTier::L0Staging` (`L0Untrusted`): runs `IngestGate` data-only
    ///   quarantine (`quarantine_untrusted_statement`) to strip HTML and reject embedded imperative /
    ///   prompt-injection directives.
    /// - Evaluates [`evaluate_biba_write`] against all conflicting live facts in both `.bpack`
    ///   shards and `delta_store`: `L0Untrusted` can NEVER overwrite or tombstone `L2Verified` /
    ///   `L3Sovereign` facts (`0.0%` overwrite rate).
    pub fn upsert_fact_with_biba_policy<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        text: &str,
        pack: &str,
        title: Option<&str>,
        aliases: Vec<(String, String)>,
        incoming_tier: TrustTier,
    ) -> io::Result<BibaUpsertReport> {
        self.upsert_fact_with_biba_policy_options(
            tokenizer,
            text,
            pack,
            title,
            aliases,
            incoming_tier,
            true,
        )
    }

    /// Same as [`Self::upsert_fact_with_biba_policy`], with explicit control over whether
    /// equal-or-higher trust writes auto-supersede conflicting existing facts (`allow_supersede`).
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_fact_with_biba_policy_options<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        text: &str,
        pack: &str,
        title: Option<&str>,
        aliases: Vec<(String, String)>,
        incoming_tier: TrustTier,
        allow_supersede: bool,
    ) -> io::Result<BibaUpsertReport> {
        self.upsert_fact_superseding(
            tokenizer,
            text,
            pack,
            title,
            aliases,
            Some(incoming_tier),
            allow_supersede,
            None,
        )
    }

    /// Same as [`Self::upsert_fact_with_biba_policy_options`], optionally replacing one named fact.
    ///
    /// Without an `incoming_tier` the statement passes the `IngestGate` quarantine and takes the
    /// tier of the live fact it replaces, at most [`TrustTier::L2Verified`], or
    /// [`TrustTier::L0Staging`] when it replaces none. A named fact of a higher tier than the
    /// statement is protected and stays live.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_fact_superseding<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        text: &str,
        pack: &str,
        title: Option<&str>,
        aliases: Vec<(String, String)>,
        incoming_tier: Option<TrustTier>,
        allow_supersede: bool,
        supersede_fact_id: Option<FactId>,
    ) -> io::Result<BibaUpsertReport> {
        use crate::ingest::biba_manifest::BibaConflictTracker;
        use crate::ingest::ingest_gate::{quarantine_untrusted_statement, QuarantineVerdict};

        let gated = incoming_tier.is_none_or(|t| t <= TrustTier::L0Staging);
        let report_tier = incoming_tier.unwrap_or(TrustTier::L0Staging);
        if report_tier == TrustTier::ColdArchive {
            return Ok(BibaUpsertReport {
                trust_tier: report_tier,
                ..BibaUpsertReport::default()
            });
        }

        let is_directive = |t: &str| {
            matches!(quarantine_untrusted_statement(t), QuarantineVerdict::QuarantinedDirective { .. })
        };
        let effective_text = if gated {
            match quarantine_untrusted_statement(text) {
                QuarantineVerdict::CleanData(clean) if !title.is_some_and(is_directive) => clean,
                _ => {
                    return Ok(BibaUpsertReport {
                        quarantined_directive: true,
                        trust_tier: report_tier,
                        ..BibaUpsertReport::default()
                    });
                }
            }
        } else {
            text.trim().to_string()
        };

        if effective_text.is_empty() {
            return Ok(BibaUpsertReport {
                trust_tier: report_tier,
                ..BibaUpsertReport::default()
            });
        }

        let _lock = StoreLockGuard::acquire(self.lock_anchor_path().as_deref())?;
        let _ = self.sync_external_changes_locked(tokenizer)?;

        let target = supersede_fact_id.and_then(|id| Some((id, self.fact_trust_tier(id)?)));
        let incoming_tier = incoming_tier.unwrap_or_else(|| {
            target.map_or(TrustTier::L0Staging, |(_, tier)| {
                tier.clamp(TrustTier::L0Staging, TrustTier::L2Verified)
            })
        });

        let day = today_day();
        // Stored facts are normalized at ingest, so conflicts are matched on the same form.
        let match_text = crate::normalize::normalize_text(&effective_text, day);
        let own_id = crate::fact::fact_id_for_source(
            &tokenizer.encode_fact(&match_text),
            pack,
            title,
        );
        if self.fact_trust_tier(own_id) > Some(incoming_tier) {
            return Ok(BibaUpsertReport {
                fact_ids: vec![own_id],
                trust_tier: incoming_tier,
                ..BibaUpsertReport::default()
            });
        }
        let incoming_slot = BibaConflictTracker::slot_key_for_statement(&match_text);
        let ordered_stems = content_stems(&match_text);
        let new_stems: HashSet<String> = ordered_stems.iter().cloned().collect();
        let name = split_name(&match_text);
        let mut subject_anchors: Vec<String> = Vec::new();
        if let Some(first_stem) = name.as_ref().map(|(whole, _)| whole).or(ordered_stems.first()) {
            subject_anchors.push(first_stem.clone());
        }
        for e in extract_entities(&match_text, tokenizer) {
            let low = e.surface.to_ascii_lowercase();
            if !subject_anchors.contains(&low) {
                subject_anchors.push(low);
            }
        }

        let mut superseded_ids = Vec::new();
        let mut protected_ids = Vec::new();
        let mut disputed_fork = false;
        let mut replaced_id = None;
        let nonassertive_ja = has_nonassertive_ja_ending(&match_text);

        let subject_and_predicate = subject_anchors.first().map(|primary_ent| {
            let mut ent_stems: HashSet<String> = content_stems(primary_ent).into_iter().collect();
            ent_stems.extend(name.iter().flat_map(|(_, stems)| stems.iter().cloned()));
            let pred_stems: HashSet<String> = new_stems.difference(&ent_stems).cloned().collect();
            (primary_ent, pred_stems)
        });
        let conflicts_with = |existing: &ConflictSignature| -> bool {
            if existing.text.trim().eq_ignore_ascii_case(match_text.trim()) {
                return false;
            }
            if incoming_slot.is_some() && existing.slot() == incoming_slot.as_ref() {
                return true;
            }
            if let Some((primary_ent, pred_stems)) = &subject_and_predicate {
                if is_about_subject(&existing.stems, primary_ent, pred_stems) {
                    let shared_pred = existing.shared_stems(pred_stems);
                    if shared_pred >= 1 && (shared_pred * 2 >= pred_stems.len().min(4)) {
                        return true;
                    }
                }
            }
            false
        };

        if let Some((old_id, old_tier)) = target {
            if incoming_tier >= old_tier {
                replaced_id = Some(old_id).filter(|&id| id != own_id);
            } else {
                disputed_fork = true;
                protected_ids.push(old_id);
            }
        }

        // 1. Check all live facts in .bpack shards
        let q_toks = tokenizer.encode_text(&match_text);
        let mut cand_locs: Vec<(usize, u32, FactId)> = {
            let shard_refs: Vec<(&Bpack, Option<&Tombstone>)> = self
                .shards
                .iter()
                .map(|s| (s.bpack.as_ref(), Some(&s.tombstone)))
                .collect();
            let (cand_hits, _) =
                search_multi_shard_block_max_wand(&shard_refs, &q_toks, None, 24);
            cand_hits
                .into_iter()
                .map(|h| (h.shard_idx, h.dense_id, h.fact_id))
                .collect()
        };
        let total_shard_facts: u64 = self.shards.iter().map(|s| s.bpack.num_facts() as u64).sum();
        if total_shard_facts <= 256 {
            let mut seen_fids: HashSet<FactId> = cand_locs.iter().map(|&(_, _, fid)| fid).collect();
            for (s_idx, sh) in self.shards.iter().enumerate() {
                for d in 0..sh.bpack.num_facts() {
                    if !sh.tombstone.is_dead(d) {
                        if let Some(m) = sh.bpack.fact_meta(d) {
                            if seen_fids.insert(m.fact_id_hash) {
                                cand_locs.push((s_idx, d, m.fact_id_hash));
                            }
                        }
                    }
                }
            }
        }

        for (s_idx, dense_id, fact_id) in cand_locs {
            if target.is_some_and(|(old_id, _)| old_id == fact_id) {
                continue;
            }
            let (recorded_at, base_toks, shard_tier) = {
                let sh = &self.shards[s_idx];
                let Some(meta) = sh.bpack.fact_meta(dense_id) else {
                    continue;
                };
                (meta.recorded_at, sh.bpack.fact_tokens(dense_id), sh.trust_tier)
            };
            let existing_tier = self.fact_trust_tier(fact_id).unwrap_or(shard_tier);
            if (recorded_at as i64) > day {
                continue;
            }
            let base = self.conflict_signature(fact_id, || tokenizer.decode(&base_toks));
            if !conflicts_with(&base) {
                continue;
            }
            match evaluate_biba_write(incoming_tier, existing_tier) {
                BibaResolution::Supersede
                    if allow_supersede
                        && !nonassertive_ja
                        && !relations_coexist(&base.text, &match_text) =>
                {
                    self.tombstone_fact_locked(fact_id)?;
                    superseded_ids.push(fact_id);
                }
                BibaResolution::Supersede => {}
                BibaResolution::DisputedFork | BibaResolution::Retain => {
                    disputed_fork = true;
                    protected_ids.push(fact_id);
                }
            }
        }

        // 2. Check all live facts in delta_store
        let delta_conflicts: Vec<_> = self
            .delta_conflict_signatures(tokenizer)
            .into_iter()
            .filter(|(id, stored)| {
                target.is_none_or(|(old_id, _)| old_id != *id) && conflicts_with(stored)
            })
            .map(|(id, stored)| {
                (id, stored, self.fact_trust_tier(id).unwrap_or(TrustTier::L2Verified))
            })
            .collect();
        for (dfid, stored, existing_tier) in delta_conflicts {
            match evaluate_biba_write(incoming_tier, existing_tier) {
                BibaResolution::Supersede
                    if allow_supersede
                        && !nonassertive_ja
                        && !relations_coexist(&stored.text, &match_text) =>
                {
                    self.tombstone_fact_locked(dfid)?;
                    superseded_ids.push(dfid);
                }
                BibaResolution::Supersede => {}
                BibaResolution::DisputedFork | BibaResolution::Retain => {
                    disputed_fork = true;
                    protected_ids.push(dfid);
                }
            }
        }

        // Biba quarantine: an L0Untrusted claim that conflicts with an existing higher-trust
        // fact is quarantined as a DISPUTED_BY conflict fork and NEVER overwrites or pollutes L2/L3.
        if disputed_fork && incoming_tier <= TrustTier::L0Staging {
            return Ok(BibaUpsertReport {
                fact_ids: Vec::new(),
                superseded_ids,
                protected_ids,
                quarantined_directive: false,
                disputed_fork: true,
                trust_tier: incoming_tier,
            });
        }

        if let Some(old_id) = replaced_id {
            self.tombstone_fact_locked(old_id)?;
            superseded_ids.insert(0, old_id);
        }

        let ids = self.upsert_fact_with_tier_locked(
            tokenizer,
            &effective_text,
            pack,
            title,
            aliases,
            None,
            incoming_tier,
        )?;
        if !superseded_ids.is_empty() {
            self.next_fact_version = self.next_fact_version.saturating_add(1);
            let ver = self.next_fact_version;
            let primary_old = superseded_ids[0];
            for &new_id in &ids {
                self.fact_supersedes.insert(new_id, primary_old);
                self.fact_versions.insert(new_id, ver);
            }
        }
        self.retract_shard_conclusions_locked(tokenizer)?;
        Ok(BibaUpsertReport {
            fact_ids: ids,
            superseded_ids,
            protected_ids,
            quarantined_directive: false,
            disputed_fork,
            trust_tier: incoming_tier,
        })
    }

    /// Append one conversational turn into the live `L0` [`MemoryIndex`] (and `.bwal` if attached),
    /// automatically flushing to an immutable `L1` `.bmem` v3 `mmap` shard if `auto_flush_memory` is reached.
    pub fn append_memory_turn<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        session_id: impl Into<String>,
        turn_id: impl Into<String>,
        day: Day,
        text: &str,
    ) -> io::Result<usize> {
        let _lock = StoreLockGuard::acquire(self.lock_anchor_path().as_deref())?;
        let _ = self.sync_external_changes_locked(tokenizer)?;
        let sid = session_id.into();
        let tid = turn_id.into();
        let global_ord = self.mapped_memory_turns()
            + self
                .memory
                .add_turn(tokenizer, sid.clone(), tid.clone(), day, text);
        let turn_entry = WalTurnEntry {
            day,
            session_id: sid.clone(),
            turn_id: tid.clone(),
            text: text.to_string(),
        };
        if let Some(wp) = &self.wal_path {
            append_wal_memory_turn(wp, day, &sid, &tid, text)?;
            if let Some(pending) = self.pending_compaction.as_mut() {
                let h = fnv1a(&build_turn_wal_frame(&turn_entry));
                *pending.local_wal_frame_hashes.entry(h).or_insert(0) += 1;
            }
        }
        self.memory_turn_log.push(turn_entry);
        if self.pending_compaction.is_none() {
            self.refresh_disk_signatures();
            if let (Some(max_turns), Some(anchor)) =
                (self.auto_flush_memory, self.bpack_path.clone())
            {
                if self.memory.len() >= max_turns {
                    self.flush_memory_to_lsm_locked(tokenizer, &anchor)?;
                }
            }
        }
        Ok(global_ord)
    }

    /// Retrieve and pack conversational memory turns across all `mmap` `.bmem` v3 shards + live `L0`
    /// `MemoryIndex` within an exact token budget, returning shard Bloom pruning diagnostics.
    pub fn memory_pack_with_stats<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query: &str,
        query_day: Option<Day>,
        cfg: &MemoryConfig,
    ) -> (MemoryPack, MultiShardMemoryStats) {
        if self.mem_shards.is_empty() {
            let p = self
                .memory
                .retrieve_and_pack_at(tokenizer, query, query_day, cfg);
            let st = MultiShardMemoryStats {
                shards_evaluated: 0,
                shards_bloom_pruned: 0,
                sparse_turns_scored: p.hits.len(),
            };
            return (p, st);
        }
        let refs: Vec<&MappedMemoryPack> =
            self.mem_shards.iter().map(|m| m.bmem.as_ref()).collect();
        retrieve_and_pack_multi_shard(&refs, &self.memory, tokenizer, query, query_day, cfg)
    }

    /// Retrieve and pack conversational memory turns within an exact token budget.
    pub fn memory_pack<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query: &str,
        query_day: Option<Day>,
        cfg: &MemoryConfig,
    ) -> MemoryPack {
        self.memory_pack_with_stats(tokenizer, query, query_day, cfg).0
    }

    /// Unified semantic (`.bpack` shards + delta) + episodic (`.bmem` shards + `MemoryIndex`) pack
    /// within one exact `budget_tokens` cap. If either side produces fewer tokens than its share,
    /// the unused budget is automatically redistributed to the other side.
    #[allow(clippy::too_many_arguments)]
    pub fn hybrid_pack<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query: &str,
        query_day: Option<Day>,
        anchors: &[String],
        facet_filter: Option<u64>,
        budget_tokens: usize,
        memory_ratio: f64,
    ) -> HybridPack {
        let ratio = memory_ratio.clamp(0.0, 1.0);
        let mem_budget = if self.total_memory_turns() == 0 {
            0
        } else {
            ((budget_tokens as f64) * ratio).round() as usize
        };
        let mem_cfg = MemoryConfig {
            budget_tokens: mem_budget,
            ..MemoryConfig::default()
        };
        let memory_pack = if mem_budget > 0 {
            self.memory_pack(tokenizer, query, query_day, &mem_cfg)
        } else {
            MemoryPack {
                hits: Vec::new(),
                tokens: Vec::new(),
                total_tokens: 0,
            }
        };

        let delim_cost = if memory_pack.total_tokens > 0 { 1 } else { 0 };
        let know_budget = budget_tokens.saturating_sub(memory_pack.total_tokens + delim_cost);
        let (hits, stats) = self.search(tokenizer, query, anchors, facet_filter, 32);
        let knowledge_pack = self.pack_hits(tokenizer, &hits, know_budget, 0.0, stats);

        let mut tokens = Vec::with_capacity(budget_tokens.min(4096));
        tokens.extend_from_slice(&knowledge_pack.tokens);
        if !tokens.is_empty() && !memory_pack.tokens.is_empty() {
            tokens.push(tokenizer.delimiter());
        }
        tokens.extend_from_slice(&memory_pack.tokens);
        if tokens.len() > budget_tokens {
            tokens.truncate(budget_tokens);
        }
        let text = tokenizer.decode(&tokens);
        let total_tokens = tokens.len();
        HybridPack {
            knowledge_pack,
            memory_pack,
            tokens,
            text,
            total_tokens,
        }
    }

    /// Unified semantic + episodic pack with conflict-safe [`crate::text_norm::DedupSignature`]
    /// near-duplicate suppression.
    #[allow(clippy::too_many_arguments)]
    pub fn hybrid_pack_dedup<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query: &str,
        query_day: Option<Day>,
        anchors: &[String],
        facet_filter: Option<u64>,
        budget_tokens: usize,
        memory_ratio: f64,
        dedup_threshold: f64,
    ) -> HybridPack {
        let ratio = memory_ratio.clamp(0.0, 1.0);
        let mem_budget = if self.total_memory_turns() == 0 {
            0
        } else {
            ((budget_tokens as f64) * ratio).round() as usize
        };
        let mem_cfg = MemoryConfig {
            budget_tokens: mem_budget,
            ..MemoryConfig::default()
        };
        let memory_pack = if mem_budget > 0 {
            self.memory_pack(tokenizer, query, query_day, &mem_cfg)
        } else {
            MemoryPack {
                hits: Vec::new(),
                tokens: Vec::new(),
                total_tokens: 0,
            }
        };

        let delim_cost = if memory_pack.total_tokens > 0 { 1 } else { 0 };
        let know_budget = budget_tokens.saturating_sub(memory_pack.total_tokens + delim_cost);
        let (hits, stats) = self.search(tokenizer, query, anchors, facet_filter, 32);
        let knowledge_pack =
            self.pack_hits_dedup(tokenizer, &hits, know_budget, 0.0, dedup_threshold, stats);

        let mut tokens = Vec::with_capacity(budget_tokens.min(4096));
        tokens.extend_from_slice(&knowledge_pack.tokens);
        if !tokens.is_empty() && !memory_pack.tokens.is_empty() {
            tokens.push(tokenizer.delimiter());
        }
        tokens.extend_from_slice(&memory_pack.tokens);
        if tokens.len() > budget_tokens {
            tokens.truncate(budget_tokens);
        }
        let text = tokenizer.decode(&tokens);
        let total_tokens = tokens.len();
        HybridPack {
            knowledge_pack,
            memory_pack,
            tokens,
            text,
            total_tokens,
        }
    }

    fn maybe_auto_compact_locked<T: Tokenizer>(&mut self, tokenizer: &T) -> io::Result<()> {
        if self.pending_compaction.is_some() {
            return Ok(());
        }
        if let Some((threshold, out_path)) = self.auto_compact.clone() {
            if self.delta_store.len() >= threshold {
                self.flush_delta_to_lsm_locked(tokenizer, &out_path)?;
            }
        }
        Ok(())
    }

    fn replay_wal_from_offset<T: Tokenizer>(
        &mut self,
        wal_path: &Path,
        start_offset: u64,
        tokenizer: &T,
    ) -> io::Result<u64> {
        use std::io::{BufReader, Seek, SeekFrom};

        let file = File::open(wal_path)?;
        let file_len = file.metadata()?.len();
        if file_len < 8 {
            return Ok(0);
        }
        let mut reader = BufReader::new(file);
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        if magic != BWAL_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid BWAL magic header in {}", wal_path.display()),
            ));
        }
        let mut pos = start_offset.max(8);
        if pos > file_len {
            return Ok(file_len);
        }
        reader.seek(SeekFrom::Start(pos))?;
        let mut record = Vec::new();
        while pos + 5 <= file_len {
            let mut head = [0u8; 5];
            reader.read_exact(&mut head)?;
            let tag = head[0];
            let payload_len = u32::from_le_bytes([head[1], head[2], head[3], head[4]]);
            let rec_end = pos + 5 + u64::from(payload_len) + 8;
            if rec_end > file_len {
                break;
            }
            record.clear();
            record.push(tag);
            reader.by_ref().take(u64::from(payload_len)).read_to_end(&mut record)?;
            let mut stored_crc = [0u8; 8];
            reader.read_exact(&mut stored_crc)?;
            if fnv1a(&record) != u64::from_le_bytes(stored_crc) {
                break;
            }
            let payload = &record[1..];
            pos = rec_end;

            match tag {
                WAL_TAG_UPSERT | WAL_TAG_UPSERT_V2 | WAL_TAG_UPSERT_V3 => {
                    const MIN_ALIAS_BYTES: usize = 8; // 2 x u32 length prefixes
                    const MIN_REL_EDGE_BYTES: usize = 10; // u8 kind + 2 x u32 + u8 has_label
                    const MIN_TYPED_EDGE_BYTES: usize = 12; // u8 kind + 2 x u32 + u8 has_label + u16 flags

                    let parsed = (|| -> Option<(TrustTier, i64, String, RawFact)> {
                        let mut p = 0usize;
                        let replayed_tier = if tag == WAL_TAG_UPSERT_V2 || tag == WAL_TAG_UPSERT_V3 {
                            TrustTier::from_u8(read_u8(payload, &mut p)?)
                                .unwrap_or(TrustTier::L0Staging)
                        } else {
                            TrustTier::L2Verified
                        };
                        let day = read_i64(payload, &mut p)?;
                        let pack = read_str(payload, &mut p)?;
                        let has_title = read_u8(payload, &mut p)?;
                        let title = if has_title != 0 {
                            Some(read_str(payload, &mut p)?)
                        } else {
                            None
                        };
                        let text = read_str(payload, &mut p)?;
                        let mut aliases = Vec::new();
                        if tag == WAL_TAG_UPSERT_V3 || p < payload.len() {
                            let na = read_u32(payload, &mut p)? as usize;
                            let rem = payload.len().saturating_sub(p);
                            if na > rem / MIN_ALIAS_BYTES {
                                return None;
                            }
                            aliases.reserve(na);
                            for _ in 0..na {
                                let s = read_str(payload, &mut p)?;
                                let a = read_str(payload, &mut p)?;
                                aliases.push((s, a));
                            }
                        }
                        let mut relation = None;
                        let mut extra_relations = Vec::new();
                        let mut typed_edges = Vec::new();
                        if tag == WAL_TAG_UPSERT_V3 {
                            let has_rel = read_u8(payload, &mut p)?;
                            if has_rel != 0 {
                                relation = Some(read_wal_relation_edge(payload, &mut p)?);
                            }
                            let ne = read_u32(payload, &mut p)? as usize;
                            let rem = payload.len().saturating_sub(p);
                            if ne > rem / MIN_REL_EDGE_BYTES {
                                return None;
                            }
                            extra_relations.reserve(ne);
                            for _ in 0..ne {
                                extra_relations.push(read_wal_relation_edge(payload, &mut p)?);
                            }
                            let nt = read_u32(payload, &mut p)? as usize;
                            let rem = payload.len().saturating_sub(p);
                            if nt > rem / MIN_TYPED_EDGE_BYTES {
                                return None;
                            }
                            typed_edges.reserve(nt);
                            for _ in 0..nt {
                                typed_edges.push(read_wal_typed_edge(payload, &mut p)?);
                            }
                        }
                        Some((
                            replayed_tier,
                            day,
                            pack,
                            RawFact {
                                statement: text,
                                source_span: (0, 0),
                                aliases,
                                title,
                                relation,
                                extra_relations,
                                typed_edges,
                            },
                        ))
                    })();

                    if let Some((replayed_tier, day, pack, raw)) = parsed {
                        let ids = self.upsert_raw_fact_internal_with_tier(
                            tokenizer,
                            raw,
                            &pack,
                            day,
                            replayed_tier,
                        );
                        if let Some(pending) = self.pending_compaction.as_mut() {
                            for &id in &ids {
                                pending.frozen_delta_ids.remove(&id);
                                pending.concurrent_tombstones.remove(&id);
                            }
                        }
                    }
                }
                WAL_TAG_TOMBSTONE => {
                    let mut p = 0usize;
                    if let Some(fid) = read_u64(payload, &mut p) {
                        let is_premise = self.is_live_premise(fid);
                        for sh in &mut self.shards {
                            if let Some(dense_id) = find_bpack_dense_id(&sh.bpack, fid) {
                                sh.tombstone.mark_dead(dense_id);
                                self.dead_shard_facts.push(fid);
                            }
                        }
                        self.remove_delta_fact(fid);
                        if let Some(pending) = self.pending_compaction.as_mut() {
                            pending.concurrent_tombstones.insert(fid);
                        }
                        if is_premise {
                            self.refresh_derived_tiers();
                        }
                    }
                }
                WAL_TAG_MEMORY_TURN => {
                    let mut p = 0usize;
                    if let (Some(day), Some(sid), Some(tid), Some(text)) = (
                        read_i64(payload, &mut p),
                        read_str(payload, &mut p),
                        read_str(payload, &mut p),
                        read_str(payload, &mut p),
                    ) {
                        self.memory
                            .add_turn(tokenizer, sid.clone(), tid.clone(), day, &text);
                        self.memory_turn_log.push(WalTurnEntry {
                            day,
                            session_id: sid,
                            turn_id: tid,
                            text,
                        });
                    }
                }
                // A record type of a newer version: skip it, the ones after it are still valid.
                _ => {}
            }
        }
        Ok(pos)
    }

    /// File-level incremental AST/source refresh across all `.bpack` shards and live delta.
    pub fn refresh_file_facts<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        file_path: &str,
        pack: &str,
        new_facts: &[String],
    ) -> io::Result<(usize, usize)> {
        let raws: Vec<RawFact> = new_facts
            .iter()
            .map(|text| RawFact {
                statement: text.clone(),
                source_span: (0, 0),
                aliases: Vec::new(),
                title: Some(file_path.to_string()),
                ..Default::default()
            })
            .collect();
        self.refresh_file_raw_facts(tokenizer, file_path, pack, &raws)
    }

    /// File-level incremental AST/source refresh across all `.bpack` shards and live delta,
    /// preserving each [`RawFact`]'s `aliases`, `title`, and `source_span` metadata.
    pub fn refresh_file_raw_facts<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        file_path: &str,
        pack: &str,
        new_facts: &[RawFact],
    ) -> io::Result<(usize, usize)> {
        self.refresh_file_raw_facts_with_tier(
            tokenizer,
            file_path,
            pack,
            new_facts,
            TrustTier::L2Verified,
        )
    }

    fn refresh_file_raw_facts_with_tier<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        file_path: &str,
        pack: &str,
        new_facts: &[RawFact],
        trust_tier: TrustTier,
    ) -> io::Result<(usize, usize)> {
        let _lock = StoreLockGuard::acquire(self.lock_anchor_path().as_deref())?;
        let _ = self.sync_external_changes_locked(tokenizer)?;
        let mut to_remove: Vec<FactId> = Vec::new();
        for sh in &self.shards {
            for d in 0..sh.bpack.num_facts() {
                if !sh.tombstone.is_dead(d) && sh.bpack.fact_title(d) == Some(file_path) {
                    if let Some(m) = sh.bpack.fact_meta(d) {
                        to_remove.push(m.fact_id_hash);
                    }
                }
            }
        }
        for fact in self.delta_store.all_facts() {
            if fact.source.title.as_deref() == Some(file_path) {
                to_remove.push(fact.id);
            }
        }
        let counts = self.replace_source_locked(
            tokenizer,
            file_path,
            pack,
            to_remove,
            new_facts.iter().cloned(),
            trust_tier,
        )?;
        self.retract_shard_conclusions_locked(tokenizer)?;
        Ok(counts)
    }

    /// Refresh distinct source files in order, using each path as both pack
    /// name and title. Supplied titles must match the path. An empty
    /// replacement deletes the file. As with sequential refreshes, a
    /// failure can leave earlier files applied. The loader must not reenter
    /// the store because it runs under the store lock for large batches.
    pub fn refresh_source_files<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        paths: &[&str],
        load: impl FnMut(&str) -> io::Result<Vec<RawFact>>,
    ) -> io::Result<()> {
        self.refresh_source_files_with_tier(tokenizer, paths, TrustTier::L2Verified, load)
    }

    /// [`Self::refresh_source_files`] for sources of `trust_tier`.
    pub fn refresh_source_files_with_tier<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        paths: &[&str],
        trust_tier: TrustTier,
        mut load: impl FnMut(&str) -> io::Result<Vec<RawFact>>,
    ) -> io::Result<()> {
        // The precomputed removal lists are valid only if an earlier file
        // cannot insert facts under a later file's title.
        let mut load = |path: &str| {
            let raws = load(path)?;
            if raws
                .iter()
                .any(|r| r.title.as_deref().is_some_and(|t| t != path))
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("source title does not match {path}"),
                ));
            }
            Ok(raws)
        };
        let mut by_title: HashMap<&str, Vec<FactId>> =
            paths.iter().map(|&path| (path, Vec::new())).collect();
        if by_title.len() != paths.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "duplicate source path",
            ));
        }
        // Scan directly for small edits or when an automatic flush could
        // change shard membership between files.
        if paths.len() < 4 || self.auto_compact.is_some() {
            for &path in paths {
                let raws = load(path)?;
                self.refresh_file_raw_facts_with_tier(tokenizer, path, path, &raws, trust_tier)?;
            }
            return Ok(());
        }

        let _lock = StoreLockGuard::acquire(self.lock_anchor_path().as_deref())?;
        self.sync_external_changes_locked(tokenizer)?;
        // Index only requested titles, after replaying sibling writes. The
        // index cannot outlive the lock, so it never needs invalidation.
        for sh in &self.shards {
            for d in 0..sh.bpack.num_facts() {
                if sh.tombstone.is_dead(d) {
                    continue;
                }
                if let Some(ids) = sh.bpack.fact_title(d).and_then(|t| by_title.get_mut(t)) {
                    if let Some(meta) = sh.bpack.fact_meta(d) {
                        ids.push(meta.fact_id_hash);
                    }
                }
            }
        }
        for fact in self.delta_store.all_facts() {
            if let Some(ids) = fact
                .source
                .title
                .as_deref()
                .and_then(|t| by_title.get_mut(t))
            {
                ids.push(fact.id);
            }
        }
        for &path in paths {
            let raws = load(path)?;
            let old = by_title.remove(path).unwrap();
            self.replace_source_locked(tokenizer, path, path, old, raws, trust_tier)?;
        }
        self.retract_shard_conclusions_locked(tokenizer)
    }

    fn replace_source_locked<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        file_path: &str,
        pack: &str,
        to_remove: Vec<FactId>,
        new_facts: impl IntoIterator<Item = RawFact>,
        trust_tier: TrustTier,
    ) -> io::Result<(usize, usize)> {
        let mut removed = 0usize;
        for fid in to_remove {
            if self.tombstone_fact_locked(fid)? {
                removed += 1;
            }
        }
        let mut inserted = 0usize;
        for mut raw in new_facts {
            raw.title.get_or_insert_with(|| file_path.to_owned());
            inserted += self
                .upsert_raw_fact_with_tier_locked(tokenizer, raw, pack, None, trust_tier)?
                .len();
        }
        Ok((removed, inserted))
    }

    /// Synchronize any external `.bmanifest`/`.bpack`/`.btomb`/`.bwal` changes under the store
    /// lock before tombstoning `fact_id`.
    pub fn tombstone_fact_synced<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        fact_id: FactId,
    ) -> io::Result<bool> {
        let _lock = StoreLockGuard::acquire(self.lock_anchor_path().as_deref())?;
        let _ = self.sync_external_changes_locked(tokenizer)?;
        let res = self.tombstone_fact_locked(fact_id)?;
        self.retract_shard_conclusions_locked(tokenizer)?;
        for sh in &mut self.shards {
            sh.refresh_tomb_sigs();
        }
        if self.pending_compaction.is_none() {
            if let Some(ref wp) = self.wal_path {
                let (ino, len) = wal_ino_and_len(wp);
                self.last_wal_ino = ino;
                self.wal_read_offset = len;
            }
        }
        Ok(res)
    }

    /// [`Self::tombstone_fact_synced`] on behalf of a caller of `caller_tier`. A live fact of a
    /// higher tier is reported in `protected_ids` and stays live.
    pub fn tombstone_fact_with_biba_policy<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        fact_id: FactId,
        caller_tier: TrustTier,
    ) -> io::Result<BibaUpsertReport> {
        let mut report = BibaUpsertReport {
            trust_tier: caller_tier,
            ..BibaUpsertReport::default()
        };
        {
            let _lock = StoreLockGuard::acquire(self.lock_anchor_path().as_deref())?;
            let _ = self.sync_external_changes_locked(tokenizer)?;
        }
        if self.fact_trust_tier(fact_id) > Some(caller_tier) {
            report.protected_ids.push(fact_id);
        } else if self.tombstone_fact_synced(tokenizer, fact_id)? {
            report.superseded_ids.push(fact_id);
        }
        Ok(report)
    }

    /// Mark a fact dead across any `.bpack` shard(s) containing it or remove it from `delta_store`.
    /// Conclusions flushed to a shard are retracted by the next operation that takes a tokenizer;
    /// [`Self::tombstone_fact_synced`] retracts them at once.
    pub fn tombstone_fact(&mut self, fact_id: FactId) -> io::Result<bool> {
        let _lock = StoreLockGuard::acquire(self.lock_anchor_path().as_deref())?;
        if self.pending_compaction.is_none() {
            let manifest_changed = self
                .manifest_path
                .as_deref()
                .is_some_and(|mp| file_signature(mp) != self.last_manifest_sig);
            let any_bpack_changed = self.shards.iter().any(|sh| {
                sh.bpack_path
                    .as_deref()
                    .is_some_and(|sp| file_signature(sp) != sh.last_bpack_sig)
            });
            if manifest_changed || any_bpack_changed {
                if let Some(bp) = self.bpack_path.clone() {
                    if bp.exists() || manifest_path_for(&bp).exists() {
                        let loaded = load_shards_for_anchor(
                            &bp,
                            self.tombstone_path.as_deref(),
                            Some(&self.shards),
                            Some(&self.mem_shards),
                        )?;
                        self.shards = loaded.shards;
                        self.mem_shards = loaded.mem_shards;
                        self.last_manifest_sig = loaded.manifest_sig;
                        self.manifest_generation = loaded.manifest_generation;
                        self.next_shard_id = loaded.next_shard_id;
                        self.next_mem_shard_id = loaded.next_mem_shard_id;
                    }
                }
            }
        }
        let mut external_tomb_changed = false;
        for sh in &mut self.shards {
            if sh.merge_external_tombstones() {
                external_tomb_changed = true;
            }
        }
        if external_tomb_changed {
            if let Some(pending) = self.pending_compaction.as_mut() {
                pending.external_conflict = true;
            }
        }
        // Track whether sibling WAL bytes were already pending before our write so
        // we never advance `wal_read_offset` past un-replayed sibling records.
        let wal_synced_before = match &self.wal_path {
            Some(wp) => wal_ino_and_len(wp) == (self.last_wal_ino, self.wal_read_offset),
            None => true,
        };
        let res = self.tombstone_fact_locked(fact_id)?;
        if !res && !wal_synced_before {
            if let Some(pending) = self.pending_compaction.as_mut() {
                pending.concurrent_tombstones.insert(fact_id);
            }
            if let Some(wp) = &self.wal_path {
                append_wal_tombstone(wp, fact_id)?;
                if let Some(pending) = self.pending_compaction.as_mut() {
                    let h = fnv1a(&build_tombstone_wal_frame(fact_id));
                    *pending.local_wal_frame_hashes.entry(h).or_insert(0) += 1;
                }
            }
        }
        for sh in &mut self.shards {
            sh.refresh_tomb_sigs();
        }
        if wal_synced_before && self.pending_compaction.is_none() {
            if let Some(ref wp) = self.wal_path {
                let (ino, len) = wal_ino_and_len(wp);
                self.last_wal_ino = ino;
                self.wal_read_offset = len;
            }
        }
        Ok(res)
    }

    fn tombstone_fact_locked(&mut self, fact_id: FactId) -> io::Result<bool> {
        let is_premise = self.is_live_premise(fact_id);
        let mut touched = false;
        let anchor_clone = self.bpack_path.clone();
        let mut saved_tombs: Vec<(PathBuf, Option<FileSig>, Option<FileSig>)> = Vec::new();
        for (idx, sh) in self.shards.iter_mut().enumerate() {
            if let Some(dense_id) = find_bpack_dense_id(&sh.bpack, fact_id) {
                if !sh.tombstone.is_dead(dense_id) {
                    sh.tombstone.mark_dead(dense_id);
                    touched = true;
                    if !sh.bpack.is_fact_derived(dense_id) {
                        self.dead_shard_facts.push(fact_id);
                    }
                    if sh.tombstone_path.is_none() && idx > 0 {
                        if let Some(ref anc) = anchor_clone {
                            if let Ok(rel) = shard_btomb_rel(anc, sh.shard_id) {
                                sh.tombstone_path = Some(anchor_parent_dir(anc).join(rel));
                            }
                        }
                    }
                    if let Some(ref path) = sh.tombstone_path {
                        let pre_sig = file_signature(path);
                        sh.tombstone.save_to_path(path)?;
                        saved_tombs.push((path.clone(), pre_sig, file_signature(path)));
                    }
                    if let Some(ref mpath) = sh.mirror_tombstone_path {
                        if sh.tombstone_path.as_deref() != Some(mpath.as_path()) {
                            let pre_sig = file_signature(mpath);
                            sh.tombstone.save_to_path(mpath)?;
                            saved_tombs.push((mpath.clone(), pre_sig, file_signature(mpath)));
                        }
                    }
                }
            }
        }
        if !saved_tombs.is_empty() {
            if let Some(pending) = self.pending_compaction.as_mut() {
                for (path, pre_sig, post_sig) in saved_tombs {
                    if let Some((_, expected)) =
                        pending.baseline.tomb_sigs.iter_mut().find(|(p, _)| p == &path)
                    {
                        if *expected == pre_sig {
                            *expected = post_sig;
                        } else {
                            pending.external_conflict = true;
                        }
                    }
                }
            }
        }
        touched |= self.remove_delta_fact(fact_id);
        if touched {
            if let Some(pending) = self.pending_compaction.as_mut() {
                pending.concurrent_tombstones.insert(fact_id);
            }
            if let Some(wp) = &self.wal_path {
                append_wal_tombstone(wp, fact_id)?;
                if let Some(pending) = self.pending_compaction.as_mut() {
                    let h = fnv1a(&build_tombstone_wal_frame(fact_id));
                    *pending.local_wal_frame_hashes.entry(h).or_insert(0) += 1;
                }
            }
        }
        if touched {
            self.fact_supersedes.remove(&fact_id);
            self.fact_versions.remove(&fact_id);
        }
        if is_premise {
            self.refresh_derived_tiers();
        }
        Ok(touched)
    }

    /// Mark dead the flushed conclusions that no longer follow, at the tier of their shard, once
    /// the premises in `dead_shard_facts` are gone.
    fn retract_shard_conclusions_locked<T: Tokenizer>(&mut self, tokenizer: &T) -> io::Result<()> {
        let dead_ids = std::mem::take(&mut self.dead_shard_facts);
        if dead_ids.is_empty() {
            return Ok(());
        }
        let mut subjects = HashSet::new();
        let mut objects = HashSet::new();
        let mut before: Vec<(std::sync::Arc<Bpack>, Tombstone)> = Vec::new();
        for sh in &self.shards {
            let mut tombstone = sh.tombstone.clone();
            let dead: HashSet<u32> = dead_ids
                .iter()
                .filter_map(|&id| find_bpack_dense_id(&sh.bpack, id))
                .collect();
            for &d in &dead {
                tombstone.revive(d);
            }
            if !dead.is_empty() {
                for edge in sh.bpack.all_relation_edges(None) {
                    if edge.is_forward()
                        && edge.prose_kind().is_some()
                        && dead.contains(&edge.fact_dense_id)
                    {
                        subjects.insert(edge.src_entity_hash);
                        objects.insert(edge.dst_entity_hash);
                    }
                }
            }
            before.push((std::sync::Arc::clone(&sh.bpack), tombstone));
        }
        let has_conclusions = self.shards.iter().any(|sh| {
            (0..sh.bpack.num_facts())
                .any(|d| sh.bpack.is_fact_derived(d) && !sh.tombstone.is_dead(d))
        });
        if subjects.is_empty() || !has_conclusions {
            return Ok(());
        }
        self.extend_with_delta_relations(&mut subjects, &mut objects);
        let premises = Self::collect_derivation_premises(&before, &subjects, &objects);
        let after: Vec<Vec<u32>> = premises
            .iter()
            .zip(&self.shards)
            .map(|(ds, sh)| ds.iter().copied().filter(|&d| !sh.tombstone.is_dead(d)).collect())
            .collect();
        let standing: HashMap<FactId, TrustTier> = self
            .derive_across_shards(tokenizer, &before, &after)
            .into_iter()
            .map(|(f, tier)| (f.id, tier))
            .collect();
        for (fact, _) in self.derive_across_shards(tokenizer, &before, &premises) {
            let tier = standing.get(&fact.id).copied();
            let is_stale = self.shards.iter().any(|sh| {
                Some(sh.trust_tier) > tier
                    && find_bpack_dense_id(&sh.bpack, fact.id)
                        .is_some_and(|d| sh.bpack.is_fact_derived(d) && !sh.tombstone.is_dead(d))
            });
            if is_stale {
                self.tombstone_fact_locked(fact.id)?;
            }
        }
        Ok(())
    }

    /// Remove a live fact and the conclusions that have no premises left without it.
    /// Returns whether the fact was live.
    fn remove_delta_fact(&mut self, fact_id: FactId) -> bool {
        self.remove_delta_upsert_id(fact_id);
        let Some(fact) = self.delta_store.remove(fact_id) else {
            return false;
        };
        self.delta_index.remove(&fact);
        let mut removed = vec![fact_id];
        if fact.relation.is_some() {
            let conclusions: Vec<FactId> = self
                .delta_store
                .all_facts()
                .filter(|f| !f.derived_from.is_empty())
                .map(|f| f.id)
                .collect();
            crate::derive::retract_derived(
                &mut self.delta_store,
                &mut self.delta_index,
                &HashSet::from([fact_id]),
            );
            removed.extend(
                conclusions.into_iter().filter(|&id| self.delta_store.get(id).is_none()),
            );
        }
        for id in removed {
            self.delta_facets.remove(&id);
            self.delta_tiers.remove(&id);
            // A compaction in flight may already have packed the fact.
            if let Some(pending) = self.pending_compaction.as_mut() {
                pending.concurrent_tombstones.insert(id);
            }
        }
        true
    }

    fn remove_delta_upsert_id(&mut self, fact_id: FactId) {
        for entry in &mut self.delta_upsert_log {
            entry.ids.retain(|&id| id != fact_id);
        }
        self.delta_upsert_log.retain(|e| !e.ids.is_empty());
    }

    /// Persist Shard 0's `.btomb` sidecar to `path`.
    pub fn save_tombstone(&self, path: &Path) -> io::Result<()> {
        self.shards[0].tombstone.save_to_path(path)
    }

    /// Fetch the raw token sequence for any [`OverlayHit`] without re-tokenizing.
    pub fn hit_tokens(&self, hit: &OverlayHit) -> Vec<TokenId> {
        match hit.source {
            OverlaySource::Base { dense_id } => self
                .shards
                .first()
                .map(|s| s.bpack.fact_tokens(dense_id))
                .unwrap_or_default(),
            OverlaySource::Shard {
                shard_idx,
                dense_id,
            } => self
                .shards
                .get(shard_idx as usize)
                .map(|s| s.bpack.fact_tokens(dense_id))
                .unwrap_or_default(),
            OverlaySource::Delta => self
                .delta_store
                .get(hit.fact_id)
                .map(|f| f.block.tokens.clone())
                .unwrap_or_default(),
        }
    }

    /// Decode one hit's text via `tokenizer`.
    pub fn hit_text<T: Tokenizer>(&self, tokenizer: &T, hit: &OverlayHit) -> String {
        if hit.source == OverlaySource::Delta {
            let tokens = self
                .delta_store
                .get(hit.fact_id)
                .map(|fact| fact.block.tokens.as_slice())
                .unwrap_or_default();
            return tokenizer.decode(tokens);
        }
        tokenizer.decode(&self.hit_tokens(hit))
    }

    /// Merged deterministic search across permitted `.bpack` shards (filtered by
    /// `self.allowed_trust_mask()` + 64-Kbit Shard Bloom pruning + Unified Global IDF +
    /// Shared-Theta Multi-Shard Block-Max WAND) and `delta_index` (`L0`).
    pub fn search<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query_text: &str,
        anchor_texts: &[String],
        facet_filter: Option<u64>,
        top_k: usize,
    ) -> (Vec<OverlayHit>, OverlaySearchStats) {
        self.search_with_trust_mask(
            tokenizer,
            query_text,
            anchor_texts,
            facet_filter,
            self.allowed_trust_mask,
            top_k,
        )
    }

    /// Merged deterministic search across `.bpack` shards whose [`TrustTier`] satisfies
    /// `allowed_trust_mask` (plus live `delta_index` when active tiers are enabled).
    pub fn search_with_trust_mask<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query_text: &str,
        anchor_texts: &[String],
        facet_filter: Option<u64>,
        allowed_trust_mask: u8,
        top_k: usize,
    ) -> (Vec<OverlayHit>, OverlaySearchStats) {
        let t0 = Instant::now();
        if top_k == 0 || allowed_trust_mask == 0 || query_text.trim().is_empty() {
            return (Vec::new(), OverlaySearchStats::default());
        }

        let query_tokens = tokenizer.encode_text(query_text);
        let anchor_seqs: Vec<Vec<TokenId>> = anchor_texts
            .iter()
            .map(|a| tokenizer.encode_text(a))
            .filter(|s| !s.is_empty())
            .collect();

        let base_k = if anchor_seqs.is_empty() {
            top_k
        } else {
            (top_k * 2).max(32)
        };
        let trusted_shards: Vec<(TrustTier, &Bpack, Option<&Tombstone>)> = self
            .shards
            .iter()
            .map(|s| (s.trust_tier, s.bpack.as_ref(), Some(&s.tombstone)))
            .collect();
        let (shard_hits, mstats) = search_trusted_shards_block_max_wand(
            &trusted_shards,
            allowed_trust_mask,
            &query_tokens,
            facet_filter,
            base_k,
        );

        let mut merged: HashMap<FactId, OverlayHit> = HashMap::new();
        for h in shard_hits {
            let mut score = h.score;
            let mut anchor_matched = false;
            if !anchor_seqs.is_empty() {
                let toks = self.shards[h.shard_idx].bpack.fact_tokens(h.dense_id);
                let matched_anchors = anchor_seqs
                    .iter()
                    .filter(|seq| crate::retrieve::contains_sequence(&toks, seq))
                    .count();
                if matched_anchors > 0 {
                    anchor_matched = true;
                    score += (matched_anchors as f64) * 4.0;
                }
            }
            merged.insert(
                h.fact_id,
                OverlayHit {
                    fact_id: h.fact_id,
                    source: make_shard_source(h.shard_idx, h.dense_id),
                    score,
                    anchor_matched,
                },
            );
        }

        // 2) Live L0 Delta layer: unified Global-IDF scoring across permitted shards + delta.
        let mut delta_candidates = 0usize;
        let allowed_shard_indices: Vec<usize> = self
            .shards
            .iter()
            .enumerate()
            .filter_map(|(idx, s)| {
                shard_matches_trust_mask(s.trust_tier, allowed_trust_mask).then_some(idx)
            })
            .collect();
        let global_base_docs: u64 = allowed_shard_indices
            .iter()
            .map(|&idx| {
                let s = &self.shards[idx];
                s.bpack
                    .doc_count()
                    .saturating_sub(s.tombstone.dead_count() as u64)
            })
            .sum();
        if !self.delta_store.is_empty() {
            let mut uniq_q = query_tokens.clone();
            uniq_q.sort_unstable();
            uniq_q.dedup();
            let total_docs = (global_base_docs + self.delta_store.len() as u64).max(2) as f64;

            let mut delta_scores: HashMap<FactId, f64> = HashMap::new();
            for &tok in &uniq_q {
                if let Some(fids) = self.delta_index.postings.get(&tok) {
                    let base_s = if allowed_shard_indices.len() == 1 {
                        self.shards[allowed_shard_indices[0]]
                            .bpack
                            .token_surprisal(tok)
                    } else if global_base_docs == 0 {
                        0.0
                    } else {
                        let g_df: u64 = allowed_shard_indices
                            .iter()
                            .map(|&idx| self.shards[idx].bpack.token_df(tok) as u64)
                            .sum();
                        if g_df > 0 {
                            (global_base_docs.max(g_df) as f64 / g_df as f64).log2()
                        } else {
                            (global_base_docs as f64 + 1.0).log2()
                        }
                    };
                    let w = if base_s > 0.0 {
                        base_s
                    } else {
                        (total_docs / (fids.len().max(1) as f64)).log2().max(0.5)
                    };
                    for &fid in fids {
                        let fact_tier = self.delta_tier(fid);
                        if !shard_matches_trust_mask(fact_tier, allowed_trust_mask) {
                            continue;
                        }
                        if self
                            .delta_store
                            .get(fid)
                            .is_some_and(|f| f.superseded_by.is_none())
                        {
                            *delta_scores.entry(fid).or_insert(0.0) += w;
                        }
                    }
                }
            }

            // Pass empty anchors here because uniform `+4.0 * matched_anchors` boost
            // is applied once below for both shard and L0 delta hits.
            let (delta_scored, _) = candidates_for_query(
                &self.delta_store,
                &self.delta_index,
                tokenizer,
                query_text,
                &[],
                (top_k * 2).max(32),
            );
            for (fid, s) in delta_scored {
                let fact_tier = self.delta_tier(fid);
                if !shard_matches_trust_mask(fact_tier, allowed_trust_mask) {
                    continue;
                }
                if !self
                    .delta_store
                    .get(fid)
                    .is_some_and(|f| f.superseded_by.is_none())
                {
                    continue;
                }
                let entry = delta_scores.entry(fid).or_insert(0.0);
                if s > *entry {
                    *entry = s;
                }
            }

            delta_candidates = delta_scores.len();
            for (fid, mut score) in delta_scores {
                if let Some(mask) = facet_filter {
                    let fbits = self.delta_facets.get(&fid).copied().unwrap_or(u64::MAX);
                    if (fbits & mask) == 0 {
                        continue;
                    }
                }
                let mut anchor_matched = false;
                if !anchor_seqs.is_empty() {
                    if let Some(fact) = self.delta_store.get(fid) {
                        let matched_anchors = anchor_seqs
                            .iter()
                            .filter(|seq| crate::retrieve::contains_sequence(&fact.block.tokens, seq))
                            .count();
                        if matched_anchors > 0 {
                            anchor_matched = true;
                            score += (matched_anchors as f64) * 4.0;
                        }
                    }
                }
                merged.insert(
                    fid,
                    OverlayHit {
                        fact_id: fid,
                        source: OverlaySource::Delta,
                        score,
                        anchor_matched,
                    },
                );
            }
        }

        // 3) Zero-dictionary Cross-Script Katakana <-> ASCII Metaphone Bridge with Shard Bloom pruning.
        // Suppress phonetic fallback for query terms that already have exact lexical matches in top hits.
        let raw_q_phon = crate::reasoning::extract_phonetic_tokens(query_text);
        let q_phon = if !raw_q_phon.is_empty()
            && !merged.is_empty()
            && !crate::reasoning::phonetic_bridge_disabled()
        {
            let mut lex_top: Vec<&OverlayHit> = merged.values().collect();
            lex_top.sort_by(|a, b| b.score.total_cmp(&a.score));
            let lex_texts: Vec<String> = lex_top
                .into_iter()
                .take(top_k.max(8))
                .map(|h| self.hit_text(tokenizer, h))
                .collect();
            crate::reasoning::filter_phonetic_tokens_for_lexical_matches(
                query_text,
                &raw_q_phon,
                &lex_texts,
            )
        } else {
            raw_q_phon
        };
        if !q_phon.is_empty() && !crate::reasoning::phonetic_bridge_disabled() {
            let allowed_phon_refs: Vec<(&Bpack, Option<&Tombstone>)> = allowed_shard_indices
                .iter()
                .map(|&idx| {
                    let s = &self.shards[idx];
                    (s.bpack.as_ref(), Some(&s.tombstone))
                })
                .collect();
            if !allowed_phon_refs.is_empty()
                && allowed_shard_indices
                    .iter()
                    .all(|&idx| self.shards[idx].bpack.has_phonetic_index())
            {
                for ph in search_multi_shard_phonetic_cross_script(
                    &allowed_phon_refs,
                    &q_phon,
                    facet_filter,
                    base_k,
                ) {
                    let orig_idx = allowed_shard_indices[ph.shard_idx];
                    merged
                        .entry(ph.fact_id)
                        .and_modify(|e| e.score += ph.score)
                        .or_insert(OverlayHit {
                            fact_id: ph.fact_id,
                            source: make_shard_source(orig_idx, ph.dense_id),
                            score: ph.score,
                            anchor_matched: false,
                        });
                }
            } else {
                let q_has_kata = q_phon.iter().any(|p| p.is_katakana);
                let mut seen_phon_fids: HashSet<FactId> = HashSet::new();
                for &s_idx in allowed_shard_indices.iter().rev() {
                    let sh = &self.shards[s_idx];
                    if !sh.bpack.bloom_might_match_phonetics(&q_phon) {
                        continue;
                    }
                    let phon_idx = sh.phonetic_index.get_or_init(|| {
                        crate::reasoning::PhoneticBpackIndex::build(&sh.bpack, tokenizer)
                    });
                    if q_has_kata || phon_idx.has_katakana() {
                        for ph in phon_idx.search_cross_script(
                            &sh.bpack,
                            &q_phon,
                            facet_filter,
                            Some(&sh.tombstone),
                            base_k,
                        ) {
                            if !seen_phon_fids.insert(ph.fact_id) {
                                continue;
                            }
                            merged
                                .entry(ph.fact_id)
                                .and_modify(|e| e.score += ph.score)
                                .or_insert(OverlayHit {
                                    fact_id: ph.fact_id,
                                    source: make_shard_source(s_idx, ph.dense_id),
                                    score: ph.score,
                                    anchor_matched: false,
                                });
                        }
                    }
                }
            }

            if !self.delta_store.is_empty() {
                let total_docs = (global_base_docs + self.delta_store.len() as u64).max(2) as f64;
                let base_idf = (total_docs / 1.5).log2().max(1.5);
                let phon_mult = crate::reasoning::phonetic_weight_multiplier();
                for fact in self.delta_store.active_facts() {
                    let fact_tier = self.delta_tier(fact.id);
                    if !shard_matches_trust_mask(fact_tier, allowed_trust_mask) {
                        continue;
                    }
                    if let Some(mask) = facet_filter {
                        let fbits = self.delta_facets.get(&fact.id).copied().unwrap_or(u64::MAX);
                        if (fbits & mask) == 0 {
                            continue;
                        }
                    }
                    let xhits = self.delta_store.phonetic_hits(tokenizer, fact, &q_phon);
                    if xhits > 0 {
                        let add_sc = (xhits as f64) * base_idf * phon_mult;
                        merged
                            .entry(fact.id)
                            .and_modify(|e| {
                                e.source = OverlaySource::Delta;
                                e.score += add_sc;
                            })
                            .or_insert(OverlayHit {
                                fact_id: fact.id,
                                source: OverlaySource::Delta,
                                score: add_sc,
                                anchor_matched: false,
                            });
                    }
                }
            }
        }

        let q_matcher = crate::reasoning::QueryContentMatcher::new(query_text);
        let q_bloom = q_matcher.disjunctive_bloom40();
        let mut ranked: Vec<OverlayHit> = merged.into_values().collect();
        ranked.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.fact_id.cmp(&b.fact_id))
        });
        let results: Vec<OverlayHit> = ranked
            .into_iter()
            .filter(|h| {
                if self
                    .delta_store
                    .get(h.fact_id)
                    .is_some_and(|f| f.superseded_by.is_some())
                {
                    return false;
                }
                if h.anchor_matched {
                    return true;
                }
                if let (Some((s_idx, dense_id)), Some(qm)) = (shard_and_dense_of(h.source), q_bloom)
                {
                    let sh = &self.shards[s_idx];
                    if sh.bpack.has_content_bloom()
                        && (sh.bpack.fact_content_bloom40(dense_id) & qm) == 0
                    {
                        return false;
                    }
                }
                if q_matcher.matches_fact(&self.hit_text(tokenizer, h)) {
                    return true;
                }
                match shard_and_dense_of(h.source) {
                    Some((s_idx, dense_id)) => self.shards[s_idx]
                        .bpack
                        .fact_alias_token_seqs(dense_id)
                        .into_iter()
                        .any(|(_, seq)| q_matcher.matches_fact(&tokenizer.decode(&seq))),
                    None => self.delta_store.get(h.fact_id).is_some_and(|f| {
                        f.entities.iter().any(|e| {
                            e.alias_token_seqs
                                .iter()
                                .any(|seq| q_matcher.matches_fact(&tokenizer.decode(seq)))
                        }) || f
                            .predicate_token_seqs
                            .iter()
                            .any(|seq| q_matcher.matches_fact(&tokenizer.decode(seq)))
                    }),
                }
            })
            .take(top_k)
            .collect();

        let stats = OverlaySearchStats {
            base_stats: mstats.stats,
            shards_evaluated: mstats.shards_evaluated,
            shards_bloom_pruned: mstats.shards_bloom_pruned,
            shards_theta_pruned: mstats.shards_theta_pruned,
            delta_candidates,
            elapsed_us: t0.elapsed().as_micros(),
        };
        (results, stats)
    }

    /// 2–3 hop directional entity-chain search (`RHS(S_1) -> LHS(S_2) [-> LHS(S_3)]`)
    /// across all `mmap` `.bpack` shards and live delta overlay.
    pub fn search_multihop<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query_text: &str,
        anchor_texts: &[String],
        facet_filter: Option<u64>,
        top_k: usize,
    ) -> (Vec<OverlayHit>, OverlaySearchStats) {
        let t0 = Instant::now();
        let (hop1, mut stats) =
            self.search(tokenizer, query_text, anchor_texts, facet_filter, top_k);
        if hop1.is_empty() || top_k == 0 {
            return (hop1, stats);
        }

        let mut merged: HashMap<FactId, OverlayHit> =
            hop1.iter().map(|h| (h.fact_id, h.clone())).collect();
        let mut queried_bridges: Vec<String> = Vec::new();
        let mut hop2_accepted: Vec<(OverlayHit, String)> = Vec::new();

        for seed in hop1.iter().take(6) {
            let seed_text = self.hit_text(tokenizer, seed);
            for b1 in crate::reasoning::extract_rhs_bridge_entities(&seed_text, query_text) {
                if queried_bridges.len() >= 6
                    || queried_bridges.iter().any(|x| x.eq_ignore_ascii_case(&b1))
                {
                    continue;
                }
                queried_bridges.push(b1.clone());
                let (cand2, st2) = self.search(tokenizer, &b1, &[], facet_filter, 8);
                stats.base_stats.docs_scored += st2.base_stats.docs_scored;
                stats.base_stats.blocks_skipped += st2.base_stats.blocks_skipped;
                stats.base_stats.blocks_decoded += st2.base_stats.blocks_decoded;
                stats.shards_evaluated += st2.shards_evaluated;
                stats.shards_bloom_pruned += st2.shards_bloom_pruned;
                stats.shards_theta_pruned += st2.shards_theta_pruned;
                stats.delta_candidates += st2.delta_candidates;
                for mut h2 in cand2 {
                    let t2 = self.hit_text(tokenizer, &h2);
                    if crate::reasoning::fact_lhs_mentions_entity(&t2, &b1) {
                        h2.score = (seed.score * 0.88).max(h2.score * 0.75);
                        merged
                            .entry(h2.fact_id)
                            .and_modify(|e| {
                                if h2.score > e.score {
                                    e.score = h2.score;
                                }
                            })
                            .or_insert_with(|| h2.clone());
                        if hop2_accepted.len() < 6
                            && !hop2_accepted.iter().any(|(x, _)| x.fact_id == h2.fact_id)
                        {
                            hop2_accepted.push((h2, t2));
                        }
                    }
                }
            }
        }

        let mut hop3_queries = 0usize;
        for (h2, t2) in &hop2_accepted {
            for b2 in crate::reasoning::extract_rhs_bridge_entities(t2, query_text) {
                if hop3_queries >= 6
                    || queried_bridges.iter().any(|x| x.eq_ignore_ascii_case(&b2))
                {
                    continue;
                }
                queried_bridges.push(b2.clone());
                hop3_queries += 1;
                let (cand3, st3) = self.search(tokenizer, &b2, &[], facet_filter, 8);
                stats.base_stats.docs_scored += st3.base_stats.docs_scored;
                stats.base_stats.blocks_skipped += st3.base_stats.blocks_skipped;
                stats.base_stats.blocks_decoded += st3.base_stats.blocks_decoded;
                stats.shards_evaluated += st3.shards_evaluated;
                stats.shards_bloom_pruned += st3.shards_bloom_pruned;
                stats.shards_theta_pruned += st3.shards_theta_pruned;
                stats.delta_candidates += st3.delta_candidates;
                for mut h3 in cand3 {
                    let t3 = self.hit_text(tokenizer, &h3);
                    if crate::reasoning::fact_lhs_mentions_entity(&t3, &b2) {
                        h3.score = (h2.score * 0.90).max(h3.score * 0.70);
                        merged
                            .entry(h3.fact_id)
                            .and_modify(|e| {
                                if h3.score > e.score {
                                    e.score = h3.score;
                                }
                            })
                            .or_insert(h3);
                    }
                }
            }
        }

        let mut results: Vec<OverlayHit> = merged.into_values().collect();
        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.fact_id.cmp(&b.fact_id))
        });
        results.truncate(top_k);
        stats.elapsed_us = t0.elapsed().as_micros();
        (results, stats)
    }

    /// Pack hits into an exact token budget with a deterministic relevance gate.
    pub fn pack_hits<T: Tokenizer>(
        &self,
        tokenizer: &T,
        hits: &[OverlayHit],
        budget_tokens: usize,
        min_score: f64,
        stats: OverlaySearchStats,
    ) -> OverlayPack {
        let relevant: Vec<OverlayHit> = hits
            .iter()
            .filter(|h| h.anchor_matched || h.score >= min_score)
            .cloned()
            .collect();

        if relevant.is_empty() || budget_tokens == 0 {
            return OverlayPack {
                hits: Vec::new(),
                tokens: Vec::new(),
                text: String::new(),
                total_tokens: 0,
                base_hits: 0,
                delta_hits: 0,
                gated_empty: true,
                stats,
            };
        }

        let delim = tokenizer.delimiter();
        let mut selected = Vec::new();
        let mut out_tokens = Vec::new();
        let mut base_hits = 0usize;
        let mut delta_hits = 0usize;
        let mut seen_tokens: HashSet<Vec<TokenId>> = HashSet::new();

        for hit in relevant {
            let toks = self.hit_tokens(&hit);
            if toks.is_empty() || !seen_tokens.insert(toks.clone()) {
                continue;
            }
            let delim_cost = if selected.is_empty() { 0 } else { 1 };
            if out_tokens.len() + delim_cost + toks.len() > budget_tokens {
                continue;
            }
            if delim_cost == 1 {
                out_tokens.push(delim);
            }
            out_tokens.extend_from_slice(&toks);
            match hit.source {
                OverlaySource::Base { .. } | OverlaySource::Shard { .. } => base_hits += 1,
                OverlaySource::Delta => delta_hits += 1,
            }
            selected.push(hit);
        }

        let text = tokenizer.decode(&out_tokens);
        let total_tokens = out_tokens.len();
        OverlayPack {
            hits: selected,
            tokens: out_tokens,
            text,
            total_tokens,
            base_hits,
            delta_hits,
            gated_empty: total_tokens == 0,
            stats,
        }
    }

    /// Pack hits into an exact token budget while suppressing near-duplicate paraphrases
    /// via [`crate::text_norm::DedupSignature`].
    pub fn pack_hits_dedup<T: Tokenizer>(
        &self,
        tokenizer: &T,
        hits: &[OverlayHit],
        budget_tokens: usize,
        min_score: f64,
        dedup_threshold: f64,
        stats: OverlaySearchStats,
    ) -> OverlayPack {
        let relevant: Vec<OverlayHit> = hits
            .iter()
            .filter(|h| h.anchor_matched || h.score >= min_score)
            .cloned()
            .collect();

        if relevant.is_empty() || budget_tokens == 0 {
            return OverlayPack {
                hits: Vec::new(),
                tokens: Vec::new(),
                text: String::new(),
                total_tokens: 0,
                base_hits: 0,
                delta_hits: 0,
                gated_empty: true,
                stats,
            };
        }

        let delim = tokenizer.delimiter();
        let mut selected = Vec::new();
        let mut out_tokens = Vec::new();
        let mut base_hits = 0usize;
        let mut delta_hits = 0usize;
        let mut seen_tokens: HashSet<Vec<TokenId>> = HashSet::new();
        let mut dedup_pool: Vec<crate::text_norm::DedupSignature> = Vec::new();

        for hit in relevant {
            let toks = self.hit_tokens(&hit);
            if toks.is_empty() || !seen_tokens.insert(toks.clone()) {
                continue;
            }
            let delim_cost = if selected.is_empty() { 0 } else { 1 };
            if out_tokens.len() + delim_cost + toks.len() > budget_tokens {
                continue;
            }
            let decoded = tokenizer.decode(&toks);
            let sig = crate::text_norm::DedupSignature::from_text(&decoded);
            if sig.is_near_duplicate_of(&dedup_pool, dedup_threshold) {
                continue;
            }
            dedup_pool.push(sig);
            if delim_cost == 1 {
                out_tokens.push(delim);
            }
            out_tokens.extend_from_slice(&toks);
            match hit.source {
                OverlaySource::Base { .. } | OverlaySource::Shard { .. } => base_hits += 1,
                OverlaySource::Delta => delta_hits += 1,
            }
            selected.push(hit);
        }

        let text = tokenizer.decode(&out_tokens);
        let total_tokens = out_tokens.len();
        OverlayPack {
            hits: selected,
            tokens: out_tokens,
            text,
            total_tokens,
            base_hits,
            delta_hits,
            gated_empty: total_tokens == 0,
            stats,
        }
    }

    /// Run a deterministic checkpoint repack directly over the multi-shard LSM engine.
    pub fn repack<T: Tokenizer>(
        &self,
        tokenizer: &T,
        request: &RepackRequest,
        budget_tokens: usize,
        facet_filter: Option<u64>,
        top_k: usize,
    ) -> OverlayPack {
        let query = request.query_text();
        let anchors = request.anchor_texts();
        let (hits, stats) = self.search(tokenizer, &query, &anchors, facet_filter, top_k);
        self.pack_hits(tokenizer, &hits, budget_tokens, 1.0, stats)
    }

    fn unpersisted_shard_tombstone_ids(&self) -> Vec<FactId> {
        let mut out = Vec::new();
        for sh in &self.shards {
            if sh.tombstone_path.is_none() && sh.tombstone.dead_count() > 0 {
                for d in 0..sh.bpack.num_facts() {
                    if sh.tombstone.is_dead(d) {
                        if let Some(meta) = sh.bpack.fact_meta(d) {
                            out.push(meta.fact_id_hash);
                        }
                    }
                }
            }
        }
        out
    }

    fn unified_build_options(&self) -> (BuildOptions, HashSet<FactId>) {
        let mut pack_to_bit: HashMap<String, u8> = HashMap::new();
        for sh in &self.shards {
            for (bit, name) in sh.bpack.facet_names() {
                pack_to_bit.entry(name.clone()).or_insert(*bit);
            }
        }
        let mut frozen_delta_ids = HashSet::new();
        for fact in self.delta_store.all_facts() {
            frozen_delta_ids.insert(fact.id);
            let next_bit = (pack_to_bit.len() % 64) as u8;
            pack_to_bit
                .entry(fact.source.pack.clone())
                .or_insert(next_bit);
        }
        (
            BuildOptions {
                pack_facets: pack_to_bit,
            },
            frozen_delta_ids,
        )
    }

    /// Live relation premises in each shard that can share a derivation with a relation whose
    /// subject is in `subjects` and whose object is in `objects`: those on a path into a subject
    /// or out of an object, and the other relations of the subjects on those paths, which decide
    /// what is superseded.
    fn collect_derivation_premises(
        shard_snaps: &[(std::sync::Arc<Bpack>, Tombstone)],
        subjects: &HashSet<u64>,
        objects: &HashSet<u64>,
    ) -> Vec<Vec<u32>> {
        // A conclusion of depth `d` rests on at most `2^d` stated relations.
        const MAX_HOPS: usize = (1 << crate::derive::MAX_DERIVATION_DEPTH) - 1;
        let mut premises: Vec<HashSet<u32>> = vec![HashSet::new(); shard_snaps.len()];
        for (seeds, follow_forward) in [(objects, true), (subjects, false)] {
            let mut seen: HashSet<u64> = seeds.clone();
            let mut frontier: Vec<u64> = seeds.iter().copied().collect();
            for _ in 0..=MAX_HOPS {
                let mut next = Vec::new();
                for entity in frontier {
                    for (s_idx, (bp, tb)) in shard_snaps.iter().enumerate() {
                        for edge in bp.relation_edges_by_hash(entity) {
                            let d = edge.fact_dense_id;
                            if edge.prose_kind().is_none() || tb.is_dead(d) || bp.is_fact_derived(d) {
                                continue;
                            }
                            if edge.is_forward() == follow_forward {
                                premises[s_idx].insert(d);
                                if seen.insert(edge.dst_entity_hash) {
                                    next.push(edge.dst_entity_hash);
                                }
                            } else if edge.is_forward() {
                                premises[s_idx].insert(d);
                            }
                        }
                    }
                }
                if next.is_empty() {
                    break;
                }
                frontier = next;
            }
        }
        premises
            .into_iter()
            .map(|set| {
                let mut v: Vec<u32> = set.into_iter().collect();
                v.sort_unstable();
                v
            })
            .collect()
    }

    fn extend_with_delta_relations(&self, subjects: &mut HashSet<u64>, objects: &mut HashSet<u64>) {
        for rel in self.delta_store.active_facts().filter_map(|f| f.relation.as_ref()) {
            subjects.insert(fnv1a(rel.subject.to_lowercase().as_bytes()));
            objects.insert(fnv1a(rel.object.to_lowercase().as_bytes()));
        }
    }

    /// Compile live `delta_store` facts partitioned by their Biba [`TrustTier`] so that
    /// `L0Staging`, `L1Corroborated`, `L2Verified`, and `L3Axiom` facts are NEVER conflated
    /// into a single tier on flush or compaction. Localized 3-hop cross-shard transitive
    /// derivation runs strictly when `delta_store` introduces relational edges.
    fn compile_delta_shards_by_tier<T: Tokenizer>(
        &self,
        tokenizer: &T,
        opts: &BuildOptions,
    ) -> io::Result<Vec<(TrustTier, Vec<u8>)>> {
        let mut conclusions = Vec::new();
        if self.delta_store.active_facts().any(|f| f.relation.is_some()) {
            let shard_snaps: Vec<(std::sync::Arc<Bpack>, Tombstone)> = self
                .shards
                .iter()
                .map(|s| (std::sync::Arc::clone(&s.bpack), s.tombstone.clone()))
                .collect();
            let per_shard_rel = self.delta_relation_neighborhood(&shard_snaps);
            conclusions = self.derive_across_shards(tokenizer, &shard_snaps, &per_shard_rel);
        }
        Ok(self.compile_delta_with_conclusions(tokenizer, opts, conclusions))
    }

    /// Relation premises in each shard within derivation reach of the relations in `delta_store`.
    fn delta_relation_neighborhood(
        &self,
        shard_snaps: &[(std::sync::Arc<Bpack>, Tombstone)],
    ) -> Vec<Vec<u32>> {
        let mut subjects = HashSet::new();
        let mut objects = HashSet::new();
        self.extend_with_delta_relations(&mut subjects, &mut objects);
        Self::collect_derivation_premises(shard_snaps, &subjects, &objects)
    }

    /// `per_shard_rel` and the relations stated in `delta_store`, without the code calls that no
    /// conclusion rests on. Calls do not compose with one another, so a call counts only within
    /// derivation reach of another relation, or when it already states what would be concluded.
    fn without_idle_calls(
        &self,
        shard_snaps: &[(std::sync::Arc<Bpack>, Tombstone)],
        per_shard_rel: &[Vec<u32>],
    ) -> DerivationPremises<'_> {
        struct Call {
            subject: u64,
            object: u64,
            premise: usize,
        }
        let mut calls: Vec<Call> = Vec::new();
        let mut subjects: HashSet<u64> = HashSet::new();
        let mut objects: HashSet<u64> = HashSet::new();
        let mut add = |is_call: bool, subject: u64, object: u64, premise: usize| {
            if is_call {
                calls.push(Call { subject, object, premise });
            } else {
                subjects.insert(subject);
                objects.insert(object);
            }
        };

        let mut premises: Vec<Vec<(u32, bool)>> = Vec::with_capacity(per_shard_rel.len());
        let mut num_premises = 0usize;
        for ((bp, _), dense_ids) in shard_snaps.iter().zip(per_shard_rel) {
            if dense_ids.is_empty() {
                premises.push(Vec::new());
                continue;
            }
            let call_ids = bp.code_call_dense_ids();
            for edge in bp.all_relation_edges(None) {
                if !edge.is_forward() || edge.prose_kind().is_none() {
                    continue;
                }
                let d = edge.fact_dense_id;
                if let Ok(i) = dense_ids.binary_search(&d) {
                    let is_call = call_ids.contains(&d);
                    add(is_call, edge.src_entity_hash, edge.dst_entity_hash, num_premises + i);
                }
            }
            num_premises += dense_ids.len();
            premises.push(dense_ids.iter().map(|&d| (d, call_ids.contains(&d))).collect());
        }
        let mut delta_premises: Vec<&Fact> = Vec::new();
        for fact in self.delta_store.active_facts().filter(|f| f.derived_from.is_empty()) {
            let Some(rel) = &fact.relation else {
                continue;
            };
            add(
                crate::derive::is_code_call(fact),
                fnv1a(rel.subject.to_lowercase().as_bytes()),
                fnv1a(rel.object.to_lowercase().as_bytes()),
                num_premises + delta_premises.len(),
            );
            delta_premises.push(fact);
        }

        let mut by_subject: HashMap<u64, Vec<&Call>> = HashMap::new();
        let mut by_object: HashMap<u64, Vec<&Call>> = HashMap::new();
        for call in &calls {
            by_subject.entry(call.subject).or_default().push(call);
            by_object.entry(call.object).or_default().push(call);
        }
        let mut concluded: HashSet<u64> = subjects.clone();
        for (mut seen, callers) in [(subjects, true), (objects, false)] {
            let mut frontier: Vec<u64> = seen.iter().copied().collect();
            for _ in 0..crate::derive::MAX_DERIVATION_DEPTH {
                let mut next = Vec::new();
                for entity in frontier {
                    let reached = if callers { &by_object } else { &by_subject };
                    for call in reached.get(&entity).into_iter().flatten() {
                        concluded.insert(call.subject);
                        let end = if callers { call.subject } else { call.object };
                        if seen.insert(end) {
                            next.push(end);
                        }
                    }
                }
                frontier = next;
            }
        }
        let counts: HashSet<usize> = concluded
            .iter()
            .filter_map(|subject| by_subject.get(subject))
            .flatten()
            .map(|call| call.premise)
            .collect();
        let mut premise = 0usize;
        for list in &mut premises {
            list.retain(|&(_, is_call)| {
                premise += 1;
                !is_call || counts.contains(&(premise - 1))
            });
        }
        delta_premises.retain(|fact| {
            premise += 1;
            !crate::derive::is_code_call(fact) || counts.contains(&(premise - 1))
        });
        DerivationPremises { shards: premises, delta: delta_premises }
    }

    /// Conclusions that follow from the shard premises in `per_shard_rel` together with the live
    /// relations in `delta_store`, each with the highest tier whose facts alone support it.
    fn derive_across_shards<T: Tokenizer>(
        &self,
        tokenizer: &T,
        shard_snaps: &[(std::sync::Arc<Bpack>, Tombstone)],
        per_shard_rel: &[Vec<u32>],
    ) -> Vec<(Fact, TrustTier)> {
        if per_shard_rel.iter().all(Vec::is_empty) {
            return Vec::new();
        }
        let premises = self.without_idle_calls(shard_snaps, per_shard_rel);
        let fallback_day = today_day();
        // Oldest first, as the premises were recorded: a conclusion holds as of its last premise.
        let mut by_day_pack: BTreeMap<(Day, String), Vec<(TrustTier, RawFact)>> = BTreeMap::new();
        let call_marker = TypedRelationEdge::code(CodeEdgeKind::Calls, "", "", 0);
        for (s_idx, dense_list) in premises.shards.iter().enumerate() {
            let bp = &shard_snaps[s_idx].0;
            let bit_to_pack: HashMap<u8, String> = bp.facet_names().iter().cloned().collect();
            for &(d, is_call) in dense_list {
                let Some(meta) = bp.fact_meta_v2(d) else {
                    continue;
                };
                let toks = bp.fact_tokens(d);
                let text = tokenizer.decode(&toks);
                let title = bp.fact_title(d).map(str::to_string);
                let pack = bp
                    .fact_pack_name(d)
                    .map(str::to_string)
                    .unwrap_or_else(|| first_pack_name(meta.facet_mask, &bit_to_pack));
                let rec_day = bp.fact_recorded_day(d).unwrap_or(fallback_day);
                let span = bp.fact_span(d).unwrap_or((0, 0));
                let raw = RawFact {
                    source_span: span,
                    statement: text,
                    aliases: Vec::new(),
                    title,
                    typed_edges: if is_call { vec![call_marker.clone()] } else { Vec::new() },
                    ..Default::default()
                };
                by_day_pack
                    .entry((rec_day, pack))
                    .or_default()
                    .push((self.shards[s_idx].trust_tier, raw));
            }
        }
        for f in premises.delta {
            let text = tokenizer.decode(&f.block.tokens);
            let raw = RawFact {
                source_span: f.source.span,
                statement: text,
                aliases: registered_aliases(f, tokenizer),
                title: f.source.title.clone(),
                relation: f.relation.clone(),
                typed_edges: f.typed_edges.clone(),
                ..Default::default()
            };
            by_day_pack
                .entry((f.recorded_at, f.source.pack.clone()))
                .or_default()
                .push((self.delta_tier(f.id), raw));
        }

        let tiers: std::collections::BTreeSet<TrustTier> =
            by_day_pack.values().flatten().map(|(tier, _)| *tier).collect();
        let mut seen: HashSet<FactId> = HashSet::new();
        let mut conclusions = Vec::new();
        for &tier in tiers.iter().rev() {
            let mut rel_store = Store::new();
            let mut rel_index = Index::new();
            for ((rec_day, pack), premises) in &by_day_pack {
                let raws: Vec<RawFact> = premises
                    .iter()
                    .filter(|(premise_tier, _)| *premise_tier >= tier)
                    .map(|(_, raw)| raw.clone())
                    .collect();
                ingest_raw_facts(&mut rel_store, &mut rel_index, tokenizer, &raws, pack, *rec_day);
            }
            for df in rel_store.active_facts() {
                if !df.derived_from.is_empty() && seen.insert(df.id) {
                    conclusions.push((df.clone(), tier));
                }
            }
        }
        conclusions
    }

    /// Compile `delta_store` and `conclusions` into one `.bpack` v2 image per trust tier.
    fn compile_delta_with_conclusions<T: Tokenizer>(
        &self,
        tokenizer: &T,
        opts: &BuildOptions,
        conclusions: Vec<(Fact, TrustTier)>,
    ) -> Vec<(TrustTier, Vec<u8>)> {
        let live_tiers: std::collections::BTreeSet<TrustTier> =
            self.delta_store.all_facts().map(|f| self.delta_tier(f.id)).collect();
        if conclusions.is_empty() && live_tiers.len() <= 1 {
            return live_tiers
                .into_iter()
                .map(|tier| {
                    (tier, compile_to_bytes(&self.delta_store, &self.delta_index, tokenizer, opts))
                })
                .collect();
        }
        let mut facts: BTreeMap<FactId, (Fact, TrustTier)> = self
            .delta_store
            .all_facts()
            .map(|f| (f.id, (f.clone(), self.delta_tier(f.id))))
            .collect();
        for (fact, tier) in conclusions {
            let (live, live_tier) = facts.entry(fact.id).or_insert((fact, tier));
            if !live.derived_from.is_empty() {
                *live_tier = tier.max(*live_tier);
            }
        }
        let mut by_tier: BTreeMap<TrustTier, (Store, Index)> = BTreeMap::new();
        for (fact, tier) in facts.into_values() {
            let (store, index) = by_tier
                .entry(tier)
                .or_insert_with(|| (Store::new(), Index::new()));
            index.add(&fact);
            store.insert(fact);
        }
        by_tier
            .into_iter()
            .map(|(tier, (store, index))| (tier, compile_to_bytes(&store, &index, tokenizer, opts)))
            .collect()
    }

    fn delta_tier(&self, fact_id: FactId) -> TrustTier {
        self.delta_tiers
            .get(&fact_id)
            .copied()
            .unwrap_or(TrustTier::L2Verified)
    }

    fn persist_manifest_locked(&mut self, anchor_path: &Path) -> io::Result<()> {
        let mpath = manifest_path_for(anchor_path);
        let default_bmem = bmem_path_for(anchor_path);
        let dir = anchor_parent_dir(anchor_path);
        let single_default_bmem = self.mem_shards.is_empty()
            || (self.mem_shards.len() == 1
                && self.mem_shards[0]
                    .bmem_path
                    .as_deref()
                    .is_some_and(|p| paths_refer_to_same_file(p, &default_bmem)));

        let has_non_default_tomb = self.shards.first().is_some_and(|sh| {
            let differs_from_primary =
                match (sh.tombstone_path.as_deref(), self.tombstone_path.as_deref()) {
                    (Some(a), Some(b)) => !paths_refer_to_same_file(a, b),
                    (None, None) => false,
                    _ => true,
                };
            let has_unbacked_dead =
                sh.tombstone.dead_count() > 0 && self.tombstone_path.is_none();
            let has_opaque_tomb =
                sh.bpack.has_opaque_infinite_extensions() && sh.tombstone.dead_count() > 0;
            (differs_from_primary
                && (sh.tombstone.dead_count() > 0
                    || sh.tombstone_path.as_deref().is_some_and(Path::exists)))
                || has_unbacked_dead
                || has_opaque_tomb
        });

        let has_non_default_trust = self.shards.iter().any(|sh| {
            sh.trust_tier != TrustTier::L2Verified || sh.origin_domain_bloom != 0
        });
        let has_redirected_base = self.shards.first().is_some_and(|sh| {
            !sh.bpack_path
                .as_deref()
                .is_some_and(|p| paths_refer_to_same_file(p, anchor_path))
        });

        if self.shards.len() <= 1
            && single_default_bmem
            && !has_non_default_tomb
            && !has_non_default_trust
            && !has_redirected_base
        {
            if let Some(sh) = self.shards.first_mut().filter(|sh| sh.tombstone.dead_count() > 0) {
                sh.save_tombstone_paths()?;
            }
            match std::fs::remove_file(&mpath) {
                Ok(()) => crate::bpack::sync_parent_dir(&mpath)?,
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
            self.manifest_path = Some(mpath);
            self.last_manifest_sig = None;
            return Ok(());
        }

        let mut entries = Vec::with_capacity(self.shards.len());
        for (idx, sh) in self.shards.iter_mut().enumerate() {
            let bpack_rel = sh
                .bpack_path
                .as_deref()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "missing shard .bpack filename")
                })?
                .to_string();

            let btomb_rel = if let Some(ref tp) = sh.tombstone_path {
                if normalize_overlay_path_key(&anchor_parent_dir(tp))
                    == normalize_overlay_path_key(&dir)
                {
                    if sh.tombstone.dead_count() > 0 {
                        sh.tombstone.save_to_path(tp)?;
                    }
                    tp.file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_string()
                } else {
                    let fallback_rel = shard_btomb_rel(anchor_path, sh.shard_id)?;
                    if sh.tombstone.dead_count() > 0 {
                        sh.tombstone.save_to_path(&dir.join(&fallback_rel))?;
                    }
                    fallback_rel
                }
            } else if idx == 0 && sh.tombstone.dead_count() == 0 {
                String::new()
            } else {
                let rel = shard_btomb_rel(anchor_path, sh.shard_id)?;
                let tp = dir.join(&rel);
                if sh.tombstone.dead_count() > 0 {
                    sh.tombstone.save_to_path(&tp)?;
                }
                sh.tombstone_path = Some(tp);
                rel
            };

            if sh.tombstone.dead_count() > 0 {
                if let Some(ref mtp) = sh.mirror_tombstone_path {
                    if !sh
                        .tombstone_path
                        .as_deref()
                        .is_some_and(|p| paths_refer_to_same_file(p, mtp))
                    {
                        sh.tombstone.save_to_path(mtp)?;
                    }
                }
            }
            entries.push(BmanifestV3Entry {
                shard_id: sh.shard_id,
                level: sh.level,
                trust_tier: sh.trust_tier,
                origin_domain_bloom: sh.origin_domain_bloom,
                bpack_rel,
                btomb_rel,
            });
        }

        let mut mem_entries = Vec::with_capacity(self.mem_shards.len());
        for ms in &self.mem_shards {
            let bmem_rel = ms
                .bmem_path
                .as_deref()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "missing shard .bmem filename")
                })?
                .to_string();
            mem_entries.push(BmemManifestEntry {
                mem_shard_id: ms.mem_shard_id,
                level: ms.level,
                bmem_rel,
            });
        }

        self.manifest_generation = self.manifest_generation.saturating_add(1);
        let manifest = BmanifestV3 {
            generation: self.manifest_generation,
            next_shard_id: self.next_shard_id,
            entries,
            next_mem_shard_id: self.next_mem_shard_id,
            mem_entries,
        };
        manifest.save_atomic(&mpath)?;
        crate::bpack::sync_parent_dir(&mpath)?;
        self.manifest_path = Some(mpath);
        Ok(())
    }

    /// Flush live `L0` conversational turns (`self.memory`) into an immutable `mmap`-backed `L1`
    /// `.bmem` v3 shard without rewriting large `L2` `.bmem` base shards, running logarithmic
    /// Size-Tiered Merge in binary space and removing all flushed turns from `.bwal`.
    pub fn flush_memory_shard<T: Tokenizer>(&mut self, tokenizer: &T) -> io::Result<OverlayStats> {
        if self.pending_compaction.is_some() {
            let _ = self.finish_compaction()?;
        }
        let Some(anchor) = self.bpack_path.clone() else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot flush_memory_shard on an in-memory engine without bpack_path",
            ));
        };
        let _lock = StoreLockGuard::acquire(Some(&anchor))?;
        let _ = self.sync_external_changes_locked(tokenizer)?;
        self.flush_memory_to_lsm_locked(tokenizer, &anchor)
    }

    fn flush_memory_to_lsm_locked<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        anchor_path: &Path,
    ) -> io::Result<OverlayStats> {
        let retired_mem = self.append_live_memory_to_lsm_shards_locked(tokenizer, anchor_path)?;
        self.persist_manifest_locked(anchor_path)?;
        let mut keep_keys = HashSet::new();
        let mut keep_raw = Vec::new();
        insert_protected_path(&mut keep_keys, &mut keep_raw, anchor_path);
        insert_protected_path(
            &mut keep_keys,
            &mut keep_raw,
            &manifest_path_for(anchor_path),
        );
        for ms in &self.mem_shards {
            if let Some(ref mp) = ms.bmem_path {
                insert_protected_path(&mut keep_keys, &mut keep_raw, mp);
            }
        }
        for rf in retired_mem {
            if !path_is_protected(&rf, &keep_keys, &keep_raw) {
                let _ = std::fs::remove_file(rf);
            }
        }
        if let Some(ref wp) = self.wal_path {
            let unpersisted_tombs = self.unpersisted_shard_tombstone_ids();
            checkpoint_wal(
                wp,
                &self.memory_turn_log,
                &self.delta_upsert_log,
                &unpersisted_tombs,
                &[],
            )?;
        }
        self.refresh_disk_signatures();
        Ok(self.stats())
    }

    fn append_live_memory_to_lsm_shards_locked<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        anchor_path: &Path,
    ) -> io::Result<Vec<PathBuf>> {
        if self.memory.is_empty() {
            return Ok(Vec::new());
        }
        let dir = anchor_parent_dir(anchor_path);
        let bmem_bytes = self.memory.to_bytes_with_tokenizer(tokenizer);
        let msid = self.next_mem_shard_id;
        self.next_mem_shard_id = self.next_mem_shard_id.saturating_add(1);
        let m_rel = mem_shard_rel(anchor_path, msid)?;
        let m_path = dir.join(&m_rel);
        write_bytes_atomic(&m_path, &bmem_bytes, "mflush")?;
        let mapped = std::sync::Arc::new(MappedMemoryPack::open(&m_path)?);
        self.mem_shards.push(OverlayMemoryShard {
            mem_shard_id: msid,
            level: 1,
            bmem: mapped,
            bmem_path: Some(m_path),
            last_bmem_sig: None,
        });

        let saved_lex = self.memory.lexicon_clone();
        self.memory = MemoryIndex::new();
        self.memory.set_lexicon(saved_lex);
        self.memory_turn_log.clear();

        self.maybe_merge_tiered_mem_shards_locked(tokenizer, anchor_path)
    }

    /// Cascading logarithmic Size-Tiered Merge for `.bmem` v3 shards (`0` re-stemming, `0` BPE
    /// re-encoding): whenever `>= tier_merge_fanout` trailing `.bmem` shards share the same `level`,
    /// merges them (and any preceding shard satisfying `prev.num_turns() <= combined_turns * size_tier_ratio`)
    /// into the next tier while leaving large `L2` `<stem>.bmem` base shards untouched.
    fn maybe_merge_tiered_mem_shards_locked<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        anchor_path: &Path,
    ) -> io::Result<Vec<PathBuf>> {
        let fanout = self.lsm_config.tier_merge_fanout.max(2);
        let ratio = self.lsm_config.size_tier_ratio.max(1);
        let dir = anchor_parent_dir(anchor_path);
        let default_bmem = bmem_path_for(anchor_path);
        let mut retired_files: Vec<PathBuf> = Vec::new();

        loop {
            if self.mem_shards.len() < fanout {
                break;
            }
            let tail_level = self.mem_shards.last().unwrap().level;
            let mut run_start = self.mem_shards.len() - 1;
            while run_start > 0 && self.mem_shards[run_start - 1].level == tail_level {
                run_start -= 1;
            }
            let run_len = self.mem_shards.len() - run_start;
            if run_len < fanout {
                break;
            }

            let mut merge_start = run_start;
            let mut combined_turns: usize = self.mem_shards[merge_start..]
                .iter()
                .map(OverlayMemoryShard::num_turns)
                .sum();

            while merge_start > 0 {
                let prev_turns = self.mem_shards[merge_start - 1].num_turns();
                if prev_turns <= combined_turns.saturating_mul(ratio) {
                    combined_turns = combined_turns.saturating_add(prev_turns);
                    merge_start -= 1;
                } else {
                    break;
                }
            }

            let promoted_level = tail_level.saturating_add(1).max(2);
            let merged_bytes = {
                let refs: Vec<&MappedMemoryPack> = self.mem_shards[merge_start..]
                    .iter()
                    .map(|m| m.bmem.as_ref())
                    .collect();
                merge_bmem_shards(&refs, Some(tokenizer))?
            };

            let (target_msid, target_path) = if merge_start == 0 {
                (0u64, default_bmem.clone())
            } else {
                let msid = self.next_mem_shard_id;
                self.next_mem_shard_id = self.next_mem_shard_id.saturating_add(1);
                (msid, dir.join(mem_shard_rel(anchor_path, msid)?))
            };
            write_bytes_atomic(&target_path, &merged_bytes, "mtier")?;
            let mapped = std::sync::Arc::new(MappedMemoryPack::open(&target_path)?);

            for old_ms in self.mem_shards.drain(merge_start..) {
                if let Some(mp) = old_ms.bmem_path {
                    if !paths_refer_to_same_file(&mp, &target_path) {
                        retired_files.push(mp);
                    }
                }
            }
            self.mem_shards.push(OverlayMemoryShard {
                mem_shard_id: target_msid,
                level: promoted_level,
                bmem: mapped,
                bmem_path: Some(target_path),
                last_bmem_sig: None,
            });
        }

        Ok(retired_files)
    }

    /// Flush live `L0` `delta_store` (and any pending `L0` conversational turns) into immutable `L1`
    /// `.bpack` / `.bmem` v3 shards + `.bmanifest` without rewriting large `L2` base shards, shrinking
    /// `.bwal` to its 8-byte header.
    pub fn flush_delta_shard<T: Tokenizer>(&mut self, tokenizer: &T) -> io::Result<OverlayStats> {
        if self.pending_compaction.is_some() {
            let _ = self.finish_compaction()?;
        }
        let Some(anchor) = self.bpack_path.clone() else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot flush_delta_shard on an in-memory engine without bpack_path",
            ));
        };
        let _lock = StoreLockGuard::acquire(Some(&anchor))?;
        let _ = self.sync_external_changes_locked(tokenizer)?;
        self.flush_delta_to_lsm_locked(tokenizer, &anchor)
    }

    fn flush_delta_to_lsm_locked<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        anchor_path: &Path,
    ) -> io::Result<OverlayStats> {
        let anchor_changed = !self
            .bpack_path
            .as_deref()
            .is_some_and(|p| paths_refer_to_same_file(p, anchor_path));
        let _new_anchor_lock = if anchor_changed {
            if let Some(parent) = anchor_path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            Some(StoreLockGuard::acquire(Some(anchor_path))?)
        } else {
            None
        };
        self.retract_shard_conclusions_locked(tokenizer)?;
        let mut retired_files: Vec<PathBuf> = Vec::new();
        let mut overwrite_anchor_with_stub = false;
        if anchor_changed {
            let (opts, _) = self.unified_build_options();
            let dir = anchor_parent_dir(anchor_path);
            let target_mpath = manifest_path_for(anchor_path);
            let single_opaque_with_tomb = self.shards.len() == 1
                && self.shards[0].tombstone.dead_count() > 0
                && self.shards[0].bpack.has_opaque_infinite_extensions();

            if single_opaque_with_tomb {
                // Crash-consistency invariant (#4971116922):
                // Never materialize an un-tombstoned opaque `.bpack` at `anchor_path`, because
                // `OverlayEngine::open(anchor_path, None)` without a committed `.bmanifest`
                // loads `anchor_path` with an empty tombstone and would revive tombstoned facts!
                // Stage `.btomb` first and `.bpack` second under a dedicated versioned shard ID,
                // leaving `persist_manifest_locked(anchor_path)` as the single atomic commit point.
                let prev_manifest = if target_mpath.exists() {
                    BmanifestV3::load_from_path(&target_mpath).ok()
                } else {
                    None
                };
                let base_sid = prev_manifest
                    .as_ref()
                    .map_or(1u64, |m| m.next_shard_id.max(1));
                let prev_gen = prev_manifest.as_ref().map_or(0u64, |m| m.generation);
                let prev_next_msid = prev_manifest
                    .as_ref()
                    .map_or(1u64, |m| m.next_mem_shard_id.max(1));
                if let Some(ref old_m) = prev_manifest {
                    for e in &old_m.entries {
                        retired_files.push(dir.join(&e.bpack_rel));
                        if !e.btomb_rel.is_empty() {
                            retired_files.push(dir.join(&e.btomb_rel));
                        }
                    }
                    for me in &old_m.mem_entries {
                        retired_files.push(dir.join(&me.bmem_rel));
                    }
                }
                if anchor_path.exists()
                    && !self.shards[0]
                        .bpack_path
                        .as_deref()
                        .is_some_and(|p| paths_refer_to_same_file(p, anchor_path))
                {
                    overwrite_anchor_with_stub = true;
                }

                let s0_bp = dir.join(shard_bpack_rel(anchor_path, base_sid)?);
                let s0_tp = dir.join(shard_btomb_rel(anchor_path, base_sid)?);
                let migrated_tomb = self.shards[0].tombstone.clone();
                // Durable staging (#4971489600): `save_to_path` and `copy_file_atomic_synced`
                // both write a temp file, call `sync_all()`, atomically `rename`, and `sync_all()`
                // the parent directory before `persist_manifest_locked` commits `.bmanifest`.
                migrated_tomb.save_to_path(&s0_tp)?;
                if let Some(ref src_bp) = self.shards[0].bpack_path {
                    if src_bp.exists() && !paths_refer_to_same_file(src_bp, &s0_bp) {
                        copy_file_atomic_synced(src_bp, &s0_bp)?;
                    } else if !src_bp.exists() {
                        merge_bpacks_with_tokenizer(
                            &[(&self.shards[0].bpack, None)],
                            &s0_bp,
                            Some(tokenizer),
                            &opts,
                        )?;
                    }
                } else {
                    merge_bpacks_with_tokenizer(
                        &[(&self.shards[0].bpack, None)],
                        &s0_bp,
                        Some(tokenizer),
                        &opts,
                    )?;
                }

                if !self.mem_shards.is_empty() {
                    let refs: Vec<&MappedMemoryPack> =
                        self.mem_shards.iter().map(|m| m.bmem.as_ref()).collect();
                    let mbytes = merge_bmem_shards(&refs, Some(tokenizer))?;
                    let msid = prev_next_msid;
                    let target_bmem = dir.join(mem_shard_rel(anchor_path, msid)?);
                    write_bytes_atomic(&target_bmem, &mbytes, "mmigrate")?;
                    let mapped = std::sync::Arc::new(MappedMemoryPack::open(&target_bmem)?);
                    self.mem_shards = vec![OverlayMemoryShard {
                        mem_shard_id: msid,
                        level: 2,
                        bmem: mapped,
                        bmem_path: Some(target_bmem.clone()),
                        last_bmem_sig: file_signature(&target_bmem),
                    }];
                    self.next_mem_shard_id = msid.saturating_add(1);
                } else {
                    self.next_mem_shard_id = prev_next_msid;
                }

                let reopened = std::sync::Arc::new(Bpack::open(&s0_bp)?);
                let (migrated_tier, migrated_bloom) =
                    merged_shard_trust_and_bloom(&self.shards, false);
                self.tombstone_path = None;
                self.shards = vec![OverlayShard {
                    shard_id: base_sid,
                    level: 2,
                    trust_tier: migrated_tier,
                    origin_domain_bloom: migrated_bloom,
                    bpack: reopened,
                    bpack_path: Some(s0_bp.clone()),
                    tombstone: migrated_tomb,
                    tombstone_path: Some(s0_tp.clone()),
                    mirror_tombstone_path: None,
                    last_bpack_sig: file_signature(&s0_bp),
                    last_tomb_sig: file_signature(&s0_tp),
                    last_mirror_tomb_sig: None,
                    phonetic_index: std::sync::OnceLock::new(),
                }];
                self.bpack_path = Some(anchor_path.to_path_buf());
                self.manifest_path = Some(target_mpath);
                self.manifest_generation = prev_gen;
                self.next_shard_id = base_sid.saturating_add(1);
            } else {
                // One shard per trust tier, with `L2Verified` as the anchor when present.
                let mut tiers: Vec<TrustTier> = self.shards.iter().map(|s| s.trust_tier).collect();
                tiers.sort_unstable_by_key(|&t| (t != TrustTier::L2Verified, t));
                tiers.dedup();
                let mut targets = vec![anchor_path.to_path_buf()];
                for sid in 1..tiers.len() as u64 {
                    targets.push(dir.join(shard_bpack_rel(anchor_path, sid)?));
                }
                if self.shards.len() == 1 && self.shards[0].tombstone.dead_count() == 0 {
                    if let Some(ref src_bp) = self.shards[0].bpack_path {
                        if src_bp.exists() && !paths_refer_to_same_file(src_bp, anchor_path) {
                            copy_file_atomic_synced(src_bp, anchor_path)?;
                        } else if !src_bp.exists() {
                            merge_bpacks_with_tokenizer(
                                &[(&self.shards[0].bpack, None)],
                                anchor_path,
                                Some(tokenizer),
                                &opts,
                            )?;
                        }
                    } else {
                        merge_bpacks_with_tokenizer(
                            &[(&self.shards[0].bpack, None)],
                            anchor_path,
                            Some(tokenizer),
                            &opts,
                        )?;
                    }
                } else {
                    for (&tier, target) in tiers.iter().zip(&targets) {
                        let inputs: Vec<(&Bpack, Option<&Tombstone>)> = self
                            .shards
                            .iter()
                            .filter(|s| s.trust_tier == tier)
                            .map(|s| (s.bpack.as_ref(), Some(&s.tombstone)))
                            .collect();
                        merge_bpacks_with_tokenizer(&inputs, target, Some(tokenizer), &opts)?;
                    }
                }

                if !self.mem_shards.is_empty() {
                    let refs: Vec<&MappedMemoryPack> =
                        self.mem_shards.iter().map(|m| m.bmem.as_ref()).collect();
                    let mbytes = merge_bmem_shards(&refs, Some(tokenizer))?;
                    let target_bmem = bmem_path_for(anchor_path);
                    write_bytes_atomic(&target_bmem, &mbytes, "mmigrate")?;
                    let mapped = std::sync::Arc::new(MappedMemoryPack::open(&target_bmem)?);
                    self.mem_shards = vec![OverlayMemoryShard {
                        mem_shard_id: 0,
                        level: 2,
                        bmem: mapped,
                        bmem_path: Some(target_bmem.clone()),
                        last_bmem_sig: file_signature(&target_bmem),
                    }];
                }

                let mut migrated = Vec::with_capacity(tiers.len());
                for (sid, (tier, target)) in (0u64..).zip(tiers.into_iter().zip(targets)) {
                    let reopened = std::sync::Arc::new(Bpack::open(&target)?);
                    let clean_tomb = Tombstone::new(reopened.num_facts());
                    let new_tomb_path = if sid > 0 {
                        Some(dir.join(shard_btomb_rel(anchor_path, sid)?))
                    } else if self.tombstone_path.is_some() {
                        Some(anchor_path.with_extension("btomb"))
                    } else {
                        None
                    };
                    if let Some(ref tp) = new_tomb_path {
                        clean_tomb.save_to_path(tp)?;
                    }
                    migrated.push(OverlayShard {
                        shard_id: sid,
                        level: 2,
                        trust_tier: tier,
                        origin_domain_bloom: self
                            .shards
                            .iter()
                            .filter(|s| s.trust_tier == tier)
                            .fold(0, |acc, s| acc | s.origin_domain_bloom),
                        bpack: reopened,
                        bpack_path: Some(target.clone()),
                        tombstone: clean_tomb,
                        tombstone_path: new_tomb_path.clone(),
                        mirror_tombstone_path: None,
                        last_bpack_sig: file_signature(&target),
                        last_tomb_sig: new_tomb_path.as_deref().and_then(file_signature),
                        last_mirror_tomb_sig: None,
                        phonetic_index: std::sync::OnceLock::new(),
                    });
                }
                self.tombstone_path = migrated[0].tombstone_path.clone();
                self.next_shard_id = migrated.len() as u64;
                self.shards = migrated;
                self.bpack_path = Some(anchor_path.to_path_buf());
                self.manifest_path = Some(target_mpath);
                self.manifest_generation = 0;
                self.next_mem_shard_id = 1;
            }
        }
        if !self.delta_store.is_empty() {
            let (opts, _) = self.unified_build_options();
            let tiered_shards = self.compile_delta_shards_by_tier(tokenizer, &opts)?;
            let dir = anchor_parent_dir(anchor_path);
            for (shard_tier, l1_bytes) in tiered_shards {
                let sid = self.next_shard_id;
                self.next_shard_id = self.next_shard_id.saturating_add(1);

                let bpack_rel = shard_bpack_rel(anchor_path, sid)?;
                let btomb_rel = shard_btomb_rel(anchor_path, sid)?;
                let s_bp = dir.join(&bpack_rel);
                let s_tp = dir.join(&btomb_rel);
                write_bytes_atomic(&s_bp, &l1_bytes, "flush")?;
                let new_bpack = std::sync::Arc::new(Bpack::open(&s_bp)?);

                let mut dirty_shards = vec![false; self.shards.len()];
                for d in 0..new_bpack.num_facts() {
                    if let Some(meta) = new_bpack.fact_meta_v2(d) {
                        for (s_idx, sh) in self.shards.iter_mut().enumerate() {
                            if evaluate_biba_write(shard_tier, sh.trust_tier)
                                != BibaResolution::Supersede
                            {
                                continue;
                            }
                            if let Some(old_d) = find_bpack_dense_id(&sh.bpack, meta.fact_id_hash) {
                                if !sh.tombstone.is_dead(old_d) {
                                    sh.tombstone.mark_dead(old_d);
                                    dirty_shards[s_idx] = true;
                                }
                            }
                        }
                    }
                }
                for (s_idx, &dirty) in dirty_shards.iter().enumerate() {
                    if dirty {
                        let sh = &mut self.shards[s_idx];
                        if sh.tombstone_path.is_none() {
                            let rel = shard_btomb_rel(anchor_path, sh.shard_id)?;
                            sh.tombstone_path = Some(dir.join(rel));
                        }
                        sh.save_tombstone_paths()?;
                    }
                }

                let n_new = new_bpack.num_facts();
                self.shards.push(OverlayShard {
                    shard_id: sid,
                    level: 1,
                    trust_tier: shard_tier,
                    origin_domain_bloom: 0,
                    bpack: new_bpack,
                    bpack_path: Some(s_bp),
                    tombstone: Tombstone::new(n_new),
                    tombstone_path: Some(s_tp),
                    mirror_tombstone_path: None,
                    last_bpack_sig: None,
                    last_tomb_sig: None,
                    last_mirror_tomb_sig: None,
                    phonetic_index: std::sync::OnceLock::new(),
                });

                match self.maybe_merge_tiered_shards_locked(tokenizer, anchor_path, &opts) {
                    Ok(files) => retired_files.extend(files),
                    Err(e) if e.kind() == io::ErrorKind::Unsupported => {
                        // Defense-in-depth: if automatic tiered merge hits a non-mergeable
                        // opaque extension shard, skip only the merge and still persist `.bmanifest`
                        // so the newly flushed delta shard is never left orphaned on disk.
                    }
                    Err(e) => return Err(e),
                }
            }
            self.delta_store = Store::new();
            self.delta_index = Index::new();
            self.delta_facets.clear();
            self.delta_tiers.clear();
            self.delta_upsert_log.clear();
        }

        retired_files
            .extend(self.append_live_memory_to_lsm_shards_locked(tokenizer, anchor_path)?);
        self.persist_manifest_locked(anchor_path)?;
        // Step C (#4971489702): AFTER `.bmanifest` is durably persisted and directory-synced,
        // materialize a valid 0-fact `.bpack` anchor stub at `anchor_path` whenever shard 0
        // lives at a versioned shard filename. External callers checking `anchor_path.exists()`
        // (`babelea sync`, peer mounts) recognize the existing store, while `OverlayEngine::open`
        // reads `.bmanifest` first (and even without `.bmanifest`, a 0-fact stub never revives
        // any tombstoned fact!).
        let has_redirected_base = self.shards.first().is_some_and(|sh| {
            !sh.bpack_path
                .as_deref()
                .is_some_and(|p| paths_refer_to_same_file(p, anchor_path))
        });
        if has_redirected_base && (!anchor_path.exists() || overwrite_anchor_with_stub) {
            let empty_stub = compile_to_bytes(
                &Store::new(),
                &Index::new(),
                tokenizer,
                &BuildOptions::default(),
            );
            write_bytes_atomic(anchor_path, &empty_stub, "anchor_stub")?;
        }
        let mut keep_keys: HashSet<PathBuf> = HashSet::new();
        let mut keep_raw: Vec<PathBuf> = Vec::new();
        insert_protected_path(&mut keep_keys, &mut keep_raw, anchor_path);
        insert_protected_path(
            &mut keep_keys,
            &mut keep_raw,
            &manifest_path_for(anchor_path),
        );
        if let Some(ref ptp) = self.tombstone_path {
            insert_protected_path(&mut keep_keys, &mut keep_raw, ptp);
        }
        for sh in &self.shards {
            if let Some(ref sp) = sh.bpack_path {
                insert_protected_path(&mut keep_keys, &mut keep_raw, sp);
            }
            if let Some(ref tp) = sh.tombstone_path {
                insert_protected_path(&mut keep_keys, &mut keep_raw, tp);
            }
            if let Some(ref mtp) = sh.mirror_tombstone_path {
                insert_protected_path(&mut keep_keys, &mut keep_raw, mtp);
            }
        }
        for ms in &self.mem_shards {
            if let Some(ref mp) = ms.bmem_path {
                insert_protected_path(&mut keep_keys, &mut keep_raw, mp);
            }
        }
        for old_file in retired_files {
            if !path_is_protected(&old_file, &keep_keys, &keep_raw) {
                let _ = std::fs::remove_file(old_file);
            }
        }

        if let Some(ref wp) = self.wal_path {
            let unpersisted_tombs = self.unpersisted_shard_tombstone_ids();
            checkpoint_wal(wp, &self.memory_turn_log, &[], &unpersisted_tombs, &[])?;
        }
        self.refresh_disk_signatures();
        Ok(self.stats())
    }

    /// Cascading logarithmic Size-Tiered Merge: whenever `>= tier_merge_fanout` trailing shards
    /// share the same `level`, merges them (and any preceding shard satisfying
    /// `prev.live_facts() <= combined_live * size_tier_ratio`) into the next LSM level via
    /// zero-retokenize K-way binary streaming merge, leaving large `L2` base shards untouched.
    fn maybe_merge_tiered_shards_locked<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        anchor_path: &Path,
        opts: &BuildOptions,
    ) -> io::Result<Vec<PathBuf>> {
        let fanout = self.lsm_config.tier_merge_fanout.max(2);
        let ratio = self.lsm_config.size_tier_ratio.max(1);
        let max_shard_facts = self.lsm_config.max_shard_facts.max(1);
        const MAX_TIER_MERGE_ITERS: usize = 256;
        let dir = anchor_parent_dir(anchor_path);
        let mut retired_files: Vec<PathBuf> = Vec::new();

        for _ in 0..MAX_TIER_MERGE_ITERS {
            if self.shards.len() <= 1 {
                break;
            }
            let prev_shard_count = self.shards.len();
            let tail_last = self.shards.last().unwrap();
            // Shards carrying non-remappable opaque Infinite Context sections (Tags 21, 23, 24)
            // act as hard compaction boundaries so automatic tiered merges never fail or drop them,
            // while plain delta shards after the boundary continue tier-merging among themselves.
            if tail_last.bpack.has_opaque_infinite_extensions() {
                break;
            }
            let tail_level = tail_last.level;
            let tail_tier = tail_last.trust_tier;
            let mut run_start = self.shards.len() - 1;
            while run_start > 1
                && self.shards[run_start - 1].level == tail_level
                && self.shards[run_start - 1].trust_tier == tail_tier
                && !self.shards[run_start - 1]
                    .bpack
                    .has_opaque_infinite_extensions()
            {
                run_start -= 1;
            }
            let run_len = self.shards.len() - run_start;
            if run_len < fanout {
                break;
            }

            let mut merge_start = run_start;
            let mut combined_live: usize = self.shards[merge_start..]
                .iter()
                .map(OverlayShard::live_facts)
                .sum();

            while merge_start > 0 {
                let prev_sh = &self.shards[merge_start - 1];
                if prev_sh.trust_tier != tail_tier
                    || prev_sh.bpack.has_opaque_infinite_extensions()
                {
                    break;
                }
                let prev_live = prev_sh.live_facts();
                if prev_live <= combined_live.saturating_mul(ratio) {
                    combined_live = combined_live.saturating_add(prev_live);
                    merge_start -= 1;
                } else {
                    break;
                }
            }

            // The merge drops dead premises, and with them the trace of what no longer follows.
            for sh in &self.shards[merge_start..] {
                if sh.bpack.has_dead_relation_edge(&sh.tombstone) {
                    let dead = (0..sh.bpack.num_facts())
                        .filter(|&d| sh.tombstone.is_dead(d) && !sh.bpack.is_fact_derived(d))
                        .filter_map(|d| sh.bpack.fact_meta(d));
                    self.dead_shard_facts.extend(dead.map(|m| m.fact_id_hash));
                }
            }
            self.retract_shard_conclusions_locked(tokenizer)?;

            let merged_bloom = self.shards[merge_start..]
                .iter()
                .fold(0u64, |acc, s| acc | s.origin_domain_bloom);
            let promoted_level = tail_level.saturating_add(1).max(2);
            let partitions = {
                let inputs: Vec<(&Bpack, Option<&Tombstone>)> = self.shards[merge_start..]
                    .iter()
                    .map(|s| (s.bpack.as_ref(), Some(&s.tombstone)))
                    .collect();
                match merge_bpacks_partitioned_with_tokenizer(
                    &inputs,
                    max_shard_facts,
                    Some(tokenizer),
                    opts,
                ) {
                    Ok(parts) => parts,
                    Err(e) if e.kind() == io::ErrorKind::Unsupported => break,
                    Err(e) => return Err(e),
                }
            };

            let mut new_shards = Vec::with_capacity(partitions.len());
            for (p_idx, part_bytes) in partitions.into_iter().enumerate() {
                if merge_start == 0 && p_idx == 0 {
                    write_bytes_atomic(anchor_path, &part_bytes, "tier0")?;
                    let bp = std::sync::Arc::new(Bpack::open(anchor_path)?);
                    let nf = bp.num_facts();
                    let tomb = Tombstone::new(nf);
                    if let Some(ref tp) = self.tombstone_path {
                        if tp.exists() {
                            tomb.save_to_path(tp)?;
                        }
                    }
                    new_shards.push(OverlayShard {
                        shard_id: 0,
                        level: promoted_level,
                        trust_tier: tail_tier,
                        origin_domain_bloom: merged_bloom,
                        bpack: bp,
                        bpack_path: Some(anchor_path.to_path_buf()),
                        tombstone: tomb,
                        tombstone_path: self.tombstone_path.clone(),
                        mirror_tombstone_path: None,
                        last_bpack_sig: None,
                        last_tomb_sig: None,
                        last_mirror_tomb_sig: None,
                        phonetic_index: std::sync::OnceLock::new(),
                    });
                } else {
                    let sid = self.next_shard_id;
                    self.next_shard_id = self.next_shard_id.saturating_add(1);
                    let s_bp = dir.join(shard_bpack_rel(anchor_path, sid)?);
                    let s_tp = dir.join(shard_btomb_rel(anchor_path, sid)?);
                    write_bytes_atomic(&s_bp, &part_bytes, "tier")?;
                    let bp = std::sync::Arc::new(Bpack::open(&s_bp)?);
                    let nf = bp.num_facts();
                    new_shards.push(OverlayShard {
                        shard_id: sid,
                        level: promoted_level,
                        trust_tier: tail_tier,
                        origin_domain_bloom: merged_bloom,
                        bpack: bp,
                        bpack_path: Some(s_bp),
                        tombstone: Tombstone::new(nf),
                        tombstone_path: Some(s_tp),
                        mirror_tombstone_path: None,
                        last_bpack_sig: None,
                        last_tomb_sig: None,
                        last_mirror_tomb_sig: None,
                        phonetic_index: std::sync::OnceLock::new(),
                    });
                }
            }

            for old_sh in self.shards.drain(merge_start..) {
                if let Some(sp) = old_sh.bpack_path {
                    if !paths_refer_to_same_file(&sp, anchor_path) {
                        retired_files.push(sp);
                    }
                }
                if let Some(tp) = old_sh.tombstone_path {
                    if !self
                        .tombstone_path
                        .as_deref()
                        .is_some_and(|ptp| paths_refer_to_same_file(ptp, &tp))
                    {
                        retired_files.push(tp);
                    }
                }
            }
            let new_shard_count = new_shards.len();
            self.shards.extend(new_shards);

            if (promoted_level == tail_level && new_shard_count >= fanout)
                || self.shards.len() >= prev_shard_count
            {
                break;
            }
        }

        Ok(retired_files)
    }

    /// Prepare an $O(S)$-shard-snapshot major compaction plan across all `.bpack` shards + `delta_store`
    /// (`0` BPE decodes on `.bpack` v2 facts, preserving 64-bit `.bsrc` spans and `AliasCsr`),
    /// running localized multi-shard `TAG_RELATION_CSR` derivation/retraction strictly when relation edges changed.
    #[allow(clippy::type_complexity)]
    fn prepare_zero_retokenize_compaction<T: Tokenizer>(
        &self,
        tokenizer: &T,
    ) -> io::Result<(
        Vec<(std::sync::Arc<Bpack>, Tombstone)>,
        Vec<(TrustTier, Bpack)>,
        BuildOptions,
        HashSet<FactId>,
    )> {
        let mut shard_snaps: Vec<(std::sync::Arc<Bpack>, Tombstone)> = self
            .shards
            .iter()
            .map(|s| (std::sync::Arc::clone(&s.bpack), s.tombstone.clone()))
            .collect();
        let (opts, frozen_delta_ids) = self.unified_build_options();

        let has_dead_rel = shard_snaps
            .iter()
            .any(|(bp, tb)| bp.has_dead_relation_edge(tb));
        let per_shard_rel: Vec<Vec<u32>> = if has_dead_rel {
            for (bp, tb) in &mut shard_snaps {
                for d in 0..bp.num_facts() {
                    if bp.is_fact_derived(d) {
                        tb.mark_dead(d);
                    }
                }
            }
            shard_snaps
                .iter()
                .map(|(bp, tb)| bp.all_live_relation_premise_dense_ids(Some(tb)))
                .collect()
        } else {
            self.delta_relation_neighborhood(&shard_snaps)
        };
        let conclusions = self.derive_across_shards(tokenizer, &shard_snaps, &per_shard_rel);
        let delta_bpacks = self
            .compile_delta_with_conclusions(tokenizer, &opts, conclusions)
            .into_iter()
            .map(|(tier, bytes)| Ok((tier, Bpack::from_bytes(bytes)?)))
            .collect::<io::Result<Vec<_>>>()?;

        Ok((shard_snaps, delta_bpacks, opts, frozen_delta_ids))
    }

    /// Major `L2` consolidation: merges all `.bpack` shards (excluding tombstoned facts) +
    /// `delta_store` into `out_path` via zero-retokenize K-way binary merge, automatically
    /// splitting into size-capped `<= lsm_config.max_shard_facts` `.bpack` v2 partitions +
    /// `.bmanifest` when surviving facts exceed `max_shard_facts`.
    pub fn compact_to_path<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        out_path: &Path,
    ) -> io::Result<OverlayStats> {
        if self.pending_compaction.is_some() {
            let _ = self.finish_compaction()?;
        }
        let _lock = StoreLockGuard::acquire(self.lock_anchor_path().as_deref())?;
        let _ = self.sync_external_changes_locked(tokenizer)?;
        self.compact_to_path_locked(tokenizer, out_path)
    }

    fn compact_to_path_locked<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        out_path: &Path,
    ) -> io::Result<OverlayStats> {
        let (shard_snaps, delta_tiered_bpacks, opts, _) =
            self.prepare_zero_retokenize_compaction(tokenizer)?;

        let same_anchor = self
            .bpack_path
            .as_deref()
            .is_some_and(|p| paths_refer_to_same_file(p, out_path));
        let shard_tiers: Vec<(TrustTier, u64)> = self
            .shards
            .iter()
            .map(|s| (s.trust_tier, s.origin_domain_bloom))
            .collect();
        let tiered_partitions = match merge_partitions_by_tier(
            &shard_tiers,
            &shard_snaps,
            &delta_tiered_bpacks,
            shard_tiers
                .first()
                .copied()
                .unwrap_or((TrustTier::L2Verified, 0)),
            self.lsm_config.max_shard_facts,
            tokenizer,
            &opts,
        ) {
            Ok(parts) => parts,
            Err(e) if same_anchor && e.kind() == io::ErrorKind::Unsupported => {
                // In-place store persistence (#4971676695): keep opaque Infinite Context shards
                // untouched in place, durably flush any L0 delta/memory + tombstones into
                // `.bmanifest`, and consolidate trailing non-opaque shards.
                for (sh, (snap_bp, snap_tb)) in self.shards.iter_mut().zip(shard_snaps.iter()) {
                    let mut changed = false;
                    for d in 0..snap_bp.num_facts() {
                        if snap_tb.is_dead(d) && !sh.tombstone.is_dead(d) {
                            sh.tombstone.mark_dead(d);
                            changed = true;
                        }
                    }
                    if changed {
                        sh.save_tombstone_paths()?;
                    }
                }
                return self.compact_in_place_preserving_opaque_shards_locked(tokenizer, out_path);
            }
            Err(e) => return Err(e),
        };

        let mut retired_files: Vec<PathBuf> = Vec::new();
        if same_anchor {
            for sh in &self.shards {
                if let Some(ref sp) = sh.bpack_path {
                    retired_files.push(sp.clone());
                }
                if let Some(ref tp) = sh.tombstone_path {
                    if !self
                        .tombstone_path
                        .as_deref()
                        .is_some_and(|ptp| paths_refer_to_same_file(ptp, tp))
                    {
                        retired_files.push(tp.clone());
                    }
                }
            }
            for ms in &self.mem_shards {
                if let Some(ref mp) = ms.bmem_path {
                    retired_files.push(mp.clone());
                }
            }
        }
        let target_mpath = manifest_path_for(out_path);
        if target_mpath.exists() {
            if let Ok(old_m) = BmanifestV3::load_from_path(&target_mpath) {
                let tdir = anchor_parent_dir(out_path);
                for e in &old_m.entries {
                    retired_files.push(tdir.join(&e.bpack_rel));
                    if !e.btomb_rel.is_empty() {
                        retired_files.push(tdir.join(&e.btomb_rel));
                    }
                }
                for me in &old_m.mem_entries {
                    retired_files.push(tdir.join(&me.bmem_rel));
                }
            }
        }

        let dir = anchor_parent_dir(out_path);
        let mut new_shards = Vec::with_capacity(tiered_partitions.len());
        let mut keep_keys: HashSet<PathBuf> = HashSet::new();
        let mut keep_raw: Vec<PathBuf> = Vec::new();
        insert_protected_path(&mut keep_keys, &mut keep_raw, out_path);
        insert_protected_path(&mut keep_keys, &mut keep_raw, &target_mpath);
        if let Some(ref tp) = self.tombstone_path {
            insert_protected_path(&mut keep_keys, &mut keep_raw, tp);
        }

        for (p_idx, (part_tier, part_bloom, part_bytes)) in
            tiered_partitions.into_iter().enumerate()
        {
            if p_idx == 0 {
                write_bytes_atomic(out_path, &part_bytes, "compact")?;
                let bp = std::sync::Arc::new(Bpack::open(out_path)?);
                let nf = bp.num_facts();
                let tomb = Tombstone::new(nf);
                if let Some(ref p) = self.tombstone_path {
                    tomb.save_to_path(p)?;
                }
                new_shards.push(OverlayShard {
                    shard_id: 0,
                    level: 2,
                    trust_tier: part_tier,
                    origin_domain_bloom: part_bloom,
                    bpack: bp,
                    bpack_path: Some(out_path.to_path_buf()),
                    tombstone: tomb,
                    tombstone_path: self.tombstone_path.clone(),
                    mirror_tombstone_path: None,
                    last_bpack_sig: None,
                    last_tomb_sig: None,
                    last_mirror_tomb_sig: None,
                    phonetic_index: std::sync::OnceLock::new(),
                });
            } else {
                let sid = self.next_shard_id;
                self.next_shard_id = self.next_shard_id.saturating_add(1);
                let s_bp = dir.join(shard_bpack_rel(out_path, sid)?);
                let s_tp = dir.join(shard_btomb_rel(out_path, sid)?);
                write_bytes_atomic(&s_bp, &part_bytes, "compact")?;
                insert_protected_path(&mut keep_keys, &mut keep_raw, &s_bp);
                insert_protected_path(&mut keep_keys, &mut keep_raw, &s_tp);
                let bp = std::sync::Arc::new(Bpack::open(&s_bp)?);
                let nf = bp.num_facts();
                new_shards.push(OverlayShard {
                    shard_id: sid,
                    level: 2,
                    trust_tier: part_tier,
                    origin_domain_bloom: part_bloom,
                    bpack: bp,
                    bpack_path: Some(s_bp),
                    tombstone: Tombstone::new(nf),
                    tombstone_path: Some(s_tp),
                    mirror_tombstone_path: None,
                    last_bpack_sig: None,
                    last_tomb_sig: None,
                    last_mirror_tomb_sig: None,
                    phonetic_index: std::sync::OnceLock::new(),
                });
            }
        }

        // Consolidate all `.bmem` shards + live `L0` memory turns into `<out_stem>.bmem` v3 (`mmap`),
        // permanently removing compacted turns from `.bwal`!
        let target_bmem = bmem_path_for(out_path);
        if self.total_memory_turns() > 0 {
            let live_bmem = if self.memory.is_empty() {
                None
            } else {
                Some(MappedMemoryPack::from_bytes(
                    self.memory.to_bytes_with_tokenizer(tokenizer),
                )?)
            };
            let mut mrefs: Vec<&MappedMemoryPack> =
                self.mem_shards.iter().map(|m| m.bmem.as_ref()).collect();
            if let Some(ref lb) = live_bmem {
                mrefs.push(lb);
            }
            let merged_bmem = merge_bmem_shards(&mrefs, Some(tokenizer))?;
            write_bytes_atomic(&target_bmem, &merged_bmem, "mcompact")?;
            insert_protected_path(&mut keep_keys, &mut keep_raw, &target_bmem);
            let mapped = std::sync::Arc::new(MappedMemoryPack::open(&target_bmem)?);
            self.mem_shards = vec![OverlayMemoryShard {
                mem_shard_id: 0,
                level: 2,
                bmem: mapped,
                bmem_path: Some(target_bmem),
                last_bmem_sig: None,
            }];
            let saved_lex = self.memory.lexicon_clone();
            self.memory = MemoryIndex::new();
            self.memory.set_lexicon(saved_lex);
            self.memory_turn_log.clear();
        } else {
            self.mem_shards.clear();
        }

        self.shards = new_shards;
        self.bpack_path = Some(out_path.to_path_buf());
        self.persist_manifest_locked(out_path)?;
        for rf in retired_files {
            if !path_is_protected(&rf, &keep_keys, &keep_raw) {
                let _ = std::fs::remove_file(rf);
            }
        }

        self.delta_store = Store::new();
        self.delta_index = Index::new();
        self.delta_facets.clear();
        self.delta_tiers.clear();
        self.delta_upsert_log.clear();
        if let Some(wp) = &self.wal_path {
            checkpoint_wal(wp, &self.memory_turn_log, &[], &[], &[])?;
        }
        self.refresh_disk_signatures();

        Ok(self.stats())
    }

    fn compact_in_place_preserving_opaque_shards_locked<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        anchor_path: &Path,
    ) -> io::Result<OverlayStats> {
        // 1. Durably flush any live L0 `delta_store` facts and `memory` turns into LSM shard(s),
        //    persist all shard `.btomb` tombstones and `<anchor>.bmanifest`, and checkpoint WAL.
        self.flush_delta_to_lsm_locked(tokenizer, anchor_path)?;

        // 2. Consolidate all non-opaque trailing shards after the last opaque shard boundary
        //    into clean L2 shard(s) grouped by TrustTier so repeated incremental syncs/compactions
        //    reclaim tombstoned delta facts and keep shard count O(1).
        let mut retired_files: Vec<PathBuf> = Vec::new();
        let mut manifest_dirty = false;
        let dir = anchor_parent_dir(anchor_path);

        if let Some(last_opaque_idx) = self
            .shards
            .iter()
            .rposition(|s| s.bpack.has_opaque_infinite_extensions())
        {
            let tail_start = last_opaque_idx + 1;
            let tail_len = self.shards.len().saturating_sub(tail_start);
            let tail_needs_compaction = tail_len >= 2
                || (tail_len == 1 && self.shards[tail_start].tombstone.dead_count() > 0);

            if tail_needs_compaction {
                let (opts, _) = self.unified_build_options();
                let mut active_tail_tiers: std::collections::BTreeSet<u8> =
                    std::collections::BTreeSet::new();
                for sh in &self.shards[tail_start..] {
                    let live =
                        (sh.bpack.num_facts() as usize).saturating_sub(sh.tombstone.dead_count());
                    if live > 0 {
                        active_tail_tiers.insert(sh.trust_tier.as_u8());
                    }
                }
                let mut ordered_tiers: Vec<TrustTier> = active_tail_tiers
                    .into_iter()
                    .filter_map(TrustTier::from_u8)
                    .collect();
                if let Some(pos) = ordered_tiers.iter().position(|&t| t == TrustTier::L2Verified) {
                    let primary = ordered_tiers.remove(pos);
                    ordered_tiers.insert(0, primary);
                }

                let mut tail_partitions: Vec<(TrustTier, u64, Vec<u8>)> = Vec::new();
                for tier in ordered_tiers {
                    let mut tier_inputs: Vec<(&Bpack, Option<&Tombstone>)> = Vec::new();
                    let mut tier_bloom = 0u64;
                    for sh in &self.shards[tail_start..] {
                        let live = (sh.bpack.num_facts() as usize)
                            .saturating_sub(sh.tombstone.dead_count());
                        if sh.trust_tier == tier && live > 0 {
                            tier_inputs.push((sh.bpack.as_ref(), Some(&sh.tombstone)));
                            tier_bloom |= sh.origin_domain_bloom;
                        }
                    }
                    if tier_inputs.is_empty() {
                        continue;
                    }
                    let parts = merge_bpacks_partitioned_with_tokenizer(
                        &tier_inputs,
                        self.lsm_config.max_shard_facts,
                        Some(tokenizer),
                        &opts,
                    )?;
                    for part_bytes in parts {
                        tail_partitions.push((tier, tier_bloom, part_bytes));
                    }
                }

                let mut new_tail_shards = Vec::with_capacity(tail_partitions.len());
                for (part_tier, part_bloom, part_bytes) in tail_partitions {
                    let sid = self.next_shard_id;
                    self.next_shard_id = self.next_shard_id.saturating_add(1);
                    let s_bp = dir.join(shard_bpack_rel(anchor_path, sid)?);
                    let s_tp = dir.join(shard_btomb_rel(anchor_path, sid)?);
                    write_bytes_atomic(&s_bp, &part_bytes, "compact_tail")?;
                    let bp = std::sync::Arc::new(Bpack::open(&s_bp)?);
                    let nf = bp.num_facts();
                    new_tail_shards.push(OverlayShard {
                        shard_id: sid,
                        level: 2,
                        trust_tier: part_tier,
                        origin_domain_bloom: part_bloom,
                        bpack: bp,
                        bpack_path: Some(s_bp),
                        tombstone: Tombstone::new(nf),
                        tombstone_path: Some(s_tp),
                        mirror_tombstone_path: None,
                        last_bpack_sig: None,
                        last_tomb_sig: None,
                        last_mirror_tomb_sig: None,
                        phonetic_index: std::sync::OnceLock::new(),
                    });
                }

                for old_sh in self.shards.drain(tail_start..) {
                    if let Some(sp) = old_sh.bpack_path {
                        retired_files.push(sp);
                    }
                    if let Some(tp) = old_sh.tombstone_path {
                        retired_files.push(tp);
                    }
                }
                self.shards.extend(new_tail_shards);
                manifest_dirty = true;
            }
        }

        // 3. Consolidate multiple `.bmem` shards if more than one exists.
        if self.mem_shards.len() > 1 {
            let target_bmem = bmem_path_for(anchor_path);
            let mrefs: Vec<&MappedMemoryPack> =
                self.mem_shards.iter().map(|m| m.bmem.as_ref()).collect();
            let merged_bmem = merge_bmem_shards(&mrefs, Some(tokenizer))?;
            write_bytes_atomic(&target_bmem, &merged_bmem, "mcompact_opaque")?;
            let mapped = std::sync::Arc::new(MappedMemoryPack::open(&target_bmem)?);
            for old_ms in self.mem_shards.drain(..) {
                if let Some(mp) = old_ms.bmem_path {
                    retired_files.push(mp);
                }
            }
            self.mem_shards.push(OverlayMemoryShard {
                mem_shard_id: 0,
                level: 2,
                bmem: mapped,
                bmem_path: Some(target_bmem),
                last_bmem_sig: None,
            });
            manifest_dirty = true;
        }

        if manifest_dirty {
            self.persist_manifest_locked(anchor_path)?;
            let mut keep_keys: HashSet<PathBuf> = HashSet::new();
            let mut keep_raw: Vec<PathBuf> = Vec::new();
            insert_protected_path(&mut keep_keys, &mut keep_raw, anchor_path);
            insert_protected_path(
                &mut keep_keys,
                &mut keep_raw,
                &manifest_path_for(anchor_path),
            );
            if let Some(ref ptp) = self.tombstone_path {
                insert_protected_path(&mut keep_keys, &mut keep_raw, ptp);
            }
            for sh in &self.shards {
                if let Some(ref sp) = sh.bpack_path {
                    insert_protected_path(&mut keep_keys, &mut keep_raw, sp);
                }
                if let Some(ref tp) = sh.tombstone_path {
                    insert_protected_path(&mut keep_keys, &mut keep_raw, tp);
                }
                if let Some(ref mtp) = sh.mirror_tombstone_path {
                    insert_protected_path(&mut keep_keys, &mut keep_raw, mtp);
                }
            }
            for ms in &self.mem_shards {
                if let Some(ref mp) = ms.bmem_path {
                    insert_protected_path(&mut keep_keys, &mut keep_raw, mp);
                }
            }
            for rf in retired_files {
                if !path_is_protected(&rf, &keep_keys, &keep_raw) {
                    let _ = std::fs::remove_file(rf);
                }
            }
            self.refresh_disk_signatures();
        }

        Ok(self.stats())
    }
}
/// The alias registrations that ingest attached to the entities and the predicate of `fact`.
fn registered_aliases<T: Tokenizer>(fact: &Fact, tokenizer: &T) -> Vec<(String, String)> {
    let entities = fact.entities.iter().flat_map(|e| {
        e.alias_token_seqs.iter().map(|seq| (e.surface.clone(), tokenizer.decode(seq)))
    });
    let ids = fact.predicate_ids.iter().map(|id| (id.clone(), String::new()));
    let labels = fact.predicate_ids.first().into_iter().flat_map(|id| {
        fact.predicate_token_seqs.iter().map(|seq| (id.clone(), tokenizer.decode(seq)))
    });
    entities.chain(ids).chain(labels).collect()
}

fn first_pack_name(facet_mask: u64, bit_to_pack: &HashMap<u8, String>) -> String {
    if facet_mask != 0 {
        let bit = facet_mask.trailing_zeros() as u8;
        if let Some(name) = bit_to_pack.get(&bit) {
            return name.clone();
        }
    }
    "default".to_string()
}

fn truncate_wal_to(path: &Path, consumed: u64) -> io::Result<()> {
    let f = OpenOptions::new().write(true).open(path)?;
    f.set_len(consumed)?;
    f.sync_data()?;
    Ok(())
}

fn append_wal_record(path: &Path, tag: u8, payload: &[u8]) -> io::Result<()> {
    let payload_len = u32::try_from(payload.len()).map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidInput, "WAL payload exceeds u32::MAX")
    })?;
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    let start = f.metadata()?.len();
    let mut check = Vec::with_capacity(1 + payload.len());
    check.push(tag);
    check.extend_from_slice(payload);
    let crc = fnv1a(&check);

    let mut rec = Vec::with_capacity(8 + 5 + payload.len() + 8);
    if start == 0 {
        rec.extend_from_slice(&BWAL_MAGIC);
    }
    rec.push(tag);
    rec.extend_from_slice(&payload_len.to_le_bytes());
    rec.extend_from_slice(payload);
    rec.extend_from_slice(&crc.to_le_bytes());
    if let Err(e) = f.write_all(&rec).and_then(|()| f.sync_data()) {
        // Replay stops at a torn record, so one left here would hide every later record.
        let _ = f.set_len(start);
        return Err(e);
    }
    Ok(())
}

fn encode_wal_record_into(out: &mut Vec<u8>, tag: u8, payload: &[u8]) {
    let mut check = Vec::with_capacity(1 + payload.len());
    check.push(tag);
    check.extend_from_slice(payload);
    let crc = fnv1a(&check);

    out.push(tag);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    out.extend_from_slice(&crc.to_le_bytes());
}

/// Extract valid committed raw WAL frames starting at `start_offset` (skipping any torn EOF tail)
/// while excluding frames already present in `known_local_frames`.
fn collect_external_raw_wal_frames(
    path: &Path,
    start_offset: u64,
    known_local_frames: &mut HashMap<u64, usize>,
) -> Vec<u8> {
    let Ok(buf) = std::fs::read(path) else {
        return Vec::new();
    };
    if buf.len() < 8 || buf[..8] != BWAL_MAGIC {
        return Vec::new();
    }
    let mut pos = (start_offset as usize).max(8);
    if pos >= buf.len() {
        return Vec::new();
    }
    let mut extra = Vec::new();
    while pos.checked_add(5).is_some_and(|e| e <= buf.len()) {
        let tag = buf[pos];
        let payload_len =
            u32::from_le_bytes(buf[pos + 1..pos + 5].try_into().unwrap()) as usize;
        let Some(rec_end) = pos
            .checked_add(5)
            .and_then(|p| p.checked_add(payload_len))
            .and_then(|p| p.checked_add(8))
        else {
            break;
        };
        if rec_end > buf.len() {
            break;
        }
        let payload = &buf[pos + 5..pos + 5 + payload_len];
        let stored_crc = u64::from_le_bytes(
            buf[pos + 5 + payload_len..rec_end].try_into().unwrap(),
        );
        let mut check_slice = Vec::with_capacity(1 + payload.len());
        check_slice.push(tag);
        check_slice.extend_from_slice(payload);
        if fnv1a(&check_slice) != stored_crc {
            break;
        }
        let raw_frame = &buf[pos..rec_end];
        let frame_hash = fnv1a(raw_frame);
        let mut matched_local = false;
        if let Some(cnt) = known_local_frames.get_mut(&frame_hash) {
            if *cnt > 0 {
                *cnt -= 1;
                matched_local = true;
            }
        }
        if !matched_local {
            extra.extend_from_slice(raw_frame);
        }
        pos = rec_end;
    }
    extra
}

fn write_wal_relation_edge(buf: &mut Vec<u8>, e: &crate::fact::RelationEdge) {
    buf.push(e.kind.as_u8());
    write_str(buf, &e.subject);
    write_str(buf, &e.object);
    match &e.label {
        Some(lbl) => {
            buf.push(1);
            write_str(buf, lbl);
        }
        None => buf.push(0),
    }
}

fn read_wal_relation_edge(buf: &[u8], pos: &mut usize) -> Option<crate::fact::RelationEdge> {
    let kind = crate::fact::RelationKind::from_u8(read_u8(buf, pos)?)?;
    let subject = read_str(buf, pos)?;
    let object = read_str(buf, pos)?;
    let has_label = read_u8(buf, pos)?;
    let label = if has_label != 0 {
        Some(read_str(buf, pos)?)
    } else {
        None
    };
    Some(crate::fact::RelationEdge {
        kind,
        subject,
        object,
        label,
    })
}

fn write_wal_typed_edge(buf: &mut Vec<u8>, e: &crate::fact::TypedRelationEdge) {
    buf.push(e.kind.as_u8());
    write_str(buf, &e.subject);
    write_str(buf, &e.object);
    match &e.label {
        Some(lbl) => {
            buf.push(1);
            write_str(buf, lbl);
        }
        None => buf.push(0),
    }
    buf.extend_from_slice(&e.edge_flags.to_le_bytes());
}

fn read_wal_typed_edge(buf: &[u8], pos: &mut usize) -> Option<crate::fact::TypedRelationEdge> {
    let kind = crate::fact::TypedEdgeKind::from_u8(read_u8(buf, pos)?)?;
    let subject = read_str(buf, pos)?;
    let object = read_str(buf, pos)?;
    let has_label = read_u8(buf, pos)?;
    let label = if has_label != 0 {
        Some(read_str(buf, pos)?)
    } else {
        None
    };
    let edge_flags = read_u16(buf, pos)?;
    Some(crate::fact::TypedRelationEdge {
        kind,
        subject,
        object,
        label,
        edge_flags,
    })
}

fn encode_upsert_wal_payload(u: &WalUpsertEntry) -> (u8, Vec<u8>) {
    let has_edges = u.relation.is_some() || !u.extra_relations.is_empty() || !u.typed_edges.is_empty();
    let use_v3 = has_edges;
    let use_v2 = !use_v3 && u.trust_tier != TrustTier::L2Verified;
    let mut payload = Vec::new();
    if use_v3 || use_v2 {
        payload.push(u.trust_tier.as_u8());
    }
    payload.extend_from_slice(&u.day.to_le_bytes());
    write_str(&mut payload, &u.pack);
    match &u.title {
        Some(t) => {
            payload.push(1);
            write_str(&mut payload, t);
        }
        None => payload.push(0),
    }
    write_str(&mut payload, &u.text);
    if use_v3 {
        payload.extend_from_slice(&(u.aliases.len() as u32).to_le_bytes());
        for (s, a) in &u.aliases {
            write_str(&mut payload, s);
            write_str(&mut payload, a);
        }
        match &u.relation {
            Some(re) => {
                payload.push(1);
                write_wal_relation_edge(&mut payload, re);
            }
            None => payload.push(0),
        }
        payload.extend_from_slice(&(u.extra_relations.len() as u32).to_le_bytes());
        for re in &u.extra_relations {
            write_wal_relation_edge(&mut payload, re);
        }
        payload.extend_from_slice(&(u.typed_edges.len() as u32).to_le_bytes());
        for te in &u.typed_edges {
            write_wal_typed_edge(&mut payload, te);
        }
    } else if !u.aliases.is_empty() {
        payload.extend_from_slice(&(u.aliases.len() as u32).to_le_bytes());
        for (s, a) in &u.aliases {
            write_str(&mut payload, s);
            write_str(&mut payload, a);
        }
    }
    let tag = if use_v3 {
        WAL_TAG_UPSERT_V3
    } else if use_v2 {
        WAL_TAG_UPSERT_V2
    } else {
        WAL_TAG_UPSERT
    };
    (tag, payload)
}

fn build_upsert_wal_frame(u: &WalUpsertEntry) -> Vec<u8> {
    let (tag, payload) = encode_upsert_wal_payload(u);
    let mut frame = Vec::new();
    encode_wal_record_into(&mut frame, tag, &payload);
    frame
}

fn build_turn_wal_frame(t: &WalTurnEntry) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&t.day.to_le_bytes());
    write_str(&mut payload, &t.session_id);
    write_str(&mut payload, &t.turn_id);
    write_str(&mut payload, &t.text);
    let mut frame = Vec::new();
    encode_wal_record_into(&mut frame, WAL_TAG_MEMORY_TURN, &payload);
    frame
}

fn build_tombstone_wal_frame(fid: FactId) -> Vec<u8> {
    let mut frame = Vec::new();
    encode_wal_record_into(&mut frame, WAL_TAG_TOMBSTONE, &fid.to_le_bytes());
    frame
}

fn checkpoint_wal(
    path: &Path,
    turns: &[WalTurnEntry],
    surviving_upserts: &[WalUpsertEntry],
    surviving_tombstones: &[FactId],
    extra_external_frames: &[u8],
) -> io::Result<u64> {
    let mut buf = Vec::with_capacity(
        8 + turns.len() * 64
            + surviving_upserts.len() * 64
            + surviving_tombstones.len() * 24
            + extra_external_frames.len(),
    );
    buf.extend_from_slice(&BWAL_MAGIC);

    for &fid in surviving_tombstones {
        buf.extend_from_slice(&build_tombstone_wal_frame(fid));
    }
    for u in surviving_upserts {
        buf.extend_from_slice(&build_upsert_wal_frame(u));
    }
    for t in turns {
        buf.extend_from_slice(&build_turn_wal_frame(t));
    }
    let own_end = buf.len() as u64;
    buf.extend_from_slice(extra_external_frames);

    crate::bpack::write_atomic_bytes(path, &buf)?;
    Ok(own_end)
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn append_wal_upsert_entry(path: &Path, entry: &WalUpsertEntry) -> io::Result<()> {
    let (tag, payload) = encode_upsert_wal_payload(entry);
    append_wal_record(path, tag, &payload)
}

fn append_wal_tombstone(path: &Path, fact_id: FactId) -> io::Result<()> {
    append_wal_record(path, WAL_TAG_TOMBSTONE, &fact_id.to_le_bytes())
}

fn append_wal_memory_turn(
    path: &Path,
    day: Day,
    session_id: &str,
    turn_id: &str,
    text: &str,
) -> io::Result<()> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&day.to_le_bytes());
    write_str(&mut buf, session_id);
    write_str(&mut buf, turn_id);
    write_str(&mut buf, text);
    append_wal_record(path, WAL_TAG_MEMORY_TURN, &buf)
}

fn read_u8(buf: &[u8], pos: &mut usize) -> Option<u8> {
    let v = *buf.get(*pos)?;
    *pos += 1;
    Some(v)
}

fn read_u16(buf: &[u8], pos: &mut usize) -> Option<u16> {
    let end = pos.checked_add(2)?;
    let sl = buf.get(*pos..end)?;
    *pos = end;
    Some(u16::from_le_bytes(sl.try_into().ok()?))
}

fn read_u32(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let end = pos.checked_add(4)?;
    let sl = buf.get(*pos..end)?;
    *pos = end;
    Some(u32::from_le_bytes(sl.try_into().ok()?))
}

fn read_i64(buf: &[u8], pos: &mut usize) -> Option<i64> {
    let end = pos.checked_add(8)?;
    let sl = buf.get(*pos..end)?;
    *pos = end;
    Some(i64::from_le_bytes(sl.try_into().ok()?))
}

fn read_u64(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let end = pos.checked_add(8)?;
    let sl = buf.get(*pos..end)?;
    *pos = end;
    Some(u64::from_le_bytes(sl.try_into().ok()?))
}

fn read_str(buf: &[u8], pos: &mut usize) -> Option<String> {
    let len = read_u32(buf, pos)? as usize;
    let end = pos.checked_add(len)?;
    let sl = buf.get(*pos..end)?;
    *pos = end;
    String::from_utf8(sl.to_vec()).ok()
}


impl OverlayEngine {
    // ========================================================================
    // U2: Async Double-Buffer Compaction (zero foreground stall)
    // ========================================================================

    /// Returns `true` if a background compaction thread is currently in flight.
    pub fn is_compacting(&self) -> bool {
        self.pending_compaction.is_some()
    }

    /// Snapshot all live `.bpack` shards, `.bmem` shards, `delta_store`, and `memory` in $O(S)$
    /// and launch a background `std::thread` that writes the compacted `.bpack` (or partitioned
    /// `.bpack` v2 shards + staged `.bmem`) to unique temporary files. The atomic renames into
    /// `out_path`/shard paths, `.bmanifest` update, `.btomb`/`.bwal` checkpointing, and retired
    /// shard cleanup run under `StoreLockGuard` inside [`Self::poll_compaction`] /
    /// [`Self::wait_compaction`], preventing split-brain `.bpack`/`.btomb` windows or sibling WAL loss.
    /// Returns `Ok(false)` if a compaction is already in flight.
    pub fn start_async_compaction<T: Tokenizer + Send + Sync + 'static>(
        &mut self,
        tokenizer: std::sync::Arc<T>,
        out_path: PathBuf,
    ) -> io::Result<bool> {
        if self.pending_compaction.is_some() {
            return Ok(false);
        }

        let lock_target = self
            .lock_anchor_path()
            .unwrap_or_else(|| out_path.clone());
        let _lock = StoreLockGuard::acquire(Some(lock_target.as_path()))?;
        let _ = self.sync_external_changes_locked(tokenizer.as_ref())?;

        let (shard_snaps, delta_bpacks, opts, frozen_delta_ids) =
            self.prepare_zero_retokenize_compaction(tokenizer.as_ref())?;
        let mem_shard_snaps: Vec<std::sync::Arc<MappedMemoryPack>> = self
            .mem_shards
            .iter()
            .map(|m| std::sync::Arc::clone(&m.bmem))
            .collect();
        let frozen_turn_count = self.memory_turn_log.len();
        let frozen_live_bmem = if self.memory.is_empty() {
            None
        } else {
            Some(MappedMemoryPack::from_bytes(
                self.memory.to_bytes_with_tokenizer(tokenizer.as_ref()),
            )?)
        };

        let (compacted_tier, compacted_bloom) =
            merged_shard_trust_and_bloom(&self.shards, !delta_bpacks.is_empty());
        let max_shard_facts = self.lsm_config.max_shard_facts;
        let mut next_sid = self.next_shard_id;
        let next_msid = self.next_mem_shard_id.max(1);
        let next_gen = self.manifest_generation.saturating_add(1);
        let primary_tp = self.tombstone_path.clone();

        let shard_tiers: Vec<(TrustTier, u64)> =
            self.shards.iter().map(|s| (s.trust_tier, s.origin_domain_bloom)).collect();

        let mut retired_shard_files = Vec::new();
        if self
            .bpack_path
            .as_deref()
            .is_some_and(|p| paths_refer_to_same_file(p, &out_path))
        {
            for sh in self.shards.iter().skip(1) {
                if let Some(ref sp) = sh.bpack_path {
                    retired_shard_files.push(sp.clone());
                }
                if let Some(ref tp) = sh.tombstone_path {
                    if !self
                        .tombstone_path
                        .as_deref()
                        .is_some_and(|ptp| paths_refer_to_same_file(ptp, tp))
                    {
                        retired_shard_files.push(tp.clone());
                    }
                }
            }
            for ms in &self.mem_shards {
                if let Some(ref mp) = ms.bmem_path {
                    retired_shard_files.push(mp.clone());
                }
            }
        }
        let target_mpath = manifest_path_for(&out_path);
        if target_mpath.exists() {
            if let Ok(old_m) = BmanifestV3::load_from_path(&target_mpath) {
                let tdir = anchor_parent_dir(&out_path);
                for e in old_m.entries.iter().skip(1) {
                    retired_shard_files.push(tdir.join(&e.bpack_rel));
                    if !e.btomb_rel.is_empty() {
                        retired_shard_files.push(tdir.join(&e.btomb_rel));
                    }
                }
                for me in &old_m.mem_entries {
                    retired_shard_files.push(tdir.join(&me.bmem_rel));
                }
            }
        }

        let mut baseline = CompactionDiskBaseline {
            file_sigs: Vec::new(),
            tomb_sigs: Vec::new(),
            wal_state: self.wal_path.as_ref().map(|wp| {
                let (ino, len) = wal_ino_and_len(wp);
                (wp.clone(), ino, len)
            }),
        };
        if let Some(ref mp) = self.manifest_path {
            CompactionDiskBaseline::push_unique(&mut baseline.file_sigs, mp.clone());
        }
        CompactionDiskBaseline::push_unique(&mut baseline.file_sigs, target_mpath);
        CompactionDiskBaseline::push_unique(&mut baseline.file_sigs, out_path.clone());
        CompactionDiskBaseline::push_unique(&mut baseline.file_sigs, bmem_path_for(&out_path));
        if let Some(ref bp) = self.bpack_path {
            CompactionDiskBaseline::push_unique(&mut baseline.file_sigs, bp.clone());
            CompactionDiskBaseline::push_unique(&mut baseline.file_sigs, bmem_path_for(bp));
        }
        for sh in &self.shards {
            if let Some(ref sp) = sh.bpack_path {
                CompactionDiskBaseline::push_unique(&mut baseline.file_sigs, sp.clone());
            }
            if let Some(ref tp) = sh.tombstone_path {
                CompactionDiskBaseline::push_unique(&mut baseline.tomb_sigs, tp.clone());
            }
        }
        if let Some(ref tp) = self.tombstone_path {
            CompactionDiskBaseline::push_unique(&mut baseline.tomb_sigs, tp.clone());
        }
        for ms in &self.mem_shards {
            if let Some(ref mp) = ms.bmem_path {
                CompactionDiskBaseline::push_unique(&mut baseline.file_sigs, mp.clone());
            }
        }

        let pid = std::process::id();
        let seq0 = self.next_delta_salt;
        self.next_delta_salt = self.next_delta_salt.wrapping_add(1);
        let staged_anchor_path = path_with_suffix(&out_path, &format!(".async.{pid}.{seq0}.tmp"));
        let bmem_seq = self.next_delta_salt;
        self.next_delta_salt = self.next_delta_salt.wrapping_add(1);

        let handle = std::thread::spawn(move || -> io::Result<AsyncCompactionOutput> {
            let mut created_staged: Vec<PathBuf> = Vec::new();
            let res: io::Result<AsyncCompactionOutput> = (|| {
                let partitions = merge_partitions_by_tier(
                    &shard_tiers,
                    &shard_snaps,
                    &delta_bpacks,
                    (compacted_tier, compacted_bloom),
                    max_shard_facts,
                    tokenizer.as_ref(),
                    &opts,
                )?;
                if partitions.is_empty() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "compaction produced zero partitions",
                    ));
                }

                let dir = anchor_parent_dir(&out_path);
                let mut staged_extra_shards = Vec::new();
                let mut entries = Vec::with_capacity(partitions.len());

                for (p_idx, (part_tier, part_bloom, part_bytes)) in
                    partitions.into_iter().enumerate()
                {
                    if p_idx == 0 {
                        crate::bpack::write_atomic_bytes(&staged_anchor_path, &part_bytes)?;
                        created_staged.push(staged_anchor_path.clone());
                        let anchor_rel = out_path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .ok_or_else(|| {
                                io::Error::new(
                                    io::ErrorKind::InvalidInput,
                                    "invalid out_path filename",
                                )
                            })?
                            .to_string();
                        let btomb_rel = primary_tp
                            .as_deref()
                            .filter(|tp| {
                                normalize_overlay_path_key(&anchor_parent_dir(tp))
                                    == normalize_overlay_path_key(&dir)
                            })
                            .and_then(|tp| tp.file_name())
                            .and_then(|s| s.to_str())
                            .unwrap_or("")
                            .to_string();
                        entries.push(BmanifestV3Entry {
                            shard_id: 0,
                            level: 2,
                            trust_tier: part_tier,
                            origin_domain_bloom: part_bloom,
                            bpack_rel: anchor_rel,
                            btomb_rel,
                        });
                    } else {
                        let sid = next_sid;
                        next_sid = next_sid.saturating_add(1);
                        let bpack_rel = shard_bpack_rel(&out_path, sid)?;
                        let btomb_rel = shard_btomb_rel(&out_path, sid)?;
                        let s_bp = dir.join(&bpack_rel);
                        let s_tp = dir.join(&btomb_rel);
                        let staged_s_bp = path_with_suffix(
                            &s_bp,
                            &format!(".async.{pid}.{seq0}.{p_idx}.tmp"),
                        );
                        crate::bpack::write_atomic_bytes(&staged_s_bp, &part_bytes)?;
                        created_staged.push(staged_s_bp.clone());
                        entries.push(BmanifestV3Entry {
                            shard_id: sid,
                            level: 2,
                            trust_tier: part_tier,
                            origin_domain_bloom: part_bloom,
                            bpack_rel,
                            btomb_rel,
                        });
                        staged_extra_shards.push((sid, staged_s_bp, s_bp, s_tp));
                    }
                }

                let mut mrefs: Vec<&MappedMemoryPack> =
                    mem_shard_snaps.iter().map(|m| m.as_ref()).collect();
                if let Some(ref fl) = frozen_live_bmem {
                    mrefs.push(fl);
                }
                let mut mem_entries = Vec::new();
                let staged_bmem = if !mrefs.is_empty() {
                    let target_bmem = bmem_path_for(&out_path);
                    let mbytes = merge_bmem_shards(&mrefs, Some(tokenizer.as_ref()))?;
                    let staged_bmem_path = path_with_suffix(
                        &target_bmem,
                        &format!(".masync.{pid}.{bmem_seq}.tmp"),
                    );
                    crate::bpack::write_atomic_bytes(&staged_bmem_path, &mbytes)?;
                    created_staged.push(staged_bmem_path.clone());
                    if let Some(mrel) = target_bmem.file_name().and_then(|s| s.to_str()) {
                        mem_entries.push(BmemManifestEntry {
                            mem_shard_id: 0,
                            level: 2,
                            bmem_rel: mrel.to_string(),
                        });
                    }
                    Some((staged_bmem_path, target_bmem))
                } else {
                    None
                };

                let shard_tiers: Vec<(TrustTier, u64)> =
                    entries.iter().map(|e| (e.trust_tier, e.origin_domain_bloom)).collect();
                let manifest_to_write = if shard_tiers != [(TrustTier::L2Verified, 0)]
                {
                    Some(BmanifestV3 {
                        generation: next_gen,
                        next_shard_id: next_sid,
                        entries,
                        next_mem_shard_id: next_msid,
                        mem_entries,
                    })
                } else {
                    None
                };

                let extra_renamed = vec![false; staged_extra_shards.len()];
                Ok(AsyncCompactionOutput {
                    staged_anchor: (staged_anchor_path, out_path),
                    staged_extra_shards,
                    staged_bmem,
                    manifest_to_write,
                    shard_tiers,
                    manifest_generation: next_gen,
                    next_shard_id: next_sid,
                    next_mem_shard_id: next_msid,
                    anchor_renamed: false,
                    extra_renamed,
                    bmem_renamed: false,
                    manifest_committed: false,
                })
            })();
            if res.is_err() {
                for p in &created_staged {
                    let _ = std::fs::remove_file(p);
                }
            }
            res
        });

        self.pending_compaction = Some(PendingCompaction {
            job: Some(CompactionJob::Running(handle)),
            frozen_delta_ids,
            frozen_turn_count,
            concurrent_tombstones: HashSet::new(),
            local_wal_frame_hashes: HashMap::new(),
            retired_shard_files,
            baseline,
            external_conflict: false,
        });
        Ok(true)
    }

    /// Non-blocking poll: if the background compaction thread has finished,
    /// atomically swaps `self.shards` / `self.mem_shards` to the compacted outputs under
    /// `StoreLockGuard`, resets tombstones, drops only the frozen delta IDs (preserving concurrent
    /// and sibling-agent writes), and returns `Ok(Some(stats))`. Returns `Ok(None)` if still
    /// running or if discarded due to concurrent external disk modifications.
    pub fn poll_compaction(&mut self) -> io::Result<Option<OverlayStats>> {
        let ready = self.pending_compaction.as_ref().is_some_and(|p| match p.job.as_ref() {
            Some(CompactionJob::Running(h)) => h.is_finished(),
            Some(CompactionJob::Ready(_)) => true,
            None => true,
        });
        if !ready {
            return Ok(None);
        }
        self.finish_compaction()
    }

    /// Block until any in-flight background compaction completes and swap it in.
    /// Returns `Ok(None)` if no compaction is pending or if discarded due to concurrent
    /// external disk modifications.
    pub fn wait_compaction(&mut self) -> io::Result<Option<OverlayStats>> {
        if self.pending_compaction.is_none() {
            return Ok(None);
        }
        self.finish_compaction()
    }

    fn finish_compaction(&mut self) -> io::Result<Option<OverlayStats>> {
        if self.pending_compaction.is_none() {
            return Ok(None);
        }

        // Join background thread without prematurely consuming `pending_compaction`.
        let job = self.pending_compaction.as_mut().and_then(|p| p.job.take());
        match job {
            None => {
                self.pending_compaction = None;
                return Ok(None);
            }
            Some(CompactionJob::Running(handle)) => match handle.join() {
                Ok(Ok(out)) => {
                    if let Some(p) = self.pending_compaction.as_mut() {
                        p.job = Some(CompactionJob::Ready(Box::new(out)));
                    }
                }
                Ok(Err(e)) => {
                    self.pending_compaction = None;
                    return Err(e);
                }
                Err(_) => {
                    self.pending_compaction = None;
                    return Err(io::Error::other("background compaction thread panicked"));
                }
            },
            Some(CompactionJob::Ready(out)) => {
                if let Some(p) = self.pending_compaction.as_mut() {
                    p.job = Some(CompactionJob::Ready(out));
                }
            }
        }

        let lock_target = self.lock_anchor_path().unwrap_or_else(|| {
            match self.pending_compaction.as_ref().and_then(|p| p.job.as_ref()) {
                Some(CompactionJob::Ready(out)) => out.staged_anchor.1.clone(),
                _ => PathBuf::new(),
            }
        });
        let _lock = StoreLockGuard::acquire(Some(lock_target.as_path()))?;

        // Re-verify baseline disk signatures under lock before touching any live files.
        let external_conflict = {
            let p = self.pending_compaction.as_ref().unwrap();
            let already_committed = match p.job.as_ref() {
                Some(CompactionJob::Ready(out)) => out.any_committed(),
                _ => false,
            };
            !already_committed && (p.external_conflict || !p.baseline.matches_disk())
        };
        if external_conflict {
            if let Some(p) = self.pending_compaction.take() {
                if let Some(CompactionJob::Ready(out)) = p.job {
                    out.cleanup_staged();
                }
            }
            return Ok(None);
        }

        // Commit multi-file renames and manifest update while keeping `pending_compaction`
        // intact so any partial failure can be observed/retried without split-brain.
        {
            let p = self.pending_compaction.as_mut().unwrap();
            let Some(CompactionJob::Ready(out)) = p.job.as_mut() else {
                unreachable!();
            };
            for (idx, (_, staged_bp, final_bp, _)) in out.staged_extra_shards.iter().enumerate() {
                if !out.extra_renamed[idx] {
                    std::fs::rename(staged_bp, final_bp)?;
                    out.extra_renamed[idx] = true;
                }
            }
            if let Some((_, _, final_bp, _)) = out.staged_extra_shards.first() {
                crate::bpack::sync_parent_dir(final_bp)?;
            }
            if let Some((ref staged_m, ref final_m)) = out.staged_bmem {
                if !out.bmem_renamed {
                    std::fs::rename(staged_m, final_m)?;
                    out.bmem_renamed = true;
                }
            }
            if !out.anchor_renamed {
                std::fs::rename(&out.staged_anchor.0, &out.staged_anchor.1)?;
                out.anchor_renamed = true;
            }
            crate::bpack::sync_parent_dir(&out.staged_anchor.1)?;
            if !out.manifest_committed {
                let mpath = manifest_path_for(&out.staged_anchor.1);
                if let Some(ref m) = out.manifest_to_write {
                    m.save_atomic(&mpath)?;
                } else if mpath.exists() {
                    std::fs::remove_file(&mpath)?;
                }
                crate::bpack::sync_parent_dir(&mpath)?;
                out.manifest_committed = true;
            }
        }

        // Open all newly committed shards/memory packs and persist tombstones + WAL checkpoint
        // before mutating in-memory state or consuming `pending_compaction`.
        let (
            new_shards,
            new_mem_shards,
            keep_keys,
            keep_raw,
            unpersisted_tombstones,
            mpath,
            surviving_upserts,
            surviving_turns,
            preserved_wal_offset,
        ) = {
            let p = self.pending_compaction.as_ref().unwrap();
            let Some(CompactionJob::Ready(out)) = p.job.as_ref() else {
                unreachable!();
            };
            let mpath = manifest_path_for(&out.staged_anchor.1);
            let mut new_shards = Vec::with_capacity(1 + out.staged_extra_shards.len());
            let mut keep_keys: HashSet<PathBuf> = HashSet::new();
            let mut keep_raw: Vec<PathBuf> = Vec::new();
            insert_protected_path(&mut keep_keys, &mut keep_raw, &out.staged_anchor.1);
            insert_protected_path(&mut keep_keys, &mut keep_raw, &mpath);
            if let Some(ref tp) = self.tombstone_path {
                insert_protected_path(&mut keep_keys, &mut keep_raw, tp);
            }

            let new_base = std::sync::Arc::new(Bpack::open(&out.staged_anchor.1)?);
            let n0 = new_base.num_facts();
            new_shards.push(OverlayShard {
                shard_id: 0,
                level: 2,
                trust_tier: out.shard_tiers[0].0,
                origin_domain_bloom: out.shard_tiers[0].1,
                bpack: new_base,
                bpack_path: Some(out.staged_anchor.1.clone()),
                tombstone: Tombstone::new(n0),
                tombstone_path: self.tombstone_path.clone(),
                mirror_tombstone_path: None,
                last_bpack_sig: None,
                last_tomb_sig: None,
                last_mirror_tomb_sig: None,
                phonetic_index: std::sync::OnceLock::new(),
            });
            for ((sid, _, s_bp, s_tp), &(tier, bloom)) in
                out.staged_extra_shards.iter().zip(&out.shard_tiers[1..])
            {
                insert_protected_path(&mut keep_keys, &mut keep_raw, s_bp);
                insert_protected_path(&mut keep_keys, &mut keep_raw, s_tp);
                let bp = std::sync::Arc::new(Bpack::open(s_bp)?);
                let nf = bp.num_facts();
                new_shards.push(OverlayShard {
                    shard_id: *sid,
                    level: 2,
                    trust_tier: tier,
                    origin_domain_bloom: bloom,
                    bpack: bp,
                    bpack_path: Some(s_bp.clone()),
                    tombstone: Tombstone::new(nf),
                    tombstone_path: Some(s_tp.clone()),
                    mirror_tombstone_path: None,
                    last_bpack_sig: None,
                    last_tomb_sig: None,
                    last_mirror_tomb_sig: None,
                    phonetic_index: std::sync::OnceLock::new(),
                });
            }

            let mut unpersisted_tombstones: Vec<FactId> = Vec::new();
            for &fid in &p.concurrent_tombstones {
                for sh in &mut new_shards {
                    if let Some(dense_id) = find_bpack_dense_id(&sh.bpack, fid) {
                        sh.tombstone.mark_dead(dense_id);
                        if sh.tombstone_path.is_none() {
                            unpersisted_tombstones.push(fid);
                        }
                    }
                }
            }

            let mut new_mem_shards = Vec::new();
            if let Some((_, ref bmem_p)) = out.staged_bmem {
                insert_protected_path(&mut keep_keys, &mut keep_raw, bmem_p);
                let mapped = std::sync::Arc::new(MappedMemoryPack::open(bmem_p)?);
                new_mem_shards.push(OverlayMemoryShard {
                    mem_shard_id: 0,
                    level: 2,
                    bmem: mapped,
                    bmem_path: Some(bmem_p.clone()),
                    last_bmem_sig: None,
                });
            }

            for sh in &new_shards {
                if let Some(ref tp) = sh.tombstone_path {
                    if sh.tombstone.dead_count() > 0 || tp.exists() {
                        sh.tombstone.save_to_path(tp)?;
                    }
                }
            }

            let mut surviving_upserts = self.delta_upsert_log.clone();
            for entry in &mut surviving_upserts {
                entry.ids.retain(|id| !p.frozen_delta_ids.contains(id));
            }
            surviving_upserts.retain(|e| !e.ids.is_empty());

            let surviving_turns: Vec<WalTurnEntry> = if p.frozen_turn_count > 0 {
                self.memory_turn_log
                    .iter()
                    .skip(p.frozen_turn_count)
                    .cloned()
                    .collect()
            } else {
                self.memory_turn_log.clone()
            };

            let mut preserved_wal_offset: Option<u64> = None;
            if let Some(ref wp) = self.wal_path {
                // Preserve only sibling-agent WAL frames written after `wal_read_offset`,
                // excluding every frame emitted by this process during async compaction
                // (including reversed tombstones such as `refresh_file_facts` delete+reinsert).
                let mut local_hashes = p.local_wal_frame_hashes.clone();
                let extra_frames =
                    collect_external_raw_wal_frames(wp, self.wal_read_offset, &mut local_hashes);
                let own_end = checkpoint_wal(
                    wp,
                    &surviving_turns,
                    &surviving_upserts,
                    &unpersisted_tombstones,
                    &extra_frames,
                )?;
                if !extra_frames.is_empty() {
                    preserved_wal_offset = Some(own_end);
                }
            }

            (
                new_shards,
                new_mem_shards,
                keep_keys,
                keep_raw,
                unpersisted_tombstones,
                mpath,
                surviving_upserts,
                surviving_turns,
                preserved_wal_offset,
            )
        };
        let _ = unpersisted_tombstones;
        for sh in &new_shards {
            for d in (0..sh.bpack.num_facts()).filter(|&d| sh.tombstone.is_dead(d)) {
                self.dead_shard_facts.extend(sh.bpack.fact_meta(d).map(|m| m.fact_id_hash));
            }
        }

        // All fallible multi-file updates have succeeded: now atomically consume
        // `pending_compaction` and swap in-memory state.
        let pending = self.pending_compaction.take().unwrap();
        let Some(CompactionJob::Ready(out)) = pending.job else {
            unreachable!();
        };

        let mut surviving_store = Store::new();
        let mut surviving_index = Index::new();
        let mut surviving_facets = HashMap::new();
        for fact in self.delta_store.all_facts() {
            if !pending.frozen_delta_ids.contains(&fact.id) {
                let id = fact.id;
                if let Some(&mask) = self.delta_facets.get(&id) {
                    surviving_facets.insert(id, mask);
                }
                surviving_index.add(fact);
                surviving_store.insert(fact.clone());
            }
        }
        self.delta_store = surviving_store;
        self.delta_index = surviving_index;
        self.delta_facets = surviving_facets;
        self.delta_tiers.retain(|id, _| !pending.frozen_delta_ids.contains(id));
        self.delta_upsert_log = surviving_upserts;

        if pending.frozen_turn_count > 0 {
            let saved_lex = self.memory.lexicon_clone();
            let mut next_mem = MemoryIndex::new();
            next_mem.set_lexicon(saved_lex);
            for t in &surviving_turns {
                next_mem.add_turn_raw(t.session_id.clone(), t.turn_id.clone(), t.day, &t.text);
            }
            self.memory = next_mem;
            self.memory_turn_log = surviving_turns;
        }

        self.shards = new_shards;
        self.mem_shards = new_mem_shards;
        self.bpack_path = Some(out.staged_anchor.1);
        self.manifest_path = Some(mpath);
        self.manifest_generation = out.manifest_generation;
        self.next_shard_id = out.next_shard_id;
        self.next_mem_shard_id = out.next_mem_shard_id;

        for rf in pending.retired_shard_files {
            if !path_is_protected(&rf, &keep_keys, &keep_raw) {
                let _ = std::fs::remove_file(rf);
            }
        }

        self.refresh_disk_signatures();
        if let Some(own_end) = preserved_wal_offset {
            // Keep `wal_read_offset` before preserved sibling frames so the next
            // `sync_external_changes` replays them into this engine's memory.
            self.wal_read_offset = own_end;
        }
        Ok(Some(self.stats()))
    }
}

impl OverlayEngine {
    // ========================================================================
    // L1 + L2 + L3 + Stigmergy: Pre-Existing Cognitive State Operations
    // ========================================================================

    fn ensure_session_capacity(&mut self, session_id: &str) {
        if !self.sessions.contains_key(session_id) && self.sessions.len() >= MAX_OVERLAY_SESSIONS {
            if let Some(evict_key) = self
                .sessions
                .keys()
                .find(|k| k.as_str() != session_id)
                .cloned()
            {
                self.sessions.remove(&evict_key);
            }
        }
    }

    /// Explicitly pin a live `FactId` into `session_id`'s monotonic append-only resident KV prefix.
    pub fn pin_session_anchor(&mut self, session_id: &str, fact_id: FactId) -> bool {
        let toks = if let Some(f) = self.delta_store.get(fact_id) {
            if f.superseded_by.is_some() {
                return false;
            }
            f.block.tokens.clone()
        } else if let Some((s_idx, d)) = self.find_shard_location(fact_id) {
            self.shards[s_idx].bpack.fact_tokens(d)
        } else {
            return false;
        };
        let trusted = self
            .fact_trust_tier(fact_id)
            .is_some_and(|tier| shard_matches_trust_mask(tier, self.allowed_trust_mask));
        if toks.is_empty() || !trusted {
            return false;
        }
        self.ensure_session_capacity(session_id);
        let sess = self.sessions.entry(session_id.to_string()).or_default();
        if !sess.resident_anchors.iter().any(|(id, _)| *id == fact_id)
            && sess.resident_anchors.len() < sess.max_resident_anchors
        {
            sess.resident_anchors.push((fact_id, toks));
            sess.emitted_facts.insert(fact_id);
            return true;
        }
        false
    }
    /// Returns `true` if `fact_id` is still active (not deleted or tombstoned) in delta or shards.
    fn is_fact_live(&self, fact_id: FactId) -> bool {
        self.fact_trust_tier(fact_id).is_some()
    }

    /// Execute a Phase 6B monotonic KV-prefix lock + Tail Δ-Frame turn against an
    /// external [`crate::repack::kv_delta::KvMonotonicSessionLedger`] with default options.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_delta_session_turn_with_ledger<T: Tokenizer>(
        &self,
        tokenizer: &T,
        ledger: &mut crate::repack::kv_delta::KvMonotonicSessionLedger,
        session_id: &str,
        query: &str,
        turn1_prefix_budget: usize,
        delta_budget: usize,
        facet_mask: Option<u64>,
        top_k: usize,
    ) -> OverlayKvDeltaTurnResult {
        self.kv_delta_session_turn_with_ledger_options(
            tokenizer,
            ledger,
            session_id,
            query,
            turn1_prefix_budget,
            delta_budget,
            facet_mask,
            top_k,
            &KvDeltaQueryOptions::default(),
        )
    }

    /// Execute a Phase 6B monotonic KV-prefix lock + Tail Δ-Frame turn against an
    /// external [`crate::repack::kv_delta::KvMonotonicSessionLedger`] with full search options
    /// (`anchors`, `multihop`, `dedup`, `dedup_threshold`), supersession patch tracking, and
    /// ephemeral known-unknown attribute boundary detection.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_delta_session_turn_with_ledger_options<T: Tokenizer>(
        &self,
        tokenizer: &T,
        ledger: &mut crate::repack::kv_delta::KvMonotonicSessionLedger,
        session_id: &str,
        query: &str,
        turn1_prefix_budget: usize,
        delta_budget: usize,
        facet_mask: Option<u64>,
        top_k: usize,
        opts: &KvDeltaQueryOptions<'_>,
    ) -> OverlayKvDeltaTurnResult {
        self.kv_delta_turn_with_search(
            tokenizer,
            ledger,
            session_id,
            query,
            turn1_prefix_budget,
            delta_budget,
            opts,
            || {
                if opts.multihop {
                    self.search_multihop(tokenizer, query, opts.anchors, facet_mask, top_k.max(16))
                } else {
                    self.search(tokenizer, query, opts.anchors, facet_mask, top_k.max(16))
                }
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn kv_delta_turn_with_search<T: Tokenizer>(
        &self,
        tokenizer: &T,
        ledger: &mut crate::repack::kv_delta::KvMonotonicSessionLedger,
        session_id: &str,
        query: &str,
        turn1_prefix_budget: usize,
        delta_budget: usize,
        opts: &KvDeltaQueryOptions<'_>,
        search: impl FnOnce() -> (Vec<OverlayHit>, OverlaySearchStats),
    ) -> OverlayKvDeltaTurnResult {
        use crate::repack::kv_delta::{KvDeltaCandidate, KvDeltaConfig};
        use crate::repack::modal_packer::compute_content_bloom40_mask;

        let t0 = Instant::now();
        if turn1_prefix_budget == 0 || query.trim().is_empty() {
            return OverlayKvDeltaTurnResult {
                session_id: session_id.to_string(),
                turn: ledger.turn_count,
                passthrough: true,
                prefix_byte_identical: ledger.verify_prefix_integrity(),
                prefix_retention_ratio: ledger.prefix_retention_ratio(),
                prefix_text: ledger.prefix_text().to_string(),
                prefix_tokens: ledger.pinned_prefix_tokens,
                tail_delta_text: String::new(),
                delta_tokens: 0,
                delivered_text: String::new(),
                delivered_tokens: 0,
                unknown_boundary: None,
                confidence: crate::pack::PackConfidence::Insufficient,
                query_coverage: 0.0,
                suppressed_duplicate_tokens: 0,
                suppressed_duplicate_facts: 0,
                total_suppressed_duplicate_tokens: ledger.total_suppressed_duplicate_tokens,
                total_pinned_facts: ledger.pinned_fact_ids.len(),
                newly_emitted_fact_ids: Vec::new(),
                patch_count: 0,
                hits: Vec::new(),
                elapsed_us: t0.elapsed().as_micros(),
            };
        }

        let (raw_hits_unfiltered, stats) = search();
        let raw_hits = if opts.dedup {
            let dedup_budget = turn1_prefix_budget
                .max(delta_budget)
                .saturating_mul(2)
                .max(512);
            self.pack_hits_dedup(
                tokenizer,
                &raw_hits_unfiltered,
                dedup_budget,
                0.0,
                opts.dedup_threshold,
                stats,
            )
            .hits
        } else {
            raw_hits_unfiltered
        };

        let scored_items: Vec<(f64, Vec<u32>)> = raw_hits
            .iter()
            .take(8)
            .map(|h| (h.score, self.hit_tokens(h)))
            .collect();
        let conf = crate::pack::assess_hit_confidence(tokenizer, query, &scored_items);
        let no_match = raw_hits.is_empty() || (opts.anchors.is_empty() && conf.query_coverage == 0.0);

        if no_match && ledger.turn_count == 0 {
            return OverlayKvDeltaTurnResult {
                session_id: session_id.to_string(),
                turn: 0,
                passthrough: true,
                prefix_byte_identical: true,
                prefix_retention_ratio: 1.0,
                prefix_text: String::new(),
                prefix_tokens: 0,
                tail_delta_text: String::new(),
                delta_tokens: 0,
                delivered_text: String::new(),
                delivered_tokens: 0,
                unknown_boundary: None,
                confidence: conf.level,
                query_coverage: conf.query_coverage,
                suppressed_duplicate_tokens: 0,
                suppressed_duplicate_facts: 0,
                total_suppressed_duplicate_tokens: ledger.total_suppressed_duplicate_tokens,
                total_pinned_facts: ledger.pinned_fact_ids.len(),
                newly_emitted_fact_ids: Vec::new(),
                patch_count: 0,
                hits: Vec::new(),
                elapsed_us: t0.elapsed().as_micros(),
            };
        }

        let mut candidates: Vec<KvDeltaCandidate> = Vec::with_capacity(raw_hits.len());
        if !no_match {
            for h in &raw_hits {
                let text = self.hit_text(tokenizer, h).trim().to_string();
                if text.is_empty() {
                    continue;
                }
                let verbatim_tokens = tokenizer.encode_text(&text).len().max(1);
                let bloom40 = compute_content_bloom40_mask(&text);
                let (subject, attribute_key) =
                    crate::ingest::biba_manifest::BibaConflictTracker::slot_key_for_statement(
                        &text,
                    )
                    .unwrap_or_else(|| (String::new(), String::new()));

                let mut supersedes_fact_id = self.fact_supersedes.get(&h.fact_id).copied();
                let mut version_serial = self.fact_versions.get(&h.fact_id).copied().unwrap_or(1);
                if let Some((old_id, old_serial)) =
                    ledger.slot_active_revision_for(&subject, &attribute_key)
                {
                    if old_id != h.fact_id && !self.is_fact_live(old_id) {
                        if supersedes_fact_id.is_none() {
                            supersedes_fact_id = Some(old_id);
                        }
                        version_serial = version_serial.max(old_serial.saturating_add(1));
                    }
                }
                if let Some(old_id) = supersedes_fact_id {
                    if let Some((old_ser, _)) = ledger.emitted_record(old_id) {
                        version_serial = version_serial.max(old_ser.saturating_add(1));
                    }
                }

                candidates.push(KvDeltaCandidate {
                    fact_id: h.fact_id,
                    version_serial,
                    relevance: h.score.max(0.1),
                    bloom40,
                    verbatim_tokens,
                    skeleton_tokens: None,
                    tier: 2,
                    source_id: (h.fact_id as u32) % 64,
                    subject,
                    attribute_key,
                    value: text.clone(),
                    verbatim_span: text,
                    year_month: String::new(),
                    valid_from_year: None,
                    valid_to_year: None,
                    is_superseded: false,
                    supersedes_fact_id,
                });
            }
        }

        // Ephemeral missing-attribute detection (matches `session_turn` U4 boundary semantics
        // without mutating the immutable Turn-1 KV prefix).
        let unknown_boundary = if !no_match || !ledger.prefix_text().is_empty() {
            let mut eval_slots: Vec<String> = Vec::new();
            for line in ledger.prefix_text().lines() {
                let t = line.trim();
                if !t.is_empty() && !eval_slots.iter().any(|s| s == t) {
                    eval_slots.push(t.to_string());
                }
            }
            for c in &candidates {
                if !c.verbatim_span.is_empty()
                    && !eval_slots.iter().any(|s| s == &c.verbatim_span)
                {
                    eval_slots.push(c.verbatim_span.clone());
                }
            }
            if eval_slots.is_empty() {
                None
            } else {
                let r = crate::reasoning::reason_over_pack(query, &eval_slots);
                crate::reasoning::render_intrinsic_premise(query, &eval_slots, &conf, &r)
                    .unknown_boundary
            }
        } else {
            None
        };

        let cfg = KvDeltaConfig {
            turn1_prefix_budget,
            delta_budget,
            ..KvDeltaConfig::default()
        };
        let frame = ledger.advance_turn_with_tokenizer(query, &candidates, &cfg, tokenizer);
        let prefix_text = ledger.prefix_text().to_string();
        let emitted_set: HashSet<FactId> = frame.newly_emitted_fact_ids.iter().copied().collect();
        let matched_hits: Vec<OverlayHit> = raw_hits
            .into_iter()
            .filter(|h| emitted_set.contains(&h.fact_id))
            .collect();

        // Append ephemeral unknown-attribute notice to this turn's delivered text within budget,
        // never mutating `ledger.pinned_prefix_bytes`.
        let fit_with_notice = |base: &str, notice: &str, budget: usize| -> (String, usize) {
            if budget == 0 {
                return (String::new(), 0);
            }
            let notice = notice.trim();
            if notice.is_empty() {
                let toks = if base.is_empty() {
                    0
                } else {
                    tokenizer.encode_text(base).len()
                };
                return (base.to_string(), toks);
            }
            let mut lines: Vec<&str> = base.lines().filter(|l| !l.trim().is_empty()).collect();
            loop {
                let candidate = if lines.is_empty() {
                    notice.to_string()
                } else {
                    format!("{}
{}", lines.join("
"), notice)
                };
                let toks = tokenizer.encode_text(&candidate);
                if toks.len() <= budget {
                    return (candidate, toks.len());
                }
                if lines.pop().is_none() {
                    let truncated: Vec<TokenId> = toks.into_iter().take(budget).collect();
                    let dec = tokenizer.decode(&truncated);
                    return (dec, truncated.len());
                }
            }
        };

        let prefix_retention_ratio = frame.prefix_retention_ratio();
        let mut tail_delta_text = frame.tail_delta_payload;
        let mut delta_tokens = frame.delta_tokens;
        let (delivered_text, delivered_tokens) = if frame.turn == 1 {
            if let Some(ref notice) = unknown_boundary {
                fit_with_notice(&prefix_text, notice, turn1_prefix_budget)
            } else {
                (prefix_text.clone(), frame.prefix_tokens)
            }
        } else if let Some(ref notice) = unknown_boundary {
            let (fitted, fitted_toks) = fit_with_notice(&tail_delta_text, notice, delta_budget);
            tail_delta_text = fitted.clone();
            delta_tokens = fitted_toks;
            (fitted, fitted_toks)
        } else {
            (tail_delta_text.clone(), delta_tokens)
        };

        let passthrough = if frame.turn == 1 {
            delivered_text.is_empty()
        } else {
            delivered_text.is_empty() && frame.suppressed_duplicate_facts == 0
        };

        OverlayKvDeltaTurnResult {
            session_id: session_id.to_string(),
            turn: frame.turn,
            passthrough,
            prefix_byte_identical: frame.prefix_byte_identical,
            prefix_retention_ratio,
            prefix_text,
            prefix_tokens: frame.prefix_tokens,
            tail_delta_text,
            delta_tokens,
            delivered_text,
            delivered_tokens,
            unknown_boundary,
            confidence: conf.level,
            query_coverage: conf.query_coverage,
            suppressed_duplicate_tokens: frame.suppressed_duplicate_tokens,
            suppressed_duplicate_facts: frame.suppressed_duplicate_facts,
            total_suppressed_duplicate_tokens: ledger.total_suppressed_duplicate_tokens,
            total_pinned_facts: ledger.pinned_fact_ids.len(),
            newly_emitted_fact_ids: frame.newly_emitted_fact_ids,
            patch_count: frame.patches.len(),
            hits: matched_hits,
            elapsed_us: t0.elapsed().as_micros(),
        }
    }

    /// Execute a stateful Phase 6B monotonic KV-prefix lock + Tail Δ-Frame turn for `session_id`
    /// using the engine's resident session ledger with default options.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_delta_session_turn<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        session_id: &str,
        query: &str,
        turn1_prefix_budget: usize,
        delta_budget: usize,
        facet_mask: Option<u64>,
        top_k: usize,
    ) -> OverlayKvDeltaTurnResult {
        self.kv_delta_session_turn_with_options(
            tokenizer,
            session_id,
            query,
            turn1_prefix_budget,
            delta_budget,
            facet_mask,
            top_k,
            &KvDeltaQueryOptions::default(),
        )
    }

    /// Execute a stateful Phase 6B monotonic KV-prefix lock + Tail Δ-Frame turn for `session_id`
    /// using the engine's resident session ledger and explicit search options.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_delta_session_turn_with_options<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        session_id: &str,
        query: &str,
        turn1_prefix_budget: usize,
        delta_budget: usize,
        facet_mask: Option<u64>,
        top_k: usize,
        opts: &KvDeltaQueryOptions<'_>,
    ) -> OverlayKvDeltaTurnResult {
        self.with_session_ledger(session_id, |engine, ledger| {
            engine.kv_delta_session_turn_with_ledger_options(
                tokenizer,
                ledger,
                session_id,
                query,
                turn1_prefix_budget,
                delta_budget,
                facet_mask,
                top_k,
                opts,
            )
        })
    }

    fn with_session_ledger(
        &mut self,
        session_id: &str,
        run: impl FnOnce(
            &Self,
            &mut crate::repack::kv_delta::KvMonotonicSessionLedger,
        ) -> OverlayKvDeltaTurnResult,
    ) -> OverlayKvDeltaTurnResult {
        self.ensure_session_capacity(session_id);
        let sess = self.sessions.entry(session_id.to_string()).or_default();
        let mut ledger = std::mem::take(&mut sess.kv_ledger);
        let res = run(self, &mut ledger);
        if let Some(sess) = self.sessions.get_mut(session_id) {
            sess.kv_ledger = ledger;
        }
        res
    }

    /// Execute one stateful session turn combining:
    /// - **L2 Monotonic Append-Only Resident KV Prefix** (never drops active anchors across topic switches),
    /// - **L1 Unlabeled Epistemic World-State Premise & `U4` Known-Unknown Boundary** (zero meta-tags,
    ///   0 tokens on unrelated queries when no resident anchors exist, explicit boundary on missing attributes).
    pub fn session_turn<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        session_id: &str,
        query: &str,
        budget_tokens: usize,
        resident_ratio: f64,
        top_k: usize,
    ) -> OverlaySessionTurnResult {
        self.session_turn_with_optional_delta(
            tokenizer,
            session_id,
            query,
            budget_tokens,
            resident_ratio,
            top_k,
            None,
        )
        .0
    }

    /// Both session views use the same unfiltered multihop search. Keep their
    /// packing and reasoning separate: their resident prefixes can differ.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn session_turn_with_optional_delta<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        session_id: &str,
        query: &str,
        budget_tokens: usize,
        resident_ratio: f64,
        top_k: usize,
        delta_budget: Option<usize>,
    ) -> (OverlaySessionTurnResult, Option<OverlayKvDeltaTurnResult>) {
        let t0 = Instant::now();
        let delim = tokenizer.delimiter();
        let ratio = resident_ratio.clamp(0.10, 0.85);
        let resident_cap = ((budget_tokens as f64) * ratio).round() as usize;

        let alive_anchors: Vec<(FactId, Vec<TokenId>)> = {
            let existing = self
                .sessions
                .get(session_id)
                .map(|s| s.resident_anchors.clone())
                .unwrap_or_default();
            existing
                .into_iter()
                .filter(|(fid, _)| self.is_fact_alive(*fid))
                .collect()
        };

        let mut kept_anchors = Vec::new();
        let mut resident_prefix_tokens = Vec::new();
        let mut resident_sents = Vec::new();
        for (fid, toks) in &alive_anchors {
            let dc = if resident_prefix_tokens.is_empty() { 0 } else { 1 };
            if resident_prefix_tokens.len() + dc + toks.len()
                <= resident_cap.max(toks.len()).min(budget_tokens)
            {
                if dc == 1 {
                    resident_prefix_tokens.push(delim);
                }
                let clean = crate::reasoning::clean_premise_sentence(&tokenizer.decode(toks));
                if !clean.is_empty() {
                    resident_sents.push(clean);
                }
                resident_prefix_tokens.extend_from_slice(toks);
                kept_anchors.push((*fid, toks.clone()));
            }
        }
        let anchor_ids: HashSet<FactId> = kept_anchors.iter().map(|(id, _)| *id).collect();
        let resident_prefix_text = crate::reasoning::join_premise_sentences(&resident_sents);

        let (raw_hits, stats) = self.search_multihop(tokenizer, query, &[], None, top_k.max(16));
        self.ensure_session_capacity(session_id);
        let (seen_snapshot, recency_decay, last_prefix_snapshot, max_anchors, promotion_hits) = {
            let sess = self.sessions.entry(session_id.to_string()).or_default();
            // Keep all still-alive anchors across low-budget turns; only dead facts are pruned.
            sess.resident_anchors = alive_anchors;
            (
                sess.seen_counts.clone(),
                sess.recency_decay,
                sess.last_prefix_tokens.clone(),
                sess.max_resident_anchors,
                sess.promotion_hits,
            )
        };

        let mut tail_candidates: Vec<OverlayHit> = raw_hits
            .iter()
            .filter(|h| !anchor_ids.contains(&h.fact_id))
            .map(|h| {
                let seen = seen_snapshot.get(&h.fact_id).copied().unwrap_or(0);
                let mut adj = h.clone();
                adj.score *= recency_decay.powi(seen.min(8) as i32);
                adj
            })
            .collect();
        tail_candidates.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.fact_id.cmp(&b.fact_id))
        });

        let delim_between = if resident_prefix_tokens.is_empty() { 0 } else { 1 };
        let tail_budget = budget_tokens.saturating_sub(resident_prefix_tokens.len() + delim_between);
        let tail_packed = self.pack_hits_dedup(
            tokenizer,
            &tail_candidates,
            tail_budget,
            0.0,
            crate::text_norm::DEFAULT_DEDUP_THRESHOLD,
            stats,
        );

        let mut eval_scored: Vec<(f64, Vec<TokenId>)> = Vec::new();
        for h in &raw_hits {
            if anchor_ids.contains(&h.fact_id) {
                eval_scored.push((h.score, self.hit_tokens(h)));
            }
        }
        for h in &tail_packed.hits {
            eval_scored.push((h.score, self.hit_tokens(h)));
        }
        let any_resident_match = resident_sents
            .iter()
            .any(|s| crate::reasoning::fact_has_content_match(query, s));
        let (reasoning, turn_premise) = if raw_hits.is_empty() && !any_resident_match {
            (
                crate::reasoning::reason_over_pack(query, &[]),
                crate::reasoning::IntrinsicPremise {
                    mode: crate::reasoning::EpistemicMode::Silent,
                    premise_text: String::new(),
                    known_facts: Vec::new(),
                    unknown_boundary: None,
                },
            )
        } else {
            let conf = crate::pack::assess_hit_confidence(tokenizer, query, &eval_scored);
            let mut all_slots = resident_sents.clone();
            for ts in crate::serialize::split_pack_tokens_into_slots(tokenizer, &tail_packed.tokens)
            {
                if !all_slots.contains(&ts) {
                    all_slots.push(ts);
                }
            }
            let r = crate::reasoning::reason_over_pack(query, &all_slots);
            let tp = crate::reasoning::render_intrinsic_premise(query, &all_slots, &conf, &r);
            (r, tp)
        };

        let fit_tail_within_budget = |mut sents: Vec<String>, required_tail: Option<String>| -> (Vec<TokenId>, String) {
            if tail_budget == 0 {
                return (Vec::new(), String::new());
            }
            let build = |s: &[String], req: &Option<String>| -> (Vec<TokenId>, String) {
                let mut combined = s.to_vec();
                if let Some(r) = req {
                    combined.push(r.clone());
                }
                let txt = crate::reasoning::join_premise_sentences(&combined);
                let toks = if txt.is_empty() {
                    Vec::new()
                } else {
                    tokenizer.encode_text(&txt)
                };
                (toks, txt)
            };
            loop {
                let (toks, txt) = build(&sents, &required_tail);
                if toks.len() <= tail_budget {
                    return (toks, txt);
                }
                if sents.pop().is_none() {
                    let truncated: Vec<TokenId> = toks.into_iter().take(tail_budget).collect();
                    let dec = tokenizer.decode(&truncated);
                    return (truncated, dec);
                }
            }
        };

        let (fleeting_tail_tokens, fleeting_tail_text) = match turn_premise.mode {
            crate::reasoning::EpistemicMode::Silent => (Vec::new(), String::new()),
            crate::reasoning::EpistemicMode::KnownUnknownBoundary => {
                let known_tail: Vec<String> = turn_premise
                    .known_facts
                    .iter()
                    .filter(|s| !resident_sents.contains(s))
                    .cloned()
                    .collect();
                fit_tail_within_budget(known_tail, turn_premise.unknown_boundary.clone())
            }
            crate::reasoning::EpistemicMode::Intrinsic => {
                let known_tail: Vec<String> = turn_premise
                    .known_facts
                    .iter()
                    .filter(|s| !resident_sents.contains(s))
                    .cloned()
                    .collect();
                fit_tail_within_budget(known_tail, None)
            }
        };

        let shared_prefix_tokens = last_prefix_snapshot
            .iter()
            .zip(resident_prefix_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let prefix_reused = !last_prefix_snapshot.is_empty()
            && resident_prefix_tokens.starts_with(&last_prefix_snapshot);

        let tail_resolved: Vec<(FactId, Vec<TokenId>, String)> = tail_packed
            .hits
            .iter()
            .map(|h| {
                let ht = self.hit_tokens(h);
                let ch = crate::reasoning::clean_premise_sentence(&tokenizer.decode(&ht));
                (h.fact_id, ht, ch)
            })
            .collect();
        {
            let sess = self.sessions.entry(session_id.to_string()).or_default();
            sess.last_prefix_tokens = resident_prefix_tokens.clone();
            for k in crate::repack::extract_keys(query) {
                sess.seen_triggers.insert(k.to_ascii_lowercase());
            }
            for u in crate::reasoning::extract_content_units(query) {
                sess.seen_triggers.insert(u.to_ascii_lowercase());
            }
            if turn_premise.mode == crate::reasoning::EpistemicMode::Intrinsic {
                let mut proj_len = resident_prefix_tokens.len();
                for (fid, h_toks, clean_h) in tail_resolved {
                    if !turn_premise.known_facts.contains(&clean_h) {
                        continue;
                    }
                    sess.emitted_facts.insert(fid);
                    let cnt = sess.seen_counts.entry(fid).or_insert(0);
                    *cnt += 1;
                    if *cnt >= promotion_hits
                        && sess.resident_anchors.len() < max_anchors
                        && !sess.resident_anchors.iter().any(|(id, _)| *id == fid)
                    {
                        let dc = if proj_len == 0 { 0 } else { 1 };
                        if proj_len + dc + h_toks.len() <= resident_cap {
                            proj_len += dc + h_toks.len();
                            sess.resident_anchors.push((fid, h_toks));
                        }
                    }
                }
            }
        }

        let passthrough = turn_premise.mode == crate::reasoning::EpistemicMode::Silent;
        let full_premise_text = if passthrough {
            // Unmatched query: emit empty premise_text for clean normal LLM passthrough while
            // keeping resident_prefix_tokens intact in session state for future domain turns.
            String::new()
        } else if resident_prefix_text.is_empty() {
            fleeting_tail_text.clone()
        } else if fleeting_tail_text.is_empty() {
            resident_prefix_text.clone()
        } else {
            crate::reasoning::join_premise_sentences(&[
                resident_prefix_text.clone(),
                fleeting_tail_text.clone(),
            ])
        };
        let final_premise = crate::reasoning::IntrinsicPremise {
            mode: turn_premise.mode,
            premise_text: full_premise_text,
            known_facts: turn_premise.known_facts,
            unknown_boundary: turn_premise.unknown_boundary,
        };
        let best_synthesis = if turn_premise.mode == crate::reasoning::EpistemicMode::Intrinsic {
            reasoning.best_synthesis
        } else {
            None
        };

        let turn = OverlaySessionTurnResult {
            session_id: session_id.to_string(),
            passthrough,
            premise: final_premise,
            resident_prefix_tokens,
            resident_prefix_text,
            fleeting_tail_tokens,
            fleeting_tail_text,
            shared_prefix_tokens,
            prefix_reused,
            best_synthesis,
            elapsed_us: t0.elapsed().as_micros(),
        };
        let delta = delta_budget.map(|budget| {
            self.with_session_ledger(session_id, |engine, ledger| {
                engine.kv_delta_turn_with_search(
                    tokenizer,
                    ledger,
                    session_id,
                    query,
                    budget_tokens,
                    budget,
                    &KvDeltaQueryOptions::default(),
                    || (raw_hits, stats),
                )
            })
        });
        (turn, delta)
    }

    /// L3 Sub-Conscious Stream / Thought Delta Repack:
    /// inspects live user keystrokes or mid-generation `<think>` / code tokens, extracts
    /// **only newly appeared identifiers & entities** not yet processed in `session_id`,
    /// runs 2–3 hop + cross-script recall, and returns **only unseen delta facts** as
    /// unlabeled intrinsic prose.
    pub fn preconscious_delta_repack<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        session_id: &str,
        stream_text: &str,
        task_context: Option<&str>,
        budget_tokens: usize,
        top_k: usize,
    ) -> PreconsciousDeltaResult {
        let t0 = Instant::now();
        let resident_len = self
            .sessions
            .get(session_id)
            .map(|s| s.last_prefix_tokens.len())
            .unwrap_or(0);
        if stream_text.trim().is_empty() || budget_tokens == 0 {
            return PreconsciousDeltaResult {
                session_id: session_id.to_string(),
                triggered: false,
                novel_triggers: Vec::new(),
                delta_premise: String::new(),
                delta_slots: Vec::new(),
                delta_tokens: 0,
                resident_prefix_tokens: resident_len,
                elapsed_us: t0.elapsed().as_micros(),
            };
        }

        let mut candidate_triggers: Vec<String> = Vec::new();
        for id in crate::repack::extract_anchor_identifiers(stream_text) {
            if !candidate_triggers.contains(&id) {
                candidate_triggers.push(id);
            }
        }
        for k in crate::repack::extract_keys(stream_text) {
            if k.len() >= 4 && !candidate_triggers.iter().any(|x| x.eq_ignore_ascii_case(&k)) {
                candidate_triggers.push(k);
            }
        }
        for u in crate::reasoning::extract_content_units(stream_text) {
            if u.chars().count() >= 2
                && !candidate_triggers.iter().any(|x| x.eq_ignore_ascii_case(&u))
            {
                candidate_triggers.push(u);
            }
        }

        self.ensure_session_capacity(session_id);
        let (novel_triggers, already_emitted): (Vec<String>, HashSet<FactId>) = {
            let sess = self.sessions.entry(session_id.to_string()).or_default();
            let mut novel = Vec::new();
            for tr in candidate_triggers {
                let key = tr.to_ascii_lowercase();
                if sess.seen_triggers.insert(key) {
                    novel.push(tr);
                }
            }
            let mut emitted = sess.emitted_facts.clone();
            for (aid, _) in &sess.resident_anchors {
                emitted.insert(*aid);
            }
            (novel, emitted)
        };

        if novel_triggers.is_empty() {
            return PreconsciousDeltaResult {
                session_id: session_id.to_string(),
                triggered: false,
                novel_triggers,
                delta_premise: String::new(),
                delta_slots: Vec::new(),
                delta_tokens: 0,
                resident_prefix_tokens: resident_len,
                elapsed_us: t0.elapsed().as_micros(),
            };
        }

        let mut delta_q = novel_triggers.join(" ");
        if let Some(ctx) = task_context {
            if !ctx.trim().is_empty() {
                delta_q.push(' ');
                delta_q.push_str(ctx.trim());
            }
        }
        let anchors = crate::repack::extract_anchor_identifiers(stream_text);
        let (hits, _) = self.search_multihop(tokenizer, &delta_q, &anchors, None, top_k.max(16));

        let novel_phons: Vec<crate::reasoning::PhoneticToken> = novel_triggers
            .iter()
            .flat_map(|t| crate::reasoning::extract_phonetic_tokens(t))
            .collect();

        let mut unseen_decoded: Vec<(OverlayHit, Vec<TokenId>, String)> = Vec::new();
        for h in hits {
            if already_emitted.contains(&h.fact_id) {
                continue;
            }
            let toks = self.hit_tokens(&h);
            if toks.is_empty() {
                continue;
            }
            let dec = tokenizer.decode(&toks);
            unseen_decoded.push((h, toks, dec));
        }

        let mut active_bridges: Vec<String> = Vec::new();
        let mut keep = vec![false; unseen_decoded.len()];
        for (i, (_, _, dec)) in unseen_decoded.iter().enumerate() {
            let dec_low = dec.to_ascii_lowercase();
            let dec_ph = crate::reasoning::extract_phonetic_tokens(dec);
            let direct = novel_triggers
                .iter()
                .any(|nt| dec.contains(nt.as_str()) || dec_low.contains(&nt.to_ascii_lowercase()))
                || (!novel_phons.is_empty()
                    && crate::reasoning::count_cross_script_phonetic_hits(&novel_phons, &dec_ph)
                        > 0);
            if direct {
                keep[i] = true;
                for b in crate::reasoning::extract_rhs_bridge_entities(dec, &delta_q) {
                    if !active_bridges.iter().any(|x| x.eq_ignore_ascii_case(&b)) {
                        active_bridges.push(b);
                    }
                }
            }
        }
        for _hop in 0..2 {
            let mut next_b = Vec::new();
            for (i, (_, _, dec)) in unseen_decoded.iter().enumerate() {
                if keep[i] {
                    continue;
                }
                if active_bridges
                    .iter()
                    .any(|b| crate::reasoning::fact_lhs_mentions_entity(dec, b))
                {
                    keep[i] = true;
                    for nb in crate::reasoning::extract_rhs_bridge_entities(dec, &delta_q) {
                        if !active_bridges.iter().any(|x| x.eq_ignore_ascii_case(&nb))
                            && !next_b.iter().any(|x: &String| x.eq_ignore_ascii_case(&nb))
                        {
                            next_b.push(nb);
                        }
                    }
                }
            }
            if next_b.is_empty() {
                break;
            }
            active_bridges.extend(next_b);
        }

        let mut delta_slots = Vec::new();
        let mut used_tokens = 0usize;
        let mut dedup_pool: Vec<crate::text_norm::DedupSignature> = Vec::new();
        let mut newly_emitted_ids = Vec::new();

        for (i, (h, toks, dec)) in unseen_decoded.into_iter().enumerate() {
            if !keep[i] {
                continue;
            }
            let clean = crate::reasoning::clean_premise_sentence(&dec);
            if clean.is_empty() || delta_slots.contains(&clean) {
                continue;
            }
            let dc = if delta_slots.is_empty() { 0 } else { 1 };
            if used_tokens + dc + toks.len() > budget_tokens {
                continue;
            }
            let sig = crate::text_norm::DedupSignature::from_text(&clean);
            if sig.is_near_duplicate_of(&dedup_pool, crate::text_norm::DEFAULT_DEDUP_THRESHOLD) {
                continue;
            }
            dedup_pool.push(sig);
            used_tokens += dc + toks.len();
            newly_emitted_ids.push(h.fact_id);
            delta_slots.push(clean);
        }

        if !newly_emitted_ids.is_empty() {
            let sess = self.sessions.entry(session_id.to_string()).or_default();
            for fid in newly_emitted_ids {
                sess.emitted_facts.insert(fid);
                *sess.seen_counts.entry(fid).or_insert(0) += 1;
            }
        }

        let delta_premise = crate::reasoning::join_premise_sentences(&delta_slots);
        PreconsciousDeltaResult {
            session_id: session_id.to_string(),
            triggered: !delta_slots.is_empty(),
            novel_triggers,
            delta_premise,
            delta_slots,
            delta_tokens: used_tokens,
            resident_prefix_tokens: resident_len,
            elapsed_us: t0.elapsed().as_micros(),
        }
    }

    /// Multi-Wave Stigmergic Blackboard Recall across the primary `OverlayEngine` and all
    /// attached `peer_mounts`.
    pub fn stigmergic_pack<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query: &str,
        anchors: &[String],
        budget_tokens: usize,
        top_k: usize,
        max_waves: usize,
    ) -> OverlayStigmergyResult {
        let t0 = Instant::now();
        if query.trim().is_empty() || budget_tokens == 0 || top_k == 0 {
            return OverlayStigmergyResult {
                passthrough: true,
                waves_fired: 0,
                activated_shards: Vec::new(),
                blackboard_symbols: Vec::new(),
                intrinsic_premise: String::new(),
                slots: Vec::new(),
                total_tokens: 0,
                elapsed_us: t0.elapsed().as_micros(),
            };
        }

        let total_waves = max_waves.min(crate::reasoning::stigmergy_max_waves_cap()).clamp(1, 5);
        let search_all_shards = |q: &str, anc: &[String], k: usize| -> Vec<(String, OverlayHit, f64, Vec<TokenId>)> {
            let q_units = crate::reasoning::extract_content_units(q);
            let q_phons = crate::reasoning::extract_phonetic_tokens(q);
            let score_adjust = |raw_sc: f64, mult: f64, live_docs: usize, dec: &str| -> (f64, f64) {
                let scale_norm = (3.0 / ((live_docs.max(1) as f64 + 1.0).log2().max(1.0))).clamp(1.0, 3.0);
                let dec_low = dec.to_ascii_lowercase();
                let u_hits = q_units
                    .iter()
                    .filter(|u| dec.contains(u.as_str()) || dec_low.contains(&u.to_ascii_lowercase()))
                    .count();
                let p_hits = if q_phons.is_empty() {
                    0
                } else {
                    let active_phons =
                        crate::reasoning::filter_phonetic_tokens_for_lexical_matches(
                            q,
                            &q_phons,
                            &[dec.to_string()],
                        );
                    crate::reasoning::count_cross_script_phonetic_hits(
                        &active_phons,
                        &crate::reasoning::extract_phonetic_tokens(dec),
                    )
                };
                let boosted = raw_sc * scale_norm * mult + (u_hits as f64) * 2.5 + (p_hits as f64) * 0.75;
                let gate_sc = if live_docs <= 1 && raw_sc <= 0.0 {
                    (u_hits as f64) * 1.5
                } else {
                    raw_sc
                };
                (boosted, gate_sc)
            };

            let mut out = Vec::new();
            let p_mult = crate::federated::FederatedMount::domain_multiplier(
                q,
                crate::federated::PackDomain::General,
            );
            let p_live = self.stats().total_live;
            let (p_hits, _) = self.search(tokenizer, q, anc, None, k);
            for mut h in p_hits {
                let raw_sc = h.score;
                let toks = self.hit_tokens(&h);
                let dec = tokenizer.decode(&toks);
                let (boosted, gate_sc) = score_adjust(raw_sc, p_mult, p_live, &dec);
                h.score = boosted;
                out.push(("primary".to_string(), h, gate_sc, toks));
            }
            for (m_name, m_dom, m_eng) in &self.peer_mounts {
                let mult = crate::federated::FederatedMount::domain_multiplier(q, *m_dom);
                let m_live = m_eng.stats().total_live;
                let (m_hits, _) = m_eng.search(tokenizer, q, anc, None, k);
                for mut h in m_hits {
                    let raw_sc = h.score;
                    let toks = m_eng.hit_tokens(&h);
                    let dec = tokenizer.decode(&toks);
                    let (boosted, gate_sc) = score_adjust(raw_sc, mult, m_live, &dec);
                    h.score = boosted;
                    out.push((m_name.clone(), h, gate_sc, toks));
                }
            }
            out.sort_by(|a, b| {
                b.1.score
                    .partial_cmp(&a.1.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            out
        };

        let wave1 = search_all_shards(query, anchors, top_k.max(16));
        let top1_scored: Vec<(f64, Vec<TokenId>)> = wave1
            .iter()
            .take(1)
            .map(|(_, _, raw_sc, toks)| (*raw_sc, toks.clone()))
            .collect();
        let top1_conf = crate::pack::assess_hit_confidence(tokenizer, query, &top1_scored);
        if wave1.is_empty()
            || top1_conf.level == crate::pack::PackConfidence::Insufficient
            || top1_conf.top_score < 1.5
            || top1_conf.query_coverage < 0.20
        {
            return OverlayStigmergyResult {
                passthrough: true,
                waves_fired: 0,
                activated_shards: Vec::new(),
                blackboard_symbols: Vec::new(),
                intrinsic_premise: String::new(),
                slots: Vec::new(),
                total_tokens: 0,
                elapsed_us: t0.elapsed().as_micros(),
            };
        }

        let top_w1 = wave1[0].1.score;
        let mut seen_keys: HashSet<(String, FactId)> = HashSet::new();
        let mut activated_shards: Vec<(String, usize, f64)> = Vec::new();
        let mut coalition: Vec<(String, OverlayHit, Vec<TokenId>, String)> = Vec::new();
        let mut frontier: Vec<(String, String)> = Vec::new();

        for (sh, h, _, toks) in &wave1 {
            if frontier.len() < 6 && h.score >= top_w1 * 0.45 {
                seen_keys.insert((sh.clone(), h.fact_id));
                let dec = tokenizer.decode(toks);
                if !activated_shards.iter().any(|(n, w, _)| n == sh && *w == 1) {
                    activated_shards.push((sh.clone(), 1, h.score));
                }
                coalition.push((sh.clone(), h.clone(), toks.clone(), dec.clone()));
                frontier.push((sh.clone(), dec));
            }
        }

        let mut blackboard: Vec<String> = Vec::new();
        let mut waves_fired = 1usize;

        for wave in 2..=total_waves {
            if frontier.is_empty() {
                break;
            }
            let mut wave_syms = Vec::new();
            for (_, text) in &frontier {
                for sym in crate::federated::extract_stigmergic_blackboard_symbols(text, query) {
                    if wave_syms.len() < 6
                        && !blackboard.iter().any(|b| b.eq_ignore_ascii_case(&sym))
                    {
                        blackboard.push(sym.clone());
                        wave_syms.push(sym);
                    }
                }
            }
            if wave_syms.is_empty() {
                break;
            }

            let relay_q = wave_syms.join(" ");
            let cands = search_all_shards(&relay_q, &wave_syms, top_k.max(16));
            let root_shard = frontier.first().map(|(s, _)| s.as_str()).unwrap_or("");
            let decay = 0.88_f64.powi((wave - 1) as i32);
            let mut next_frontier = Vec::new();

            for (sh, mut h, _, toks) in cands {
                if seen_keys.contains(&(sh.clone(), h.fact_id)) {
                    continue;
                }
                let dec = tokenizer.decode(&toks);
                let resonates = wave_syms
                    .iter()
                    .any(|sym| crate::federated::fact_resonates_with_blackboard_symbol(&dec, sym));
                if !resonates {
                    continue;
                }
                seen_keys.insert((sh.clone(), h.fact_id));
                let cross_bonus = if sh != root_shard { 1.05 } else { 1.00 };
                let wave_cap = top_w1 * (0.95_f64.powi((wave - 1) as i32));
                h.score = (top_w1 * decay * cross_bonus).max(h.score * 0.80).min(wave_cap);
                next_frontier.push((sh, h, toks, dec));
            }

            if next_frontier.is_empty() {
                break;
            }
            waves_fired = wave;
            next_frontier.sort_by(|a, b| {
                b.1.score
                    .partial_cmp(&a.1.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            next_frontier.truncate(6);

            let mut nf_pairs = Vec::new();
            for (sh, h, toks, dec) in next_frontier {
                if !activated_shards
                    .iter()
                    .any(|(n, w, _)| n == &sh && *w == wave)
                {
                    activated_shards.push((sh.clone(), wave, h.score));
                }
                nf_pairs.push((sh.clone(), dec.clone()));
                coalition.push((sh, h, toks, dec));
            }
            frontier = nf_pairs;
        }

        let final_scored: Vec<(f64, Vec<TokenId>)> = coalition
            .iter()
            .take(8)
            .map(|(_, h, toks, _)| (h.score, toks.clone()))
            .collect();
        let final_conf = crate::pack::assess_hit_confidence(tokenizer, query, &final_scored);
        if final_conf.level == crate::pack::PackConfidence::Insufficient {
            return OverlayStigmergyResult {
                passthrough: true,
                waves_fired,
                activated_shards: Vec::new(),
                blackboard_symbols: Vec::new(),
                intrinsic_premise: String::new(),
                slots: Vec::new(),
                total_tokens: 0,
                elapsed_us: t0.elapsed().as_micros(),
            };
        }

        let mut slots = Vec::new();
        let mut used_tokens = 0usize;
        let mut dedup_pool: Vec<crate::text_norm::DedupSignature> = Vec::new();

        for (_, _, toks, dec) in coalition {
            let clean = crate::reasoning::clean_premise_sentence(&dec);
            if clean.is_empty() || slots.contains(&clean) {
                continue;
            }
            let dc = if slots.is_empty() { 0 } else { 1 };
            if used_tokens + dc + toks.len() > budget_tokens {
                continue;
            }
            let sig = crate::text_norm::DedupSignature::from_text(&clean);
            if sig.is_near_duplicate_of(&dedup_pool, crate::text_norm::DEFAULT_DEDUP_THRESHOLD) {
                continue;
            }
            dedup_pool.push(sig);
            used_tokens += dc + toks.len();
            slots.push(clean);
        }

        let passthrough = slots.is_empty();
        let intrinsic_premise = crate::reasoning::join_premise_sentences(&slots);
        OverlayStigmergyResult {
            passthrough,
            waves_fired,
            activated_shards,
            blackboard_symbols: blackboard,
            intrinsic_premise,
            slots,
            total_tokens: used_tokens,
            elapsed_us: t0.elapsed().as_micros(),
        }
    }

    /// Traverse `TAG_RELATION_CSR` across all shards in this `OverlayEngine` using a zero-allocation
    /// [`crate::fact::EdgeFilterMask`] and hub-degree decay `1.0 / (2.0 + deg as f32).log2()`
    /// (Phase 15, #119), respecting per-shard tombstones and returning up to `top_k` live [`OverlayHit`]s.
    pub fn collect_filtered_relation_hits(
        &self,
        seed_hashes: &[u64],
        mask: &crate::fact::EdgeFilterMask,
        top_k: usize,
    ) -> Vec<OverlayHit> {
        if seed_hashes.is_empty() || mask.max_hops == 0 || top_k == 0 {
            return Vec::new();
        }
        let mut hits = Vec::new();
        let mut seen_fact_ids: HashSet<FactId> = HashSet::new();
        for (shard_idx, shard) in self.shards.iter().enumerate() {
            let scored = shard.bpack.collect_filtered_relation_neighborhood(
                seed_hashes,
                mask,
                Some(&shard.tombstone),
            );
            for (dense_id, score) in scored {
                let Some(meta) = shard.bpack.fact_meta_v2(dense_id) else {
                    continue;
                };
                if seen_fact_ids.insert(meta.fact_id_hash) {
                    let source = if shard_idx == 0 {
                        OverlaySource::Base { dense_id }
                    } else {
                        OverlaySource::Shard {
                            shard_idx: shard_idx.min(u16::MAX as usize) as u16,
                            dense_id,
                        }
                    };
                    hits.push(OverlayHit {
                        fact_id: meta.fact_id_hash,
                        source,
                        score: score as f64,
                        anchor_matched: true,
                    });
                }
            }
        }
        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.fact_id.cmp(&b.fact_id))
        });
        hits.truncate(top_k);
        hits
    }

    /// Multi-wave selective-closure stigmergic recall across this `OverlayEngine` and its
    /// `peer_mounts` constrained by [`crate::fact::EdgeFilterMask`] with hub-degree decay
    /// (Phase 15, #119).
    pub fn stigmergic_pack_with_mask<T: Tokenizer>(
        &self,
        tokenizer: &T,
        seed_symbols: &[&str],
        budget_tokens: usize,
        top_k: usize,
        max_waves: usize,
        mask: &crate::fact::EdgeFilterMask,
    ) -> OverlayStigmergyResult {
        let t0 = Instant::now();
        if seed_symbols.is_empty() || budget_tokens == 0 || top_k == 0 || mask.max_hops == 0 {
            return OverlayStigmergyResult {
                passthrough: true,
                waves_fired: 0,
                activated_shards: Vec::new(),
                blackboard_symbols: Vec::new(),
                intrinsic_premise: String::new(),
                slots: Vec::new(),
                total_tokens: 0,
                elapsed_us: t0.elapsed().as_micros(),
            };
        }

        let total_waves = max_waves.min(mask.max_hops as usize).clamp(1, 5);
        let mut seed_hashes: Vec<u64> = seed_symbols
            .iter()
            .map(|s| crate::fact::fnv1a(s.to_lowercase().as_bytes()))
            .collect();
        let mut visited_hashes: HashSet<u64> = seed_hashes.iter().copied().collect();
        let mut seen_fact_ids: HashSet<FactId> = HashSet::new();
        let mut coalition: Vec<(String, OverlayHit, Vec<TokenId>, String)> = Vec::new();
        let mut activated_shards: Vec<(String, usize, f64)> = Vec::new();
        let blackboard: Vec<String> = seed_symbols.iter().map(|s| (*s).to_string()).collect();

        let single_hop_mask = mask.with_max_hops(1);
        let mut waves_fired = 0usize;

        for wave in 0..total_waves {
            if seed_hashes.is_empty() {
                break;
            }
            waves_fired = wave + 1;
            let mut next_hashes: Vec<u64> = Vec::new();

            let mut harvest_engine = |shard_label: &str, eng: &OverlayEngine| {
                let hits = eng.collect_filtered_relation_hits(&seed_hashes, &single_hop_mask, top_k);
                let mut best_wave_score = 0.0f64;
                for h in hits {
                    if !seen_fact_ids.insert(h.fact_id) {
                        continue;
                    }
                    let toks = eng.hit_tokens(&h);
                    if toks.is_empty() {
                        continue;
                    }
                    if h.score > best_wave_score {
                        best_wave_score = h.score;
                    }
                    let dec = tokenizer.decode(&toks);
                    coalition.push((shard_label.to_string(), h, toks, dec));
                }
                if best_wave_score > 0.0 {
                    activated_shards.push((shard_label.to_string(), wave, best_wave_score));
                }
                for sh in eng.shards() {
                    for &eh in &seed_hashes {
                        for edge in sh.bpack.relation_edges_by_hash_filtered(eh, &single_hop_mask) {
                            if !sh.tombstone.is_dead(edge.fact_dense_id)
                                && visited_hashes.insert(edge.dst_entity_hash)
                            {
                                next_hashes.push(edge.dst_entity_hash);
                            }
                        }
                    }
                }
            };

            harvest_engine("primary", self);
            for peer in &self.peer_mounts {
                harvest_engine(&peer.0, &peer.2);
            }
            seed_hashes = next_hashes;
        }

        coalition.sort_by(|a, b| {
            b.1.score
                .total_cmp(&a.1.score)
                .then_with(|| a.1.fact_id.cmp(&b.1.fact_id))
        });
        coalition.truncate(top_k);

        let mut slots = Vec::new();
        let mut used_tokens = 0usize;
        for (_, _, toks, dec) in coalition {
            let clean = crate::reasoning::clean_premise_sentence(&dec);
            if clean.is_empty() || slots.contains(&clean) {
                continue;
            }
            let dc = if slots.is_empty() { 0 } else { 1 };
            if used_tokens + dc + toks.len() > budget_tokens {
                continue;
            }
            used_tokens += dc + toks.len();
            slots.push(clean);
        }
        let intrinsic_premise = crate::reasoning::join_premise_sentences(&slots);
        OverlayStigmergyResult {
            passthrough: slots.is_empty(),
            waves_fired,
            activated_shards,
            blackboard_symbols: blackboard,
            intrinsic_premise,
            slots,
            total_tokens: used_tokens,
            elapsed_us: t0.elapsed().as_micros(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::O200kTokenizer;

    fn make_temp_bpack(dir: &Path, facts: &[&str]) -> PathBuf {
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let raws: Vec<RawFact> = facts
            .iter()
            .map(|s| RawFact {
                statement: (*s).to_string(),
                source_span: (0, s.len()),
                aliases: Vec::new(),
                title: None,
                ..Default::default()
            })
            .collect();
        ingest_raw_facts(&mut store, &mut index, &tok, &raws, "base", 19000);
        let p = dir.join("base.bpack");
        write_bpack(&p, &store, &index, &tok, &BuildOptions::default()).unwrap();
        p
    }

    #[test]
    fn source_batch_indexes_sibling_wal_writes_and_replays_deletes() {
        let dir = std::env::temp_dir().join(format!(
            "babelea_batch_wal_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let tok = O200kTokenizer::new();
        let bp = make_temp_bpack(&dir, &[]);
        let wal = dir.join("base.bwal");
        let open = || OverlayEngine::open_with_wal(&bp, None, Some(&wal), &tok).unwrap();
        let mut reader = open();
        let mut writer = open();
        let add = |engine: &mut OverlayEngine, name: &str| {
            engine
                .upsert_fact(&tok, name, name, Some(name), vec![], None)
                .unwrap()[0]
        };
        let old = add(&mut writer, "deleted");
        let keep = add(&mut writer, "untouched");
        let paths = ["added", "deleted", "empty", "missing"];
        reader
            .refresh_source_files(&tok, &paths, |path| {
                if path != "added" {
                    return Ok(vec![]);
                }
                Ok(vec![RawFact {
                    statement: "Current data.".into(),
                    source_span: (0, 13),
                    aliases: vec![],
                    title: None,
                    ..Default::default()
                }])
            })
            .unwrap();

        for engine in [reader, open()] {
            assert!(!engine.is_fact_alive(old));
            assert!(engine.is_fact_alive(keep));
            assert!(engine
                .delta_store
                .all_facts()
                .any(|f| f.source.title.as_deref() == Some("added")));
        }
        drop(writer);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wal_replays_upserts_tombstones_and_memory_turns_and_auto_compacts() {
        let dir = std::env::temp_dir().join(format!(
            "babelea_overlay_wal_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bpack_path = make_temp_bpack(&dir, &["Mercury is the closest planet to the Sun."]);
        let tomb_path = dir.join("base.btomb");
        let wal_path = dir.join("base.bwal");
        let tok = O200kTokenizer::new();

        {
            let mut eng = OverlayEngine::open_with_wal(
                &bpack_path,
                Some(&tomb_path),
                Some(&wal_path),
                &tok,
            )
            .unwrap();
            eng.upsert_fact(&tok, "Mars has two small moons.", "live", None, Vec::new(), None)
                .unwrap();
            eng.append_memory_turn(&tok, "s1", "t1", 19800, "Alice: I bought a ceramic teapot.")
                .unwrap();
            assert_eq!(eng.stats().delta_facts, 1);
            assert_eq!(eng.stats().memory_turns, 1);
        }

        // Reopen after simulated crash: WAL restores both delta fact and memory turn.
        let mut eng2 = OverlayEngine::open_with_wal(
            &bpack_path,
            Some(&tomb_path),
            Some(&wal_path),
            &tok,
        )
        .unwrap();
        assert_eq!(eng2.stats().delta_facts, 1);
        assert_eq!(eng2.stats().memory_turns, 1);

        // Unified hybrid pack combines knowledge + episodic memory within exact budget.
        let hp = eng2.hybrid_pack(&tok, "Mars moons ceramic teapot", None, &[], None, 64, 0.5);
        assert!(hp.total_tokens <= 64);
        assert!(!hp.knowledge_pack.hits.is_empty());
        assert!(!hp.memory_pack.hits.is_empty());

        // Auto-compaction merges delta into compacted .bpack when threshold is hit.
        let compact_path = dir.join("compacted.bpack");
        eng2.set_auto_compact(2, compact_path.clone());
        eng2.upsert_fact(&tok, "Jupiter is a gas giant.", "live", None, Vec::new(), None)
            .unwrap();
        assert_eq!(eng2.stats().delta_facts, 0);
        assert!(eng2.stats().base_facts >= 3);
        assert!(compact_path.exists());

        // Regression check (Issue #1): drop eng2 and reopen compacted .bpack with same WAL;
        // saved memory turns must survive compaction + restart without loss or duplication.
        drop(eng2);
        let mut eng3 = OverlayEngine::open_with_wal(
            &compact_path,
            Some(&tomb_path),
            Some(&wal_path),
            &tok,
        )
        .unwrap();
        assert_eq!(eng3.stats().delta_facts, 0);
        assert_eq!(eng3.stats().memory_turns, 1);
        let hp3 = eng3.hybrid_pack(&tok, "ceramic teapot", None, &[], None, 64, 0.5);
        assert_eq!(hp3.memory_pack.hits.len(), 1);
        assert_eq!(hp3.memory_pack.hits[0].turn_id, "t1");

        // Repeat compaction and reopening: turn must still be restored exactly once.
        eng3.compact_to_path(&tok, &compact_path).unwrap();
        drop(eng3);
        let eng4 = OverlayEngine::open_with_wal(
            &compact_path,
            Some(&tomb_path),
            Some(&wal_path),
            &tok,
        )
        .unwrap();
        assert_eq!(eng4.stats().memory_turns, 1);
        let hp4 = eng4.hybrid_pack(&tok, "ceramic teapot", None, &[], None, 64, 0.5);
        assert_eq!(hp4.memory_pack.hits.len(), 1);
        assert_eq!(hp4.memory_pack.hits[0].turn_id, "t1");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unflushed_l0_facts_stay_out_of_verified_search() {
        let dir = std::env::temp_dir().join(format!("babelea_l0_search_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tok = O200kTokenizer::new();
        let base = make_temp_bpack(&dir, &["Redis listens on port 6379."]);
        let mut eng = OverlayEngine::open(&base, None).unwrap();
        for (text, tier) in [
            ("Staging rumor claims MD5 checksums.", TrustTier::L0Staging),
            ("Vault signs releases with Ed25519 checksums.", TrustTier::L2Verified),
        ] {
            eng.upsert_fact_with_biba_policy(&tok, text, "sec", None, vec![], tier).unwrap();
        }
        let texts = |mask: u8, multihop: bool| -> Vec<String> {
            let hits = if multihop {
                eng.search_multihop(&tok, "MD5 checksums", &[], None, 10).0
            } else {
                eng.search_with_trust_mask(&tok, "MD5 checksums", &[], None, mask, 10).0
            };
            hits.iter().map(|h| eng.hit_text(&tok, h)).collect()
        };
        let verified = ["Vault signs releases with Ed25519 checksums."];
        assert_eq!(texts(TRUST_MASK_VERIFIED_DEFAULT, false), verified);
        assert_eq!(texts(TRUST_MASK_VERIFIED_DEFAULT, true), verified);
        assert_eq!(texts(u8::MAX, false).len(), 2);
        assert_eq!(
            texts(TrustTier::L0Staging.bit_mask(), false),
            ["Staging rumor claims MD5 checksums."]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cross_layer_auto_supersession_tombstones_older_base_fact() {
        let dir = std::env::temp_dir().join(format!(
            "babelea_overlay_super_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bpack_path = make_temp_bpack(&dir, &["Alice works at Acme Corp in Tokyo."]);
        let tok = O200kTokenizer::new();
        let mut eng = OverlayEngine::open(&bpack_path, None).unwrap();
        assert_eq!(eng.stats().base_dead, 0);

        let (inserted, superseded) = eng
            .upsert_fact_auto_supersede(
                &tok,
                "Alice works at Globex Corp in Osaka.",
                "live",
                None,
                Vec::new(),
            )
            .unwrap();
        assert_eq!(inserted.len(), 1);
        assert_eq!(superseded.len(), 1);
        assert_eq!(eng.stats().base_dead, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_new_fact_replaces_only_facts_about_its_own_subject() {
        let root = std::env::temp_dir().join(format!("babelea_subject_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let tok = O200kTokenizer::new();
        let mut case = 0;
        // (existing, incoming, replaced)
        for (old, new, replaced) in [
            ("Lyon is located in Rhone.", "Rhone is located in France.", false),
            ("Lyon is located in Rhone in France.", "Rhone is located in France.", false),
            ("Bob works with Alice.", "Alice works at Acme Corp.", false),
            ("Billing is hosted on port 5432.", "OS port is 5433.", false),
            ("監視サーバーは東京リージョンにある。", "東京リージョンは監視サーバーを収容する。", false),
            ("Alice works at Acme Corp.", "Alice works at Globex Corp.", true),
            ("Production database port is 5432.", "Database port is 5433.", true),
            ("本番環境は東京リージョンである。", "本番環境は大阪リージョンである。", true),
        ] {
            // Once against a fact in the base pack, once against a fact in the live delta.
            for in_delta in [false, true] {
                for biba in [false, true] {
                    case += 1;
                    let dir = root.join(case.to_string());
                    std::fs::create_dir_all(&dir).unwrap();
                    let mut eng = if in_delta {
                        let empty = make_temp_bpack(&dir, &["Unrelated filler statement."]);
                        let mut eng = OverlayEngine::open(&empty, None).unwrap();
                        eng.upsert_fact(&tok, old, "p", None, vec![], None).unwrap();
                        eng
                    } else {
                        let base = make_temp_bpack(&dir, &[old]);
                        OverlayEngine::open(&base, None).unwrap()
                    };
                    let superseded = if biba {
                        eng.upsert_fact_with_biba_policy(
                            &tok,
                            new,
                            "p",
                            None,
                            vec![],
                            TrustTier::L2Verified,
                        )
                        .unwrap()
                        .superseded_ids
                    } else {
                        eng.upsert_fact_auto_supersede(&tok, new, "p", None, vec![]).unwrap().1
                    };
                    assert_eq!(
                        superseded.len(),
                        usize::from(replaced),
                        "{old} / {new} (delta {in_delta}, biba {biba})"
                    );
                }
            }
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn u2_async_double_buffer_compaction_preserves_concurrent_writes() {
        let tok = std::sync::Arc::new(O200kTokenizer::new());
        let dir = std::env::temp_dir().join(format!("babelea_u2_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let base_path = dir.join("base.bpack");
        let out_path = dir.join("compacted.bpack");

        let mut st = Store::new();
        let mut ix = Index::new();
        crate::ingest::ingest(&mut st, &mut ix, &crate::atomize::SentenceAtomizer, tok.as_ref(), "Base fact alpha.", "base", 10);
        write_bpack(&base_path, &st, &ix, tok.as_ref(), &BuildOptions::default()).unwrap();

        let mut eng = OverlayEngine::open(&base_path, None).unwrap();
        eng.upsert_fact(tok.as_ref(), "Delta fact beta.", "live", None, vec![], None).unwrap();
        assert_eq!(eng.stats().delta_facts, 1);

        assert!(eng.start_async_compaction(std::sync::Arc::clone(&tok), out_path.clone()).unwrap());
        assert!(eng.is_compacting());

        // Write a concurrent fact while background compaction is running.
        eng.upsert_fact(tok.as_ref(), "Concurrent fact gamma.", "live", None, vec![], None).unwrap();

        let stats = eng.wait_compaction().unwrap().expect("compaction should complete");
        assert!(!eng.is_compacting());
        assert_eq!(stats.base_live, 2, "base + beta should be compacted");
        assert_eq!(stats.delta_facts, 1, "concurrent gamma must be preserved in delta");

        // Also verify WAL durability across async compaction + restart (memory turns + concurrent delta).
        let wal_path = dir.join("async.bwal");
        let tomb_path = dir.join("async.btomb");
        let out_path2 = dir.join("compacted2.bpack");
        let mut weng = OverlayEngine::open_with_wal(
            &out_path,
            Some(&tomb_path),
            Some(&wal_path),
            tok.as_ref(),
        )
        .unwrap();
        weng.append_memory_turn(tok.as_ref(), "s1", "t1", 19810, "Bob: Keep the porcelain mug.")
            .unwrap();
        weng.upsert_fact(tok.as_ref(), "Delta fact delta.", "live", None, vec![], None)
            .unwrap();
        assert!(weng
            .start_async_compaction(std::sync::Arc::clone(&tok), out_path2.clone())
            .unwrap());
        weng.upsert_fact(tok.as_ref(), "Concurrent fact epsilon.", "live", None, vec![], None)
            .unwrap();
        weng.wait_compaction().unwrap();
        drop(weng);

        let reopened = OverlayEngine::open_with_wal(
            &out_path2,
            Some(&tomb_path),
            Some(&wal_path),
            tok.as_ref(),
        )
        .unwrap();
        assert_eq!(reopened.stats().memory_turns, 1);
        assert_eq!(reopened.stats().delta_facts, 1);
        let mp = reopened.memory_pack(tok.as_ref(), "porcelain mug", None, &MemoryConfig::default());
        assert_eq!(mp.hits.len(), 1);
        assert_eq!(mp.hits[0].turn_id, "t1");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_agent_shared_store_live_sync_and_compaction_prevent_lost_updates() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_shared_sync_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("shared.bpack");
        let tp = dir.join("shared.btomb");
        let wp = dir.join("shared.bwal");

        // Resident Agent A (e.g. Hermes `babelea serve`) and ephemeral Agent B (e.g. Claude Code `babelea hook`)
        let mut agent_a =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
        let mut agent_b =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();

        agent_a
            .upsert_fact(&tok, "Auth token lifetime is 900 seconds.", "auth", None, vec![], None)
            .unwrap();
        agent_a
            .append_memory_turn(&tok, "hermes", "ha1", 20010, "User: Deploy target is Tokyo.")
            .unwrap();

        // Agent B writes externally without Agent A restarting
        agent_b
            .upsert_fact(&tok, "Redis pool max_connections is 64.", "redis", None, vec![], None)
            .unwrap();
        agent_b
            .append_memory_turn(&tok, "claude", "cc1", 20010, "User: Use cargo nextest locally.")
            .unwrap();

        // Agent A syncs and sees Agent B's knowledge + turn immediately, then compacts
        assert!(agent_a.sync_external_changes(&tok).unwrap());
        assert_eq!(agent_a.stats().delta_facts, 2);
        assert_eq!(agent_a.stats().memory_turns, 2);
        agent_a.compact_to_path(&tok, &bp).unwrap();
        assert_eq!(agent_a.stats().base_live, 2);
        assert_eq!(agent_a.stats().memory_turns, 2);

        // Agent B syncs after Agent A's external compaction and retains all facts & turns
        assert!(agent_b.sync_external_changes(&tok).unwrap());
        assert_eq!(agent_b.stats().base_live, 2);
        assert_eq!(agent_b.stats().delta_facts, 0);
        assert_eq!(agent_b.stats().memory_turns, 2);
        let (hits, _) = agent_b.search(&tok, "Auth token lifetime", &[], None, 4);
        assert!(!hits.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn conclusions_take_the_tier_of_their_weakest_premise() {
        let root = std::env::temp_dir().join(format!("babelea_derived_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let tok = O200kTokenizer::new();
        let (l0, l2) = (TrustTier::L0Staging, TrustTier::L2Verified);
        let conclusion = "Ulm is located in Germany.";
        let visible = |eng: &OverlayEngine, mask: u8| -> bool {
            let (hits, _) = eng.search_with_trust_mask(&tok, "Ulm Germany", &[], None, mask, 10);
            hits.iter().any(|h| eng.hit_text(&tok, h) == conclusion)
        };
        // Tiers of `Bavaria is located in Germany` and `Ulm is located in Bavaria`.
        for (case, (country, region)) in
            [(l0, l0), (l0, l2), (l2, l0), (l2, l2)].into_iter().enumerate()
        {
            let verified = country == l2 && region == l2;
            // Both premises in the delta, the first one flushed, and the first one compacted.
            for layout in 0..3 {
                let dir = root.join(format!("{case}_{layout}"));
                std::fs::create_dir_all(&dir).unwrap();
                let base = make_temp_bpack(
                    &dir,
                    &["Redis listens on port 6379.", "Graz is located in Styria."],
                );
                let mut eng = OverlayEngine::open(&base, None).unwrap();
                let upsert = |eng: &mut OverlayEngine, text: &str, tier: TrustTier| {
                    eng.upsert_fact_with_biba_policy(&tok, text, "geo", None, vec![], tier)
                        .unwrap()
                };
                upsert(&mut eng, "Bavaria is located in Germany.", country);
                match layout {
                    0 => {}
                    1 => drop(eng.flush_delta_shard(&tok).unwrap()),
                    _ => drop(eng.compact_to_path(&tok, &base).unwrap()),
                }
                upsert(&mut eng, "Ulm is located in Bavaria.", region);
                let check = |eng: &OverlayEngine, step: &str| {
                    let label = format!("{country:?} {region:?} layout {layout} {step}");
                    assert!(visible(eng, u8::MAX), "{label}");
                    assert_eq!(visible(eng, TRUST_MASK_VERIFIED_DEFAULT), verified, "{label}");
                };
                eng.flush_delta_shard(&tok).unwrap();
                check(&eng, "flushed");
                // Deleting a relation makes compaction derive every conclusion again.
                let (hits, _) = eng.search(&tok, "Graz Styria", &[], None, 1);
                eng.tombstone_fact(hits[0].fact_id).unwrap();
                eng.compact_to_path(&tok, &base).unwrap();
                check(&eng, "compacted");
                check(&OverlayEngine::open(&base, None).unwrap(), "reopened");
            }
        }

        // A verified derivation of the same conclusion raises it.
        let base = make_temp_bpack(&root, &["Redis listens on port 6379."]);
        let mut eng = OverlayEngine::open(&base, None).unwrap();
        for (text, tier, expected) in [
            ("Bavaria is located in Germany.", l0, None),
            ("Ulm is located in Bavaria.", l0, Some(l0)),
            ("Swabia is located in Germany.", l2, Some(l0)),
            ("Ulm is located in Swabia.", l2, Some(l2)),
        ] {
            eng.upsert_fact_with_biba_policy_options(&tok, text, "geo", None, vec![], tier, false)
                .unwrap();
            let live = eng
                .delta_store
                .active_facts()
                .find(|f| tok.decode(&f.block.tokens) == conclusion);
            assert_eq!(live.and_then(|f| eng.delta_tiers.get(&f.id).copied()), expected);
        }
        // Deleting a verified premise takes the conclusion back to the unverified derivation.
        let swabia = eng
            .delta_store
            .active_facts()
            .find(|f| tok.decode(&f.block.tokens) == "Ulm is located in Swabia.")
            .unwrap()
            .id;
        eng.tombstone_fact(swabia).unwrap();
        eng.flush_delta_shard(&tok).unwrap();
        assert!(visible(&eng, u8::MAX) && !visible(&eng, TRUST_MASK_VERIFIED_DEFAULT));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn compaction_preserves_recorded_at_aliases_and_over_64_distinct_packs() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_lossless_compact_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("many.bpack");

        let mut store = Store::new();
        let mut index = Index::new();
        for idx in 0..70usize {
            let pack_name = format!("src/mod_{idx:03}.rs");
            ingest_raw_facts(
                &mut store,
                &mut index,
                &tok,
                &[RawFact {
                    statement: format!("SymbolHandler{idx} processes batch queue {idx}."),
                    source_span: (0, 32),
                    aliases: if idx == 68 {
                        vec![("SymbolHandler68".to_string(), "キュー処理68".to_string())]
                    } else {
                        Vec::new()
                    },
                    title: Some(pack_name.clone()),
                    ..Default::default()
                }],
                &pack_name,
                19_000 + (idx as Day),
            );
        }
        write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).unwrap();

        let mut eng = OverlayEngine::open(&bp, None).unwrap();
        eng.compact_to_path(&tok, &bp).unwrap();

        // Verify all 70 distinct pack names, exact recorded_at dates, and alias survival
        let mut seen_packs = HashSet::new();
        let mut found_68 = false;
        for d in 0..eng.base().num_facts() {
            let pname = eng.base().fact_pack_name(d).unwrap().to_string();
            if pname == "src/mod_068.rs" {
                assert_eq!(eng.base().fact_recorded_day(d), Some(19_068));
                assert!(!eng.base().fact_alias_token_seqs(d).is_empty());
                found_68 = true;
            }
            seen_packs.insert(pname);
        }
        assert_eq!(seen_packs.len(), 70);
        assert!(found_68);

        let (alias_hits, _) = eng.search(&tok, "キュー処理68", &[], None, 4);
        assert!(!alias_hits.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tiered_merge_terminates_when_tail_level_saturates_at_u8_max() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_tier_sat_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = make_temp_bpack(
            &dir,
            &[
                "Base shard fact zero.",
                "Base shard fact one.",
                "Base shard fact two.",
                "Base shard fact three.",
                "Base shard fact four.",
                "Base shard fact five.",
                "Base shard fact six.",
                "Base shard fact seven.",
                "Base shard fact eight.",
                "Base shard fact nine.",
            ],
        );

        let mut eng = OverlayEngine::open(&bp, None).unwrap();
        // Start with a high fanout so flushing 3 shards does not trigger a merge yet.
        eng.set_lsm_config(LsmConfig {
            tier_merge_fanout: 8,
            size_tier_ratio: 1,
            max_shard_facts: 2,
        });

        for i in 0..3usize {
            eng.upsert_fact(
                &tok,
                &format!("Saturated shard {i} first fact."),
                "sat",
                None,
                vec![],
                None,
            )
            .unwrap();
            eng.upsert_fact(
                &tok,
                &format!("Saturated shard {i} second fact."),
                "sat",
                None,
                vec![],
                None,
            )
            .unwrap();
            eng.flush_delta_shard(&tok).unwrap();
        }
        assert_eq!(eng.shards.len(), 4);

        // Force all trailing shards to saturated level u8::MAX (255), with
        // combined_live (6) > max_shard_facts * (fanout - 1) (2 * 1 = 2).
        for sh in &mut eng.shards[1..] {
            sh.level = u8::MAX;
        }
        eng.set_lsm_config(LsmConfig {
            tier_merge_fanout: 2,
            size_tier_ratio: 1,
            max_shard_facts: 2,
        });

        let shard_id_before = eng.next_shard_id;
        let retired = eng
            .maybe_merge_tiered_shards_locked(&tok, &bp, &BuildOptions::default())
            .unwrap();
        for f in retired {
            let _ = std::fs::remove_file(f);
        }

        // Must terminate after a single pass without infinite loop or runaway shard creation.
        assert_eq!(eng.shards.len(), 4);
        assert!(eng.shards[1..].iter().all(|s| s.level == u8::MAX));
        assert_eq!(eng.next_shard_id - shard_id_before, 3);
        assert_eq!(eng.stats().base_live, 16);

        let (hits, _) = eng.search(&tok, "Saturated shard 2 second fact", &[], None, 4);
        assert!(!hits.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tiered_merge_terminates_when_partitioning_does_not_reduce_shard_count() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_tier_nonshrink_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = make_temp_bpack(
            &dir,
            &[
                "Anchor fact A.",
                "Anchor fact B.",
                "Anchor fact C.",
                "Anchor fact D.",
                "Anchor fact E.",
                "Anchor fact F.",
            ],
        );

        let mut eng = OverlayEngine::open(&bp, None).unwrap();
        eng.set_lsm_config(LsmConfig {
            tier_merge_fanout: 2,
            size_tier_ratio: 1,
            max_shard_facts: 1,
        });

        // Two flushes of 2 facts each trigger a merge of 2 L1 shards -> 4 L2 shards
        // (shard count increases rather than decreases). Must break immediately after L2
        // instead of cascading through L3..L255.
        for i in 0..2usize {
            eng.upsert_fact(
                &tok,
                &format!("Nonshrinking batch {i} item alpha."),
                "ns",
                None,
                vec![],
                None,
            )
            .unwrap();
            eng.upsert_fact(
                &tok,
                &format!("Nonshrinking batch {i} item beta."),
                "ns",
                None,
                vec![],
                None,
            )
            .unwrap();
            eng.flush_delta_shard(&tok).unwrap();
        }

        assert!(eng.shards[1..].iter().all(|s| s.level <= 2));
        assert_eq!(eng.stats().base_live, 10);

        let (hits, _) = eng.search(&tok, "Nonshrinking batch 1 item beta", &[], None, 4);
        assert!(!hits.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn flush_memory_shard_waits_for_pending_compaction_without_data_loss() {
        let tok = std::sync::Arc::new(O200kTokenizer::new());
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue55_mem_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let base_path = dir.join("base.bpack");
        let tomb_path = dir.join("base.btomb");
        let wal_path = dir.join("base.bwal");

        let mut st = Store::new();
        let mut ix = Index::new();
        crate::ingest::ingest(
            &mut st,
            &mut ix,
            &crate::atomize::SentenceAtomizer,
            tok.as_ref(),
            "Base fact alpha.",
            "base",
            10,
        );
        write_bpack(&base_path, &st, &ix, tok.as_ref(), &BuildOptions::default()).unwrap();

        let mut eng = OverlayEngine::open_with_wal(
            &base_path,
            Some(&tomb_path),
            Some(&wal_path),
            tok.as_ref(),
        )
        .unwrap();
        eng.append_memory_turn(tok.as_ref(), "s1", "t1", 19810, "Bob: Keep the porcelain mug.")
            .unwrap();
        eng.upsert_fact(tok.as_ref(), "Delta fact beta.", "live", None, vec![], None)
            .unwrap();

        assert!(eng
            .start_async_compaction(std::sync::Arc::clone(&tok), base_path.clone())
            .unwrap());
        assert!(eng.is_compacting());

        // Write concurrent memory turn and fact while async compaction is in flight.
        eng.append_memory_turn(
            tok.as_ref(),
            "s1",
            "t2",
            19811,
            "Alice: Hide the emerald compass in the oak drawer.",
        )
        .unwrap();
        eng.upsert_fact(tok.as_ref(), "Concurrent fact gamma.", "live", None, vec![], None)
            .unwrap();

        // Flushing memory shard during pending compaction must finish compaction first
        // so WAL truncation + subsequent wait_compaction cannot lose concurrent data.
        eng.flush_memory_shard(tok.as_ref()).unwrap();
        assert!(!eng.is_compacting());
        assert!(eng.wait_compaction().unwrap().is_none());
        drop(eng);

        let reopened = OverlayEngine::open_with_wal(
            &base_path,
            Some(&tomb_path),
            Some(&wal_path),
            tok.as_ref(),
        )
        .unwrap();
        assert_eq!(reopened.stats().memory_turns, 2);
        let mp1 = reopened.memory_pack(tok.as_ref(), "porcelain mug", None, &MemoryConfig::default());
        assert!(mp1.hits.iter().any(|h| h.turn_id == "t1"), "pre-compaction turn t1 lost");
        let mp2 = reopened.memory_pack(tok.as_ref(), "emerald compass", None, &MemoryConfig::default());
        assert!(mp2.hits.iter().any(|h| h.turn_id == "t2"), "concurrent turn t2 lost");
        let (hits, _) = reopened.search(tok.as_ref(), "Concurrent fact gamma", &[], None, 4);
        assert!(!hits.is_empty(), "concurrent delta fact gamma lost");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn flush_delta_shard_waits_for_pending_compaction_without_data_loss() {
        let tok = std::sync::Arc::new(O200kTokenizer::new());
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue55_delta_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let base_path = dir.join("base.bpack");
        let tomb_path = dir.join("base.btomb");
        let wal_path = dir.join("base.bwal");

        let mut st = Store::new();
        let mut ix = Index::new();
        crate::ingest::ingest(
            &mut st,
            &mut ix,
            &crate::atomize::SentenceAtomizer,
            tok.as_ref(),
            "Base fact alpha.",
            "base",
            10,
        );
        write_bpack(&base_path, &st, &ix, tok.as_ref(), &BuildOptions::default()).unwrap();

        let mut eng = OverlayEngine::open_with_wal(
            &base_path,
            Some(&tomb_path),
            Some(&wal_path),
            tok.as_ref(),
        )
        .unwrap();
        eng.append_memory_turn(tok.as_ref(), "s1", "t1", 19810, "Bob: Keep the porcelain mug.")
            .unwrap();
        eng.upsert_fact(tok.as_ref(), "Delta fact beta.", "live", None, vec![], None)
            .unwrap();

        assert!(eng
            .start_async_compaction(std::sync::Arc::clone(&tok), base_path.clone())
            .unwrap());
        assert!(eng.is_compacting());

        // Write concurrent fact and memory turn while async compaction is in flight.
        eng.upsert_fact(
            tok.as_ref(),
            "Concurrent delta obsidian lantern.",
            "live",
            None,
            vec![],
            None,
        )
        .unwrap();
        eng.append_memory_turn(
            tok.as_ref(),
            "s1",
            "t2",
            19811,
            "Alice: Hide the emerald compass in the oak drawer.",
        )
        .unwrap();

        // Flushing delta shard during pending compaction must finish compaction first.
        eng.flush_delta_shard(tok.as_ref()).unwrap();
        assert!(!eng.is_compacting());
        assert!(eng.wait_compaction().unwrap().is_none());
        drop(eng);

        let reopened = OverlayEngine::open_with_wal(
            &base_path,
            Some(&tomb_path),
            Some(&wal_path),
            tok.as_ref(),
        )
        .unwrap();
        let (hits_beta, _) = reopened.search(tok.as_ref(), "Delta fact beta", &[], None, 4);
        assert!(!hits_beta.is_empty(), "pre-compaction fact beta lost");
        let (hits_gamma, _) = reopened.search(tok.as_ref(), "obsidian lantern", &[], None, 4);
        assert!(!hits_gamma.is_empty(), "concurrent fact obsidian lantern lost");
        let mp2 = reopened.memory_pack(tok.as_ref(), "emerald compass", None, &MemoryConfig::default());
        assert!(mp2.hits.iter().any(|h| h.turn_id == "t2"), "concurrent turn t2 lost");

        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn auto_supersede_keeps_relations_that_hold_at_once() {
        let root = std::env::temp_dir().join(format!("babelea_multi_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let tok = O200kTokenizer::new();
        let mut case = 0;
        // (existing, incoming, replaced)
        for (old, new, replaced) in [
            ("Ulm is located in Bavaria.", "Ulm is located in Swabia.", false),
            ("Ada was born in London.", "Ada was born in England.", false),
            ("Ulm is part of Bavaria.", "Ulm is part of Germany.", false),
            ("Gateway depends on Redis.", "Gateway depends on Postgres.", false),
            ("Gateway requires Rust 1.85.", "Gateway requires Rust 1.90.", true),
            ("Alice works at Acme Corp.", "Alice works at Globex Corp.", true),
        ] {
            for in_delta in [false, true] {
                for biba in [false, true] {
                    case += 1;
                    let dir = root.join(case.to_string());
                    std::fs::create_dir_all(&dir).unwrap();
                    let first = if in_delta { "Unrelated filler statement." } else { old };
                    let base = make_temp_bpack(&dir, &[first]);
                    let mut eng = OverlayEngine::open(&base, None).unwrap();
                    if in_delta {
                        eng.upsert_fact(&tok, old, "p", None, vec![], None).unwrap();
                    }
                    let superseded = if biba {
                        let tier = TrustTier::L2Verified;
                        eng.upsert_fact_with_biba_policy(&tok, new, "p", None, vec![], tier)
                            .unwrap()
                            .superseded_ids
                    } else {
                        eng.upsert_fact_auto_supersede(&tok, new, "p", None, vec![]).unwrap().1
                    };
                    assert_eq!(
                        superseded.len(),
                        usize::from(replaced),
                        "{old} / {new} (delta {in_delta}, biba {biba})"
                    );
                }
            }
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn auto_supersede_takes_a_compound_name_as_one_subject() {
        let root = std::env::temp_dir().join(format!("babelea_compound_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let tok = O200kTokenizer::new();
        let mut case = 0;
        // (kept, replaced or None, incoming)
        for (kept, replaced, new) in [
            ("ShardNode3 operates on port 9003.", Some("ShardNode4 operates on port 9004."), "ShardNode4 operates on port 9104."),
            ("node-3 operates on port 9003.", Some("node-4 operates on port 9004."), "node-4 operates on port 9104."),
            ("www.example.com points to 10.0.0.2.", None, "api.example.com points to 10.0.0.1."),
            ("api_port listens on 8080.", None, "db_port listens on 5432."),
        ] {
            let olds: Vec<&str> = std::iter::once(kept).chain(replaced).collect();
            for in_delta in [false, true] {
                for biba in [false, true] {
                    case += 1;
                    let dir = root.join(case.to_string());
                    std::fs::create_dir_all(&dir).unwrap();
                    let first: &[&str] = if in_delta { &["Unrelated filler statement."] } else { &olds };
                    let base = make_temp_bpack(&dir, first);
                    let mut eng = OverlayEngine::open(&base, None).unwrap();
                    if in_delta {
                        for old in &olds {
                            eng.upsert_fact(&tok, old, "p", None, vec![], None).unwrap();
                        }
                    }
                    let superseded = if biba {
                        let tier = TrustTier::L2Verified;
                        eng.upsert_fact_with_biba_policy(&tok, new, "p", None, vec![], tier)
                            .unwrap()
                            .superseded_ids
                    } else {
                        eng.upsert_fact_auto_supersede(&tok, new, "p", None, vec![]).unwrap().1
                    };
                    let label = format!("{new} (delta {in_delta}, biba {biba})");
                    assert_eq!(superseded.len(), usize::from(replaced.is_some()), "{label}");
                    let live = |text: &str| {
                        let (hits, _) = eng.search(&tok, text, &[], None, 5);
                        hits.iter().any(|h| eng.hit_text(&tok, h).contains(text.trim_end_matches('.')))
                    };
                    assert!(live(kept), "{label}");
                    assert!(replaced.is_none_or(|r| !live(r)), "{label}");
                }
            }
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn tombstone_fact_reloads_shards_after_sibling_compaction_without_corrupting_btomb() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue53_compact_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("base.bpack");
        let tp = dir.join("base.btomb");
        let wp = dir.join("base.bwal");

        let mut store = Store::new();
        let mut index = Index::new();
        let a_ids = ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[RawFact {
                statement: "Alpha service listens on port 8080.".to_string(),
                source_span: (0, 35),
                aliases: Vec::new(),
                title: Some("alpha.rs".to_string()),
                ..Default::default()
            }],
            "alpha",
            20_000,
        );
        let b_ids = ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[RawFact {
                statement: "Beta worker drains Redis queue.".to_string(),
                source_span: (0, 31),
                aliases: Vec::new(),
                title: Some("beta.rs".to_string()),
                ..Default::default()
            }],
            "beta",
            20_000,
        );
        write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).unwrap();

        let mut agent_a = OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
        let mut agent_b = OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();

        // Sibling B tombstones Alpha (dense_id=0), upserts Gamma, and compacts so Beta shifts to dense_id=0.
        assert!(agent_b.tombstone_fact(a_ids[0]).unwrap());
        let c_ids = agent_b
            .upsert_fact(&tok, "Gamma scheduler runs hourly.", "gamma", Some("gamma.rs"), vec![], None)
            .unwrap();
        agent_b.compact_to_path(&tok, &bp).unwrap();
        assert_eq!(agent_b.stats().base_live, 2);

        // Stale Agent A calls tombstone_fact on old Alpha id: must reload gen-2 shards and NOT kill Beta!
        let _ = agent_a.tombstone_fact(a_ids[0]).unwrap();
        assert!(agent_a.is_fact_alive(b_ids[0]), "Beta must remain alive after stale Alpha tombstone");
        assert!(agent_a.is_fact_alive(c_ids[0]), "Gamma must remain alive");

        // Agent A now tombstones Gamma (which only exists in gen-2): must succeed and preserve Beta.
        assert!(agent_a.tombstone_fact(c_ids[0]).unwrap());

        let reopened = OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
        assert!(reopened.is_fact_alive(b_ids[0]), "Beta must survive on disk");
        assert!(!reopened.is_fact_alive(c_ids[0]), "Gamma must be tombstoned on disk");
        assert_eq!(reopened.stats().base_live, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tombstone_fact_preserves_delete_for_sibling_wal_and_l1_shard() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue53_sibling_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("base.bpack");
        let tp = dir.join("base.btomb");
        let wp = dir.join("base.bwal");

        let mut store = Store::new();
        let mut index = Index::new();
        let base_ids = ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[RawFact {
                statement: "Seed anchor fact stays live.".to_string(),
                source_span: (0, 28),
                aliases: Vec::new(),
                title: Some("seed.rs".to_string()),
                ..Default::default()
            }],
            "seed",
            20_000,
        );
        write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).unwrap();

        let mut agent_a = OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
        let mut agent_b = OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();

        // 1) Sibling B appends a fact to .bwal (L0); Agent A deletes it without prior sync.
        let wal_ids = agent_b
            .upsert_fact(&tok, "Ephemeral sibling WAL fact.", "wal", Some("wal.rs"), vec![], None)
            .unwrap();
        let _ = agent_a.tombstone_fact(wal_ids[0]).unwrap();
        assert!(agent_b.sync_external_changes(&tok).unwrap());
        assert!(!agent_b.is_fact_alive(wal_ids[0]), "sibling WAL delete must not be lost");

        // 2) Sibling B flushes a new L1 shard; Agent A deletes it without prior sync.
        let l1_ids = agent_b
            .upsert_fact(&tok, "Flushed L1 shard fact.", "l1", Some("l1.rs"), vec![], None)
            .unwrap();
        agent_b.flush_delta_shard(&tok).unwrap();
        assert!(agent_a.tombstone_fact(l1_ids[0]).unwrap());

        // 3) Synced API deletes a fresh sibling WAL fact and returns true accurately.
        let synced_ids = agent_b
            .upsert_fact(&tok, "Synced delete target fact.", "sync", Some("sync.rs"), vec![], None)
            .unwrap();
        assert!(agent_a.tombstone_fact_synced(&tok, synced_ids[0]).unwrap());

        let reopened = OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
        assert!(reopened.is_fact_alive(base_ids[0]));
        assert!(!reopened.is_fact_alive(wal_ids[0]));
        assert!(!reopened.is_fact_alive(l1_ids[0]));
        assert!(!reopened.is_fact_alive(synced_ids[0]));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tombstone_fact_skips_redundant_btomb_and_wal_writes_on_already_dead_fact() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue53_redundant_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("base.bpack");
        let tp = dir.join("base.btomb");
        let wp = dir.join("base.bwal");

        let mut store = Store::new();
        let mut index = Index::new();
        let base_ids = ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[RawFact {
                statement: "Deprecated endpoint v1 removed.".to_string(),
                source_span: (0, 31),
                aliases: Vec::new(),
                title: Some("api.rs".to_string()),
                ..Default::default()
            }],
            "api",
            20_000,
        );
        write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).unwrap();

        let mut eng = OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
        assert!(eng.tombstone_fact(base_ids[0]).unwrap());

        let wal_len_after_first = std::fs::metadata(&wp).unwrap().len();
        let tomb_sig_after_first = file_signature(&tp);

        // Second tombstone on the already-dead fact must return false and avoid writing .btomb/.bwal.
        assert!(!eng.tombstone_fact(base_ids[0]).unwrap());
        assert_eq!(
            std::fs::metadata(&wp).unwrap().len(),
            wal_len_after_first,
            "must not append duplicate WAL_TAG_TOMBSTONE for already-dead fact"
        );
        assert_eq!(
            file_signature(&tp),
            tomb_sig_after_first,
            "must not rewrite .btomb for already-dead fact"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn deleting_a_live_premise_removes_its_conclusions() {
        let dir = std::env::temp_dir().join(format!("babelea_retract_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tok = O200kTokenizer::new();
        let base = make_temp_bpack(&dir, &["Redis listens on port 6379."]);
        let wal = dir.join("base.bwal");
        let open = || OverlayEngine::open_with_wal(&base, None, Some(&wal), &tok).unwrap();
        let texts = |eng: &OverlayEngine| -> Vec<String> {
            let mut texts: Vec<String> = eng
                .search(&tok, "Lyon Rhone France Occitania", &[], None, 10)
                .0
                .iter()
                .map(|h| eng.hit_text(&tok, h))
                .collect();
            texts.sort();
            texts
        };
        let mut eng = open();
        let upsert = |eng: &mut OverlayEngine, text: &str| {
            eng.upsert_fact(&tok, text, "geo", None, vec![], None).unwrap()[0]
        };
        let rhone = upsert(&mut eng, "Lyon is located in Rhone.");
        upsert(&mut eng, "Rhone is located in France.");
        let occitania = upsert(&mut eng, "Lyon is located in Occitania.");
        upsert(&mut eng, "Occitania is located in France.");
        assert!(texts(&eng).contains(&"Lyon is located in France.".to_string()));

        // The other premise path still supports the conclusion.
        eng.tombstone_fact(rhone).unwrap();
        assert!(texts(&eng).contains(&"Lyon is located in France.".to_string()));

        eng.tombstone_fact(occitania).unwrap();
        let left = ["Occitania is located in France.", "Rhone is located in France."];
        assert_eq!(texts(&eng), left);
        drop(eng);
        let mut eng = open();
        assert_eq!(texts(&eng), left);
        eng.flush_delta_shard(&tok).unwrap();
        assert_eq!(texts(&eng), left);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn premise_deleted_during_compaction_removes_its_conclusions() {
        let dir = std::env::temp_dir().join(format!("babelea_retract_c_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tok = O200kTokenizer::new();
        let base = make_temp_bpack(&dir, &["Redis listens on port 6379."]);
        let mut eng = OverlayEngine::open(&base, None).unwrap();
        let mut ids = Vec::new();
        for text in ["Lyon is located in Rhone.", "Rhone is located in France."] {
            ids.extend(eng.upsert_fact(&tok, text, "geo", None, vec![], None).unwrap());
        }
        eng.start_async_compaction(std::sync::Arc::new(O200kTokenizer::new()), base).unwrap();
        eng.tombstone_fact(ids[0]).unwrap();
        eng.wait_compaction().unwrap();
        let (hits, _) = eng.search(&tok, "Lyon Rhone France", &[], None, 10);
        let texts: Vec<String> = hits.iter().map(|h| eng.hit_text(&tok, h)).collect();
        assert_eq!(texts, ["Rhone is located in France."]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn anchor_changed_creates_clean_tombstone_without_applying_stale_dense_ids() {
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue56_anchor_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let base_path = make_temp_bpack(
            &dir,
            &[
                "Alpha cobalt prism is deprecated.",
                "Beta sapphire lighthouse remains active.",
            ],
        );
        let old_tomb_path = dir.join("base.btomb");
        let wal_path = dir.join("base.bwal");
        let compact_path = dir.join("compacted.bpack");
        let tok = O200kTokenizer::new();

        let mut eng = OverlayEngine::open_with_wal(
            &base_path,
            Some(&old_tomb_path),
            Some(&wal_path),
            &tok,
        )
        .unwrap();

        // Tombstone dense_id 0 ("Alpha cobalt prism") in base.btomb.
        let alpha_id = (0..eng.base().num_facts())
            .find(|&d| tok.decode(&eng.base().fact_tokens(d)).contains("Alpha cobalt prism"))
            .map(|d| eng.base().fact_meta_v2(d).unwrap().fact_id_hash)
            .unwrap();
        assert!(eng.tombstone_fact(alpha_id).unwrap());
        assert!(old_tomb_path.exists());

        // Migrate to a new anchor path via auto-compact (anchor_changed = true).
        eng.set_auto_compact(1, compact_path.clone());
        eng.upsert_fact(
            &tok,
            "Gamma emerald observatory was added.",
            "live",
            None,
            Vec::new(),
            None,
        )
        .unwrap();
        drop(eng);

        // New anchor must have its own clean .btomb and must not apply old_tomb_path's dead dense_id 0.
        let new_tomb_path = compact_path.with_extension("btomb");
        assert!(new_tomb_path.exists());
        assert_eq!(Tombstone::load_from_path(&new_tomb_path).unwrap().dead_count(), 0);

        let reopened = OverlayEngine::open(&compact_path, None).unwrap();
        let (alpha_hits, _) = reopened.search(&tok, "Alpha cobalt prism", &[], None, 4);
        assert!(alpha_hits.is_empty(), "tombstoned alpha fact should be excluded from compacted base");
        let (beta_hits, _) = reopened.search(&tok, "Beta sapphire lighthouse", &[], None, 4);
        assert!(!beta_hits.is_empty(), "surviving beta fact must not be killed by stale dense_id 0 tombstone");
        let (gamma_hits, _) = reopened.search(&tok, "Gamma emerald observatory", &[], None, 4);
        assert!(!gamma_hits.is_empty(), "new gamma fact must be present");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn anchor_migration_keeps_each_trust_tier() {
        let dir = std::env::temp_dir().join(format!("babelea_migrate_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tok = O200kTokenizer::new();
        let base = make_temp_bpack(&dir, &["Redis listens on port 6379."]);
        let moved = dir.join("moved.bpack");
        let mut eng = OverlayEngine::open(&base, None).unwrap();
        eng.upsert_fact_with_biba_policy(
            &tok,
            "Staging rumor claims MD5 checksums.",
            "web",
            None,
            vec![],
            TrustTier::L0Staging,
        )
        .unwrap();
        eng.flush_delta_shard(&tok).unwrap();
        eng.shards[1].origin_domain_bloom = 0b11;
        eng.set_auto_compact(1, moved.clone());
        eng.upsert_fact(&tok, "Audit rotation runs hourly.", "ops", None, vec![], None).unwrap();

        for eng in [&eng, &OverlayEngine::open(&moved, None).unwrap()] {
            assert_eq!(
                eng.shard_trust_tiers(),
                [TrustTier::L2Verified, TrustTier::L0Staging, TrustTier::L2Verified]
            );
            assert_eq!(eng.shard_origin_domain_blooms(), [0, 0b11, 0]);
            let texts = |query: &str, mask: u8| -> Vec<String> {
                let (hits, _) = eng.search_with_trust_mask(&tok, query, &[], None, mask, 5);
                hits.iter().map(|h| eng.hit_text(&tok, h)).collect()
            };
            let verified = TRUST_MASK_VERIFIED_DEFAULT;
            assert_eq!(texts("Redis port", verified), ["Redis listens on port 6379."]);
            assert!(texts("MD5 checksums", verified).is_empty());
            assert_eq!(texts("MD5 checksums", u8::MAX), ["Staging rumor claims MD5 checksums."]);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn persist_manifest_preserves_non_default_s0_tombstone_preventing_zombie_resurrection() {
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue56_manifest_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let base_path = make_temp_bpack(
            &dir,
            &[
                "Zombie crimson relic must stay dead.",
                "Living jade lantern stays visible.",
            ],
        );
        let tok = O200kTokenizer::new();

        // Open without an explicit primary tombstone_path (None).
        let mut eng = OverlayEngine::open(&base_path, None).unwrap();
        let zombie_id = (0..eng.base().num_facts())
            .find(|&d| tok.decode(&eng.base().fact_tokens(d)).contains("Zombie crimson relic"))
            .map(|d| eng.base().fact_meta_v2(d).unwrap().fact_id_hash)
            .unwrap();
        assert!(eng.tombstone_fact(zombie_id).unwrap());

        // Trigger persist_manifest_locked with shards.len() == 1 and empty mem_shards.
        eng.flush_memory_shard(&tok).unwrap();
        drop(eng);

        assert!(
            manifest_path_for(&base_path).exists(),
            ".bmanifest must be preserved so .s0.btomb is loaded on reopen"
        );

        let reopened = OverlayEngine::open(&base_path, None).unwrap();
        let (zombie_hits, _) = reopened.search(&tok, "Zombie crimson relic", &[], None, 4);
        assert!(zombie_hits.is_empty(), "tombstoned fact must not resurrect after reopen");
        let (living_hits, _) = reopened.search(&tok, "Living jade lantern", &[], None, 4);
        assert!(!living_hits.is_empty(), "non-tombstoned fact must remain searchable");

        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn wal_short_header_under_8_bytes_truncates_to_zero_and_recovers_writes() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_wal_short_hdr_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = make_temp_bpack(&dir, &["Base fact for short WAL header test."]);
        let wp = dir.join("short.bwal");

        // Simulate crash mid-header leaving 3 bytes (< 8B).
        std::fs::write(&wp, b"BWA").unwrap();
        assert_eq!(std::fs::metadata(&wp).unwrap().len(), 3);

        let mut eng = OverlayEngine::open_with_wal(&bp, None, Some(&wp), &tok).unwrap();
        assert_eq!(std::fs::metadata(&wp).unwrap().len(), 0);
        assert_eq!(eng.wal_read_offset, 0);

        eng.upsert_fact(
            &tok,
            "Recovered fact written after short header truncation.",
            "live",
            None,
            vec![],
            None,
        )
        .unwrap();
        drop(eng);

        let reopened = OverlayEngine::open_with_wal(&bp, None, Some(&wp), &tok).unwrap();
        assert_eq!(reopened.stats().delta_facts, 1);
        let (hits, _) = reopened.search(&tok, "short header truncation", &[], None, 4);
        assert!(!hits.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_corrupt_magic_returns_invalid_data() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_wal_bad_magic_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = make_temp_bpack(&dir, &["Base fact for corrupt WAL magic test."]);
        let wp = dir.join("corrupt.bwal");

        std::fs::write(&wp, b"BADMAGIC1234").unwrap();
        let err = match OverlayEngine::open_with_wal(&bp, None, Some(&wp), &tok) {
            Ok(_) => panic!("expected InvalidData for corrupt WAL magic"),
            Err(e) => e,
        };
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sync_external_changes_truncates_torn_wal_tail_on_incremental_and_full_reload() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_wal_torn_sync_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("shared.bpack");
        let tp = dir.join("shared.btomb");
        let wp = dir.join("shared.bwal");

        let mut agent_a =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
        let mut agent_b =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();

        // Incremental replay path: valid record from A + torn trailing bytes.
        agent_a
            .upsert_fact(&tok, "Incremental valid fact alpha.", "wal", None, vec![], None)
            .unwrap();
        let valid_len_1 = std::fs::metadata(&wp).unwrap().len();
        {
            let mut f = OpenOptions::new().append(true).open(&wp).unwrap();
            f.write_all(&[WAL_TAG_UPSERT, 0xFF, 0x00, 0x00, 0x00, 0xDE, 0xAD])
                .unwrap();
            f.sync_data().unwrap();
        }
        assert!(std::fs::metadata(&wp).unwrap().len() > valid_len_1);

        assert!(agent_b.sync_external_changes(&tok).unwrap());
        assert_eq!(std::fs::metadata(&wp).unwrap().len(), valid_len_1);
        assert_eq!(agent_b.wal_read_offset, valid_len_1);

        // Subsequent append after torn-tail truncation must survive restart.
        agent_b
            .upsert_fact(&tok, "Post-truncation fact beta.", "wal", None, vec![], None)
            .unwrap();
        let reopened_inc =
            OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
        assert_eq!(reopened_inc.stats().delta_facts, 2);

        // Full reload path: A compacts (rotates WAL/bpack), writes a new fact, then torn tail appears.
        agent_a.sync_external_changes(&tok).unwrap();
        agent_a.compact_to_path(&tok, &bp).unwrap();
        agent_a
            .upsert_fact(&tok, "Post-compact valid fact gamma.", "wal", None, vec![], None)
            .unwrap();
        let valid_len_2 = std::fs::metadata(&wp).unwrap().len();
        {
            let mut f = OpenOptions::new().append(true).open(&wp).unwrap();
            f.write_all(&[WAL_TAG_UPSERT, 0x20, 0x00, 0x00, 0x00, 0xBA, 0xAD])
                .unwrap();
            f.sync_data().unwrap();
        }
        assert!(std::fs::metadata(&wp).unwrap().len() > valid_len_2);

        assert!(agent_b.sync_external_changes(&tok).unwrap());
        assert_eq!(std::fs::metadata(&wp).unwrap().len(), valid_len_2);
        assert_eq!(agent_b.wal_read_offset, valid_len_2);

        agent_b
            .upsert_fact(&tok, "Post-full-reload fact delta.", "wal", None, vec![], None)
            .unwrap();
        let reopened_full =
            OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
        assert_eq!(reopened_full.stats().base_live, 2);
        assert_eq!(reopened_full.stats().delta_facts, 2);
        let (hits, _) = reopened_full.search(&tok, "Post-full-reload fact delta", &[], None, 4);
        assert!(!hits.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn async_compaction_keeps_each_trust_tier() {
        let dir = std::env::temp_dir().join(format!("babelea_async_tier_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tok = O200kTokenizer::new();
        let base = make_temp_bpack(&dir, &["Redis listens on port 6379."]);
        let mut eng = OverlayEngine::open(&base, None).unwrap();
        let check = |eng: &OverlayEngine, l0_texts: &[&str]| {
            assert_eq!(eng.shard_trust_tiers(), [TrustTier::L2Verified, TrustTier::L0Staging]);
            let texts = |query: &str, mask: u8| -> Vec<String> {
                let (hits, _) = eng.search_with_trust_mask(&tok, query, &[], None, mask, 5);
                let mut texts: Vec<String> = hits.iter().map(|h| eng.hit_text(&tok, h)).collect();
                texts.sort();
                texts
            };
            let verified = TRUST_MASK_VERIFIED_DEFAULT;
            assert_eq!(texts("Redis port", verified), ["Redis listens on port 6379."]);
            assert!(texts("staging rumor", verified).is_empty());
            assert_eq!(texts("staging rumor", u8::MAX), l0_texts);
        };
        let text = "Gateway timeout is 8991.";
        for tier in [TrustTier::L2Verified, TrustTier::L0Staging] {
            eng.upsert_fact_with_biba_policy_options(&tok, text, "web", None, vec![], tier, false)
                .unwrap();
        }
        let check_duplicate = |eng: &OverlayEngine| {
            let hits = eng.search(&tok, "Gateway 8991", &[], None, 5).0;
            assert!(hits.iter().any(|hit| eng.hit_text(&tok, hit) == text));
            let mask = TrustTier::L0Staging.bit_mask();
            let staging = eng.search_with_trust_mask(&tok, "Gateway 8991", &[], None, mask, 5).0;
            assert!(staging.iter().all(|hit| eng.hit_text(&tok, hit) != text));
        };
        check_duplicate(&eng);
        // The first round compacts an L0 delta over the L2 base, the second an L0 shard as well.
        let rumors = ["Staging rumor claims MD5 checksums.", "Staging rumor mentions a Berlin outage."];
        for round in 0..2 {
            eng.upsert_fact_with_biba_policy_options(
                &tok,
                rumors[round],
                "web",
                None,
                vec![],
                TrustTier::L0Staging,
                false,
            )
            .unwrap();
            let tokenizer = std::sync::Arc::new(O200kTokenizer::new());
            eng.start_async_compaction(tokenizer, base.clone()).unwrap();
            eng.wait_compaction().unwrap().unwrap();
            check(&eng, &rumors[..=round]);
            let reopened = OverlayEngine::open(&base, None).unwrap();
            check(&reopened, &rumors[..=round]);
            check_duplicate(&eng);
            check_duplicate(&reopened);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn async_compaction_syncs_external_changes_on_start() {
        let tok = std::sync::Arc::new(O200kTokenizer::new());
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue52_sync_start_{}_{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("shared.bpack");
        let tp = dir.join("shared.btomb");
        let wp = dir.join("shared.bwal");

        let mut agent_a =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tp), Some(&wp), tok.as_ref())
                .unwrap();
        let mut agent_b =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tp), Some(&wp), tok.as_ref())
                .unwrap();

        agent_a
            .upsert_fact(tok.as_ref(), "Agent A initial fact alpha.", "a", None, vec![], None)
            .unwrap();
        agent_b
            .upsert_fact(tok.as_ref(), "Agent B external fact cobalt.", "b", None, vec![], None)
            .unwrap();
        agent_b
            .append_memory_turn(tok.as_ref(), "s_b", "tb1", 20020, "User: Remember obsidian key.")
            .unwrap();

        // Agent A starts async compaction without a manual sync_external_changes call.
        assert!(agent_a
            .start_async_compaction(std::sync::Arc::clone(&tok), bp.clone())
            .unwrap());
        let stats = agent_a
            .wait_compaction()
            .unwrap()
            .expect("compaction should commit when no concurrent external write occurred after start");
        assert_eq!(stats.base_live, 2, "external Agent B fact must be synced before snapshot");
        assert_eq!(stats.memory_turns, 1, "external Agent B turn must be synced before snapshot");

        let (hits, _) = agent_a.search(tok.as_ref(), "external fact cobalt", &[], None, 4);
        assert!(!hits.is_empty());
        let mp = agent_a.memory_pack(tok.as_ref(), "obsidian key", None, &MemoryConfig::default());
        assert_eq!(mp.hits.len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn async_compaction_discards_stale_output_on_external_flush_or_tombstone() {
        let tok = std::sync::Arc::new(O200kTokenizer::new());
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue52_conflict_{}_{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("shared.bpack");
        let tp = dir.join("shared.btomb");
        let wp = dir.join("shared.bwal");

        let mut agent_a =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tp), Some(&wp), tok.as_ref())
                .unwrap();
        let base_ids = agent_a
            .upsert_fact(tok.as_ref(), "Base fact quartz stays or dies.", "base", None, vec![], None)
            .unwrap();
        agent_a.compact_to_path(tok.as_ref(), &bp).unwrap();

        let mut agent_b =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tp), Some(&wp), tok.as_ref())
                .unwrap();

        // Sub-case A: external compaction + WAL rotation while Agent A's async compaction is in flight.
        agent_a
            .upsert_fact(tok.as_ref(), "Agent A delta fact amber.", "a", None, vec![], None)
            .unwrap();
        assert!(agent_a
            .start_async_compaction(std::sync::Arc::clone(&tok), bp.clone())
            .unwrap());

        agent_b
            .upsert_fact(tok.as_ref(), "Agent B concurrent flush fact emerald.", "b", None, vec![], None)
            .unwrap();
        agent_b.compact_to_path(tok.as_ref(), &bp).unwrap();

        let res_a = agent_a.wait_compaction().unwrap();
        assert!(
            res_a.is_none(),
            "stale async compaction must be discarded on external compaction/WAL rotation"
        );
        assert!(!agent_a.is_compacting());
        // No staged .async. temp files should be left behind.
        for entry in std::fs::read_dir(&dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(!name.contains(".async."), "staged temp file leaked: {name}");
        }
        assert!(agent_a.sync_external_changes(tok.as_ref()).unwrap());
        let (hits_b, _) = agent_a.search(tok.as_ref(), "concurrent flush fact emerald", &[], None, 4);
        assert!(!hits_b.is_empty(), "Agent B's compacted fact must not be overwritten");

        // Sub-case B: external .btomb update while Agent A's async compaction is in flight.
        agent_a
            .upsert_fact(tok.as_ref(), "Agent A delta fact topaz.", "a", None, vec![], None)
            .unwrap();
        assert!(agent_a
            .start_async_compaction(std::sync::Arc::clone(&tok), bp.clone())
            .unwrap());

        assert!(agent_b.tombstone_fact(base_ids[0]).unwrap());

        let res_b = agent_a.wait_compaction().unwrap();
        assert!(
            res_b.is_none(),
            "stale async compaction must be discarded when external .btomb changed"
        );
        assert!(!agent_a.is_compacting());
        assert!(agent_a.sync_external_changes(tok.as_ref()).unwrap());
        let (hits_dead, _) = agent_a.search(tok.as_ref(), "Base fact quartz", &[], None, 4);
        assert!(
            hits_dead.iter().all(|h| h.fact_id != base_ids[0]),
            "external tombstone must not be clobbered"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn async_compaction_retains_pending_on_rename_failure_and_retires_old_manifest_shards() {
        let tok = std::sync::Arc::new(O200kTokenizer::new());
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue52_retry_retire_{}_{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("multi.bpack");
        let tp = dir.join("multi.btomb");
        let wp = dir.join("multi.bwal");

        let mut eng =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tp), Some(&wp), tok.as_ref())
                .unwrap();
        eng.lsm_config.max_shard_facts = 2;
        for i in 0..5 {
            eng.upsert_fact(
                tok.as_ref(),
                &format!("Partitioned fact item {i} with distinct token alpha{i}."),
                "part",
                None,
                vec![],
                None,
            )
            .unwrap();
        }
        eng.compact_to_path(tok.as_ref(), &bp).unwrap();
        let mpath = manifest_path_for(&bp);
        assert!(mpath.exists(), "multi-shard compaction should write .bmanifest");
        let old_m = Bmanifest::load_from_path(&mpath).unwrap();
        assert!(old_m.entries.len() > 1, "expected multiple shards in manifest");
        let old_extra_paths: Vec<PathBuf> = old_m
            .entries
            .iter()
            .skip(1)
            .map(|e| dir.join(&e.bpack_rel))
            .collect();
        for p in &old_extra_paths {
            assert!(p.exists(), "extra shard must exist before async consolidation");
        }

        // Now raise max_shard_facts so async compaction consolidates into 1 shard and retires old manifest shards.
        eng.lsm_config.max_shard_facts = 100;
        assert!(eng
            .start_async_compaction(std::sync::Arc::clone(&tok), bp.clone())
            .unwrap());

        // Wait until background thread finishes staging.
        loop {
            let done = eng
                .pending_compaction
                .as_ref()
                .and_then(|p| p.job.as_ref())
                .is_some_and(|j| match j {
                    CompactionJob::Running(h) => h.is_finished(),
                    CompactionJob::Ready(_) => true,
                });
            if done {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        // Simulate a transient rename failure by moving the staged anchor file aside temporarily.
        let staged_anchor = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .find(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("multi.bpack.async.") && n.ends_with(".tmp"))
            })
            .expect("staged anchor temp file should exist");
        let hidden_staged = dir.join("staged_backup.tmp");
        std::fs::rename(&staged_anchor, &hidden_staged).unwrap();

        let err = eng.wait_compaction();
        assert!(err.is_err(), "rename failure must return Err");
        assert!(
            eng.is_compacting(),
            "pending_compaction must NOT be consumed when rename fails"
        );

        // Restore staged file and retry wait_compaction: should succeed cleanly and retire old manifest shards.
        std::fs::rename(&hidden_staged, &staged_anchor).unwrap();
        let stats = eng
            .wait_compaction()
            .unwrap()
            .expect("retry after transient failure should succeed");
        assert!(!eng.is_compacting());
        assert_eq!(stats.base_live, 5);
        assert!(!mpath.exists(), "single-shard consolidation should remove .bmanifest");
        for p in &old_extra_paths {
            assert!(!p.exists(), "old manifest shard {:?} must be retired", p);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn issue_57_has_nonassertive_ja_ending_edge_cases() {
        // Assertive adjectives ending in らしい must NOT be treated as non-assertive hearsay.
        assert!(!has_nonassertive_ja_ending("この仕様は新しいです。"));
        assert!(!has_nonassertive_ja_ending("この現象は珍しい。"));
        assert!(!has_nonassertive_ja_ending("この機能は素晴らしい。"));
        assert!(!has_nonassertive_ja_ending("本番環境は東京リージョンに配置されている。"));

        // Non-assertive negative / conjectural / quoted endings must be detected.
        assert!(has_nonassertive_ja_ending("東京じゃなかった。"));
        assert!(has_nonassertive_ja_ending("東京じゃなさそうです。"));
        assert!(has_nonassertive_ja_ending("東京ではありませんでした。"));
        assert!(has_nonassertive_ja_ending("東京じゃありませんでした。"));
        assert!(has_nonassertive_ja_ending("「東京ではない。」"));
        assert!(has_nonassertive_ja_ending("「移転したらしい」"));
    }

    #[test]
    fn issue_57_search_l0_delta_single_anchor_boost_and_superseded_shadowing() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue57_search_{}_{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("base.bpack");

        let mut st = Store::new();
        let mut ix = Index::new();
        let base_ids = crate::ingest::ingest(
            &mut st,
            &mut ix,
            &crate::atomize::SentenceAtomizer,
            &tok,
            "Legacy gateway routes traffic to alpha-node.",
            "net",
            10,
        );
        write_bpack(&bp, &st, &ix, &tok, &BuildOptions::default()).unwrap();

        let mut eng = OverlayEngine::open(&bp, None).unwrap();
        // Verify OverlayEngine::open acquired the store lock (creating `<bp>.lock`).
        assert!(
            PathBuf::from(format!("{}.lock", bp.display())).exists(),
            "OverlayEngine::open must acquire StoreLockGuard"
        );

        // 1) L0 delta anchor boost must be applied only once (+4.0 per matched anchor).
        eng.upsert_fact(
            &tok,
            "Primary cache cluster uses Valkey sentinel.",
            "cache",
            None,
            vec![],
            None,
        )
        .unwrap();
        let (no_anc, _) = eng.search(&tok, "Valkey sentinel", &[], None, 4);
        let (with_anc, _) = eng.search(
            &tok,
            "Valkey sentinel",
            &["Primary".to_string()],
            None,
            4,
        );
        let sc_no = no_anc.iter().find(|h| matches!(h.source, OverlaySource::Delta)).unwrap().score;
        let sc_yes = with_anc.iter().find(|h| matches!(h.source, OverlaySource::Delta)).unwrap().score;
        let diff = sc_yes - sc_no;
        assert!(
            (diff - 4.0).abs() < 1e-6,
            "expected single +4.0 anchor boost on L0 delta, got diff={diff} (no={sc_no}, yes={sc_yes})"
        );

        // 2) An L0 delta record marked `superseded_by` must shadow an older un-tombstoned shard copy.
        let mut shadowed = st.get(base_ids[0]).unwrap().clone();
        shadowed.superseded_by = Some(999_999);
        eng.delta_store.insert(shadowed);
        let (hits, _) = eng.search(&tok, "Legacy gateway alpha-node", &[], None, 8);
        assert!(
            hits.iter().all(|h| h.fact_id != base_ids[0]),
            "L0 superseded_by must shadow older shard hit"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn issue_57_session_turn_preserves_resident_anchors_and_no_empty_token_leak() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue57_sess_{}_{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("sess.bpack");

        let mut eng = OverlayEngine::open_or_create_with_wal(&bp, None, None, &tok).unwrap();
        let ids1 = eng
            .upsert_fact(&tok, "Billing service runs on port 8443.", "billing", None, vec![], None)
            .unwrap();
        let ids2 = eng
            .upsert_fact(&tok, "Auth service validates JWT tokens.", "auth", None, vec![], None)
            .unwrap();

        assert!(eng.pin_session_anchor("s1", ids1[0]));
        assert!(eng.pin_session_anchor("s1", ids2[0]));

        // Low-budget turn cannot fit both resident anchors, but must NOT permanently delete them.
        let _low = eng.session_turn(&tok, "s1", "billing port", 4, 0.5, 8);
        assert_eq!(
            eng.sessions.get("s1").unwrap().resident_anchors.len(),
            2,
            "low-budget turn must preserve all alive resident_anchors"
        );

        let full = eng.session_turn(&tok, "s1", "billing port", 256, 0.5, 8);
        assert!(full.resident_prefix_text.contains("8443"));
        assert!(full.resident_prefix_text.contains("JWT"));

        // Preconscious delta repack must not charge used_tokens for empty cleaned sentences.
        let _ = eng.upsert_fact(&tok, "[CURRENT 2026-12-01]", "meta", None, vec![], None);
        let pre = eng.preconscious_delta_repack(&tok, "s_empty", "2026-12-01", None, 64, 8);
        if pre.delta_slots.is_empty() {
            assert_eq!(pre.delta_tokens, 0, "empty cleaned slot must not charge delta_tokens");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }


    #[cfg(feature = "tiktoken")]
    #[test]
    fn issue_82_overlay_stigmergic_wave1_blocks_attr_trap_u4_trap_and_weak_single_word_boost() {
        let dir = std::env::temp_dir().join(format!(
            "babelea_overlay_issue82_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let tok = O200kTokenizer::new();

        let p_primary = make_temp_bpack(
            &dir,
            &[
                "青い折りたたみ傘の在庫は stock_umbrella_01 で管理されている。",
                "赤いレインコートは雨天用ギアである。",
                "黒いバックパックは防水仕様である。",
                "決済APIの担当者は高橋であり、handle_checkout を保守している。",
                "認証APIの担当者は佐藤である。",
                "通知APIの担当者は鈴木である。",
                "共通設定は cfg_loader_01 を呼び出す。",
                "共通設定のバックアップ手順。",
                "共通設定の履歴ログ。",
                "共通設定の監視アラート。",
            ],
        );

        let peer_dir = dir.join("peer");
        std::fs::create_dir_all(&peer_dir).unwrap();
        let p_peer = make_temp_bpack(
            &peer_dir,
            &[
                "stock_umbrella_01 connects to warehouse-east-03 with 42 units.",
                "fn handle_checkout calls charge_stripe_gateway.",
                "fn cfg_loader_01 loads default_timeout_ms from disk.",
            ],
        );

        let mut eng = OverlayEngine::open(&p_primary, None).unwrap();
        eng.add_peer_mount(
            "downstream",
            crate::federated::PackDomain::Code,
            OverlayEngine::open(&p_peer, None).unwrap(),
        );

        let price_trap = eng.stigmergic_pack(
            &tok,
            "青い折りたたみ傘の値段はいくらですか？",
            &[],
            200,
            12,
            3,
        );
        assert!(price_trap.passthrough, "price attr_trap must passthrough");
        assert_eq!(price_trap.waves_fired, 0, "price attr_trap must not fire waves");
        assert!(price_trap.slots.is_empty());

        let poss_trap = eng.stigmergic_pack(
            &tok,
            "決済APIの担当者の自宅住所はどこですか？",
            &[],
            200,
            12,
            3,
        );
        assert!(poss_trap.passthrough, "U4 possessive trap must passthrough");
        assert_eq!(poss_trap.waves_fired, 0, "U4 possessive trap must not fire waves");
        assert!(poss_trap.slots.is_empty());

        let weak_single = eng.stigmergic_pack(&tok, "設定 ランチ 音楽", &[], 200, 12, 3);
        assert!(
            weak_single.passthrough,
            "weak single-word match with raw_sc < 1.5 must passthrough, got: {:?}",
            weak_single.slots
        );
        assert_eq!(
            weak_single.waves_fired, 0,
            "weak single-word match must not fire waves"
        );
        assert!(weak_single.slots.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn issue_84_overlay_suppresses_phonetic_fallback_on_exact_lexical_match_and_dedups_delta() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue84_phon_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("base.bpack");

        let mut store = Store::new();
        let mut index = Index::new();
        for stmt in [
            "Stripe billing webhook verifies signatures before dispatch.",
            "カメラのストラップを新しいものに交換しました。",
            "EDINET提出書類の全角数字を正規化します。",
            "アイデンティティ管理システムを更新しました。",
        ] {
            ingest_raw_facts(
                &mut store,
                &mut index,
                &tok,
                &[RawFact {
                    statement: stmt.to_string(),
                    source_span: (0, stmt.len()),
                    aliases: Vec::new(),
                    title: None,
                    ..Default::default()
                }],
                "docs",
                20_100,
            );
        }
        write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).unwrap();

        let mut eng = OverlayEngine::open(&bp, None).unwrap();

        // 1) Exact lexical match for "Stripe" must suppress cross-script phonetic fallback to "ストラップ".
        let (hits_stripe, _) = eng.search(&tok, "Stripe billing webhook", &[], None, 10);
        assert!(
            hits_stripe
                .iter()
                .any(|h| eng.hit_text(&tok, h).contains("Stripe billing webhook")),
            "exact English match must be returned"
        );
        assert!(
            !hits_stripe
                .iter()
                .any(|h| eng.hit_text(&tok, h).contains("ストラップ")),
            "phonetic fallback must be suppressed when Stripe has an exact lexical match"
        );

        // 2) Lowercase "edinet" must not phonetically drag in "アイデンティティ".
        let (hits_edinet, _) = eng.search(&tok, "edinet 全角数字", &[], None, 10);
        assert!(
            !hits_edinet
                .iter()
                .any(|h| eng.hit_text(&tok, h).contains("アイデンティティ")),
            "lowercase edinet must not match アイデンティティ"
        );

        // 3) L0 delta_store cross-script phonetic scoring must not double-count a single target skeleton.
        eng.upsert_fact(&tok, "バックアップを毎晩実行します。", "ops", None, vec![], None)
            .unwrap();
        let (h_single, _) = eng.search(&tok, "backup", &[], None, 5);
        let (h_multi, _) = eng.search(&tok, "backup backups", &[], None, 5);
        let sc_single = h_single
            .iter()
            .find(|h| eng.hit_text(&tok, h).contains("バックアップ"))
            .map(|h| h.score)
            .unwrap();
        let sc_multi = h_multi
            .iter()
            .find(|h| eng.hit_text(&tok, h).contains("バックアップ"))
            .map(|h| h.score)
            .unwrap();
        assert!(
            (sc_single - sc_multi).abs() < 1e-9,
            "L0 delta phonetic hit must not double-count same target skeleton: single={sc_single} vs multi={sc_multi}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_with_wal_rejects_mismatched_tokenizer_without_touching_sidecars() {
        let dir = std::env::temp_dir().join(format!(
            "babelea_overlay_tok_mismatch_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("pack.bpack");
        let tomb = dir.join("pack.btomb");
        let wal = dir.join("pack.bwal");

        let base_entries: Vec<(Vec<u8>, u32)> =
            (0u32..=255u32).map(|b| (vec![b as u8], b)).collect();
        let tok_a = crate::tokenizer::BvocabTokenizer::from_codec(
            crate::tokenizer::bvocab::BvocabCodec::from_rank_entries(
                &base_entries,
                crate::tokenizer::O200K_DELIMITER,
            )
            .with_id("tok-a:1"),
        );
        let tok_b = crate::tokenizer::BvocabTokenizer::from_codec(
            crate::tokenizer::bvocab::BvocabCodec::from_rank_entries(
                &base_entries,
                crate::tokenizer::O200K_DELIMITER,
            )
            .with_id("tok-b:1"),
        );

        let mut store = Store::new();
        let mut index = Index::new();
        crate::ingest::ingest(
            &mut store,
            &mut index,
            &crate::atomize::SentenceAtomizer,
            &tok_a,
            "Primary cache uses Valkey.",
            "ops",
            20_000,
        );
        write_bpack(&bp, &store, &index, &tok_a, &BuildOptions::default()).unwrap();

        let err = match OverlayEngine::open_with_wal(&bp, Some(&tomb), Some(&wal), &tok_b) {
            Ok(_) => panic!("mismatched tokenizer must fail closed before opening WAL"),
            Err(e) => e,
        };
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(
            err.to_string().contains("tok-b:1") && err.to_string().contains("BABELEA_BVOCAB_PATH"),
            "unexpected error message: {err}"
        );
        assert!(!tomb.exists(), ".btomb must not be created on mismatch");
        assert!(!wal.exists(), ".bwal must not be created on mismatch");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
