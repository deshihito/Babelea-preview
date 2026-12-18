//! `.bpack` v2 Infinite Context extension section wire framing (`Tag 21..=24`),
//! IEEE 802.3 CRC-32 envelope validation, zero-copy typed views, and deterministic
//! attachment/injection over raw `.bpack` v2 bytes (Phase 21, Issue #162).
//!
//! ## Canonical Extension Section Tags
//! - [`TAG_SUMMARY_DAG`] (`21`): Zero-LLM deterministic hierarchical lossless summary DAG.
//! - [`TAG_BITEMPORAL_EPOCH`] (`22`): Bi-temporal interaction epoch validity table (`[valid_from, invalid_at)`).
//! - [`TAG_POLAR_QJL_INDEX`] (`23`): 3-bit PolarQuant + 1-bit QJL residual associative subspace index.
//! - [`TAG_SUFFIX_AUTOMATON`] (`24`): Dual-drafter corpus suffix automaton / compressed suffix index.
//!
//! ## 16-Byte Self-Identifying Section Envelope ([`InfiniteSectionHeader`])
//! Every `Tag 21..=24` section stored in `.bpack` v2 starts with a fixed 16-byte little-endian
//! envelope header:
//! - `0..4`: `magic` (`b"BINF"`)
//! - `4`: `version` (`1`)
//! - `5`: `tag_u8` (`21..=24`, matching the `.bpack` section directory `tag`)
//! - `6..8`: `flags: u16`
//! - `8..12`: `record_count: u32`
//! - `12..16`: `payload_crc32: u32` (IEEE 802.3 CRC-32 over `&section[16..]`)
//!
//! Legacy `.bpack` v1 and v2 shards that do not carry `Tag 21..=24` open with zero overhead
//! and expose empty `&[]` slices (`has_*() == false`) alongside backward-compatible defaults
//! (such as [`BitemporalEpochWindow::default`] `= [0, u32::MAX)`).

use crate::bpack::{Bpack, BPACK_VERSION};
use std::io;

/// `.bpack` v2 section tag for the zero-LLM hierarchical lossless summary DAG (`21`).
pub const TAG_SUMMARY_DAG: u32 = 21;

/// `.bpack` v2 section tag for the bi-temporal epoch validity table (`22`).
pub const TAG_BITEMPORAL_EPOCH: u32 = 22;

/// `.bpack` v2 section tag for the 3-bit PolarQuant + 1-bit QJL index (`23`).
pub const TAG_POLAR_QJL_INDEX: u32 = 23;

/// `.bpack` v2 section tag for the corpus suffix automaton drafter index (`24`).
pub const TAG_SUFFIX_AUTOMATON: u32 = 24;

/// Minimum section tag reserved for Phase 21 Infinite Context extensions (`21`).
pub const INFINITE_SECTION_TAG_MIN: u32 = TAG_SUMMARY_DAG;

/// Maximum section tag reserved for Phase 21 Infinite Context extensions (`24`).
pub const INFINITE_SECTION_TAG_MAX: u32 = TAG_SUFFIX_AUTOMATON;

/// Canonical ascending list of all Infinite Context `.bpack` extension tags (`21..=24`).
pub const ALL_INFINITE_SECTION_TAGS: [u32; 4] = [
    TAG_SUMMARY_DAG,
    TAG_BITEMPORAL_EPOCH,
    TAG_POLAR_QJL_INDEX,
    TAG_SUFFIX_AUTOMATON,
];

/// Canonical ascending list of shard-global opaque Infinite Context extension tags (`21, 23, 24`)
/// whose internal structure cannot be remapped across changing `dense_id`s without re-indexing.
pub const OPAQUE_INFINITE_SECTION_TAGS: [u32; 3] = [
    TAG_SUMMARY_DAG,
    TAG_POLAR_QJL_INDEX,
    TAG_SUFFIX_AUTOMATON,
];

/// Fixed byte stride (`8` bytes: `(valid_from: u32, invalid_at: u32)`) per `dense_id` row in [`TAG_BITEMPORAL_EPOCH`].
pub const BITEMPORAL_EPOCH_RECORD_BYTES: usize = 8;

/// 4-byte ASCII magic prefix at offset `0..4` of every `Tag 21..=24` section envelope.
pub const INFINITE_SECTION_MAGIC: [u8; 4] = *b"BINF";

/// Current wire envelope version for [`InfiniteSectionHeader`].
pub const INFINITE_SECTION_VERSION: u8 = 1;

/// Fixed byte length of [`InfiniteSectionHeader`] (`16` bytes).
pub const INFINITE_SECTION_HEADER_BYTES: usize = 16;

/// Backward-compatible default `valid_from` epoch (`0`) for legacy shards without `Tag 22`.
pub const DEFAULT_BITEMPORAL_VALID_FROM: u32 = 0;

/// Backward-compatible default `invalid_at` epoch (`u32::MAX`) for legacy shards without `Tag 22`.
pub const DEFAULT_BITEMPORAL_INVALID_AT: u32 = u32::MAX;

/// Computes the IEEE 802.3 CRC-32 checksum over `data` using the zero-dependency lookup table.
#[inline]
#[must_use]
pub fn crc32_ieee(data: &[u8]) -> u32 {
    crate::ingest::media_deflate::crc32(data)
}

/// Returns `true` iff `tag` is one of the Infinite Context `.bpack` extension tags (`21..=24`).
#[inline]
#[must_use]
pub const fn is_infinite_section_tag(tag: u32) -> bool {
    tag >= INFINITE_SECTION_TAG_MIN && tag <= INFINITE_SECTION_TAG_MAX
}

/// Returns `true` iff `tag` is an opaque shard-global Infinite Context section (`21, 23, 24`).
#[inline]
#[must_use]
pub const fn is_opaque_infinite_section_tag(tag: u32) -> bool {
    matches!(
        tag,
        TAG_SUMMARY_DAG | TAG_POLAR_QJL_INDEX | TAG_SUFFIX_AUTOMATON
    )
}

/// Returns the canonical human-readable section label for an Infinite Context tag (`21..=24`).
#[inline]
#[must_use]
pub const fn infinite_section_tag_name(tag: u32) -> Option<&'static str> {
    match tag {
        TAG_SUMMARY_DAG => Some("SUMMARY_DAG"),
        TAG_BITEMPORAL_EPOCH => Some("BITEMPORAL_EPOCH"),
        TAG_POLAR_QJL_INDEX => Some("POLAR_QJL_INDEX"),
        TAG_SUFFIX_AUTOMATON => Some("SUFFIX_AUTOMATON"),
        _ => None,
    }
}

/// Typed identifier for the four `.bpack` v2 Infinite Context extension sections (`Tag 21..=24`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InfiniteSectionTag {
    /// `TAG_SUMMARY_DAG` (`21`).
    SummaryDag = 21,
    /// `TAG_BITEMPORAL_EPOCH` (`22`).
    BitemporalEpoch = 22,
    /// `TAG_POLAR_QJL_INDEX` (`23`).
    PolarQjlIndex = 23,
    /// `TAG_SUFFIX_AUTOMATON` (`24`).
    SuffixAutomaton = 24,
}

impl InfiniteSectionTag {
    /// Converts a raw `u32` section tag into [`InfiniteSectionTag`] if in `21..=24`.
    #[inline]
    #[must_use]
    pub const fn from_u32(tag: u32) -> Option<Self> {
        match tag {
            TAG_SUMMARY_DAG => Some(Self::SummaryDag),
            TAG_BITEMPORAL_EPOCH => Some(Self::BitemporalEpoch),
            TAG_POLAR_QJL_INDEX => Some(Self::PolarQjlIndex),
            TAG_SUFFIX_AUTOMATON => Some(Self::SuffixAutomaton),
            _ => None,
        }
    }

    /// Converts a raw `u8` envelope tag byte into [`InfiniteSectionTag`] if in `21..=24`.
    #[inline]
    #[must_use]
    pub const fn from_u8(tag: u8) -> Option<Self> {
        Self::from_u32(tag as u32)
    }

    /// Returns the raw `u32` `.bpack` directory tag (`21..=24`).
    #[inline]
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Returns the raw `u8` envelope tag (`21..=24`).
    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Returns the canonical human-readable section name.
    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::SummaryDag => "SUMMARY_DAG",
            Self::BitemporalEpoch => "BITEMPORAL_EPOCH",
            Self::PolarQjlIndex => "POLAR_QJL_INDEX",
            Self::SuffixAutomaton => "SUFFIX_AUTOMATON",
        }
    }
}

/// Half-open bi-temporal interaction epoch validity interval `[valid_from, invalid_at)`.
///
/// Legacy `.bpack` v1 and v2 shards without [`TAG_BITEMPORAL_EPOCH`] (`22`) default every
/// live fact to `[0, u32::MAX)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitemporalEpochWindow {
    /// Inclusive starting epoch at which the fact became valid (`0` by default).
    pub valid_from: u32,
    /// Exclusive ending epoch at which the fact was superseded/invalidated (`u32::MAX` if still active).
    pub invalid_at: u32,
}

impl Default for BitemporalEpochWindow {
    #[inline]
    fn default() -> Self {
        Self {
            valid_from: DEFAULT_BITEMPORAL_VALID_FROM,
            invalid_at: DEFAULT_BITEMPORAL_INVALID_AT,
        }
    }
}

impl BitemporalEpochWindow {
    /// Returns `true` iff this fact is active at `as_of_epoch` (`valid_from <= as_of_epoch < invalid_at`).
    #[inline]
    #[must_use]
    pub const fn is_active_at(self, as_of_epoch: u32) -> bool {
        self.valid_from <= as_of_epoch && as_of_epoch < self.invalid_at
    }
}

/// Fixed 16-byte self-identifying section envelope header at offset `0..16` of every
/// `Tag 21..=24` section in `.bpack` v2.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfiniteSectionHeader {
    /// 4-byte ASCII magic (`*b"BINF"`).
    pub magic: [u8; 4],
    /// Envelope wire format version (`1`).
    pub version: u8,
    /// Single-byte section tag (`21..=24`), required to match the `.bpack` directory entry tag.
    pub tag_u8: u8,
    /// Codec-specific bitflags (little-endian `u16`).
    pub flags: u16,
    /// Codec-declared record or node count (little-endian `u32`).
    pub record_count: u32,
    /// IEEE 802.3 CRC-32 checksum over the payload slice `&section[16..]` (little-endian `u32`).
    pub payload_crc32: u32,
}

const _: () =
    assert!(core::mem::size_of::<InfiniteSectionHeader>() == INFINITE_SECTION_HEADER_BYTES);

impl InfiniteSectionHeader {
    /// Constructs a validated 16-byte [`InfiniteSectionHeader`] for `tag` (`21..=24`) and `payload`.
    pub fn new(tag: u32, flags: u16, record_count: u32, payload: &[u8]) -> io::Result<Self> {
        let Some(typed_tag) = InfiniteSectionTag::from_u32(tag) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid infinite section tag {tag} (expected 21..=24)"),
            ));
        };
        Ok(Self {
            magic: INFINITE_SECTION_MAGIC,
            version: INFINITE_SECTION_VERSION,
            tag_u8: typed_tag.as_u8(),
            flags,
            record_count,
            payload_crc32: crc32_ieee(payload),
        })
    }

    /// Serializes this 16-byte header into canonical little-endian wire bytes.
    #[inline]
    #[must_use]
    pub const fn to_bytes(&self) -> [u8; INFINITE_SECTION_HEADER_BYTES] {
        let flags = self.flags.to_le_bytes();
        let count = self.record_count.to_le_bytes();
        let crc = self.payload_crc32.to_le_bytes();
        [
            self.magic[0],
            self.magic[1],
            self.magic[2],
            self.magic[3],
            self.version,
            self.tag_u8,
            flags[0],
            flags[1],
            count[0],
            count[1],
            count[2],
            count[3],
            crc[0],
            crc[1],
            crc[2],
            crc[3],
        ]
    }

    /// Decodes and validates the 16-byte header prefix from `section_bytes` (without scanning payload CRC).
    pub fn from_bytes(section_bytes: &[u8]) -> io::Result<Self> {
        if section_bytes.len() < INFINITE_SECTION_HEADER_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "truncated infinite section header: got {} bytes, need at least {}",
                    section_bytes.len(),
                    INFINITE_SECTION_HEADER_BYTES
                ),
            ));
        }
        let magic = [
            section_bytes[0],
            section_bytes[1],
            section_bytes[2],
            section_bytes[3],
        ];
        if magic != INFINITE_SECTION_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid infinite section magic (expected BINF)",
            ));
        }
        let version = section_bytes[4];
        if version != INFINITE_SECTION_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported infinite section version {version} (expected {INFINITE_SECTION_VERSION})"
                ),
            ));
        }
        let tag_u8 = section_bytes[5];
        if InfiniteSectionTag::from_u8(tag_u8).is_none() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid infinite section header tag_u8 {tag_u8} (expected 21..=24)"),
            ));
        }
        let flags = u16::from_le_bytes([section_bytes[6], section_bytes[7]]);
        let record_count = u32::from_le_bytes([
            section_bytes[8],
            section_bytes[9],
            section_bytes[10],
            section_bytes[11],
        ]);
        let payload_crc32 = u32::from_le_bytes([
            section_bytes[12],
            section_bytes[13],
            section_bytes[14],
            section_bytes[15],
        ]);
        Ok(Self {
            magic,
            version,
            tag_u8,
            flags,
            record_count,
            payload_crc32,
        })
    }

    /// Returns the typed [`InfiniteSectionTag`] if `self.tag_u8` is in `21..=24`.
    #[inline]
    #[must_use]
    pub const fn typed_tag(&self) -> Option<InfiniteSectionTag> {
        InfiniteSectionTag::from_u8(self.tag_u8)
    }
}

/// Encodes `payload` inside a validated 16-byte [`InfiniteSectionHeader`] envelope (`BINF` v1).
pub fn encode_infinite_section(
    tag: u32,
    flags: u16,
    record_count: u32,
    payload: &[u8],
) -> io::Result<Vec<u8>> {
    let header = InfiniteSectionHeader::new(tag, flags, record_count, payload)?;
    let total_len = INFINITE_SECTION_HEADER_BYTES
        .checked_add(payload.len())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "infinite section byte length overflow",
            )
        })?;
    let mut out = Vec::new();
    out.try_reserve_exact(total_len).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "infinite section allocation exceeds memory limit",
        )
    })?;
    out.extend_from_slice(&header.to_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}

/// Validates ONLY the 16-byte [`InfiniteSectionHeader`] prefix (`magic == BINF`, `version == 1`,
/// `tag_u8 == expected_tag`), total section bounds, and—when `expected_tag == TAG_BITEMPORAL_EPOCH (22)`—that
/// `record_count * 8 == total_section_len - 16` (and `record_count == num_facts` when
/// `expected_num_facts` is provided), in $O(1)$ without touching or CRC-scanning payload bytes.
pub fn validate_infinite_section_header(
    expected_tag: u32,
    header_prefix: &[u8],
    total_section_len: usize,
    expected_num_facts: Option<u32>,
) -> io::Result<InfiniteSectionHeader> {
    if !is_infinite_section_tag(expected_tag) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("expected_tag {expected_tag} is outside infinite tag range 21..=24"),
        ));
    }
    if total_section_len < INFINITE_SECTION_HEADER_BYTES
        || header_prefix.len() < INFINITE_SECTION_HEADER_BYTES
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "truncated infinite section {expected_tag} header: got {} bytes, need at least {}",
                total_section_len.min(header_prefix.len()),
                INFINITE_SECTION_HEADER_BYTES
            ),
        ));
    }
    let header =
        InfiniteSectionHeader::from_bytes(&header_prefix[..INFINITE_SECTION_HEADER_BYTES])?;
    if u32::from(header.tag_u8) != expected_tag {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "infinite section tag mismatch: directory tag {expected_tag} != envelope tag_u8 {}",
                header.tag_u8
            ),
        ));
    }
    if expected_tag == TAG_BITEMPORAL_EPOCH {
        let payload_len = total_section_len - INFINITE_SECTION_HEADER_BYTES;
        let expected_payload_len = (header.record_count as usize)
            .checked_mul(BITEMPORAL_EPOCH_RECORD_BYTES)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "TAG_BITEMPORAL_EPOCH byte length overflow",
                )
            })?;
        if payload_len != expected_payload_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "TAG_BITEMPORAL_EPOCH payload length {payload_len} != record_count * {BITEMPORAL_EPOCH_RECORD_BYTES} ({expected_payload_len})"
                ),
            ));
        }
        if let Some(num_facts) = expected_num_facts {
            if header.record_count != num_facts {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "TAG_BITEMPORAL_EPOCH record_count {} != num_facts ({num_facts})",
                        header.record_count
                    ),
                ));
            }
        }
    }
    Ok(header)
}

/// Validates that `section_bytes` contains a well-formed 16-byte [`InfiniteSectionHeader`]
/// matching `expected_tag` (`21..=24`), satisfies any tag-specific row-count invariant, and
/// matches `payload_crc32`.
///
/// Fails closed with [`io::ErrorKind::InvalidData`] on truncation, wrong magic, unsupported
/// version, tag mismatch, `TAG_BITEMPORAL_EPOCH` row-count mismatch, or payload CRC-32 corruption.
pub fn validate_infinite_section_envelope(
    expected_tag: u32,
    section_bytes: &[u8],
) -> io::Result<InfiniteSectionHeader> {
    validate_infinite_section_envelope_with_facts(expected_tag, section_bytes, None)
}

/// Validates `section_bytes` against `expected_tag` (`21..=24`), full payload CRC-32, and
/// pack-level `num_facts` (enforcing `record_count == num_facts` and `payload.len() == num_facts * 8`
/// for [`TAG_BITEMPORAL_EPOCH`]).
pub fn validate_infinite_section_envelope_for_pack(
    expected_tag: u32,
    section_bytes: &[u8],
    num_facts: u32,
) -> io::Result<InfiniteSectionHeader> {
    validate_infinite_section_envelope_with_facts(expected_tag, section_bytes, Some(num_facts))
}

fn validate_infinite_section_envelope_with_facts(
    expected_tag: u32,
    section_bytes: &[u8],
    expected_num_facts: Option<u32>,
) -> io::Result<InfiniteSectionHeader> {
    let header = validate_infinite_section_header(
        expected_tag,
        section_bytes,
        section_bytes.len(),
        expected_num_facts,
    )?;
    let payload = &section_bytes[INFINITE_SECTION_HEADER_BYTES..];
    let actual_crc = crc32_ieee(payload);
    if actual_crc != header.payload_crc32 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "infinite section {expected_tag} payload CRC-32 mismatch: expected {:#010x}, got {actual_crc:#010x}",
                header.payload_crc32
            ),
        ));
    }
    Ok(header)
}

/// Decodes and validates an Infinite Context section slice into a zero-copy [`InfiniteSectionView`].
#[inline]
pub fn decode_infinite_section(
    expected_tag: u32,
    section_bytes: &[u8],
) -> io::Result<InfiniteSectionView<'_>> {
    InfiniteSectionView::parse(expected_tag, section_bytes)
}

/// Normalizes caller-supplied section bytes for `tag` (`21..=24`):
/// - If `input` begins with `b"BINF"`, validates it strictly as a pre-framed
///   [`InfiniteSectionHeader`] envelope (failing closed on truncation, tag mismatch, row-count
///   mismatch, or bad CRC-32) and returns it verbatim without double-framing.
/// - Otherwise wraps `input` as raw payload bytes in a canonical [`InfiniteSectionHeader`]
///   (`flags = 0`, `record_count = (input.len() / 8) as u32` for [`TAG_BITEMPORAL_EPOCH`] or `0`
///   for other tags, `payload_crc32 = crc32_ieee(input)`).
pub fn normalize_infinite_section_bytes(tag: u32, input: &[u8]) -> io::Result<Vec<u8>> {
    if !is_infinite_section_tag(tag) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid infinite section tag {tag} (expected 21..=24)"),
        ));
    }
    if input.starts_with(&INFINITE_SECTION_MAGIC) {
        validate_infinite_section_envelope(tag, input)?;
        return Ok(input.to_vec());
    }
    if tag == TAG_BITEMPORAL_EPOCH {
        if input.len() % BITEMPORAL_EPOCH_RECORD_BYTES != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unframed TAG_BITEMPORAL_EPOCH payload length {} is not a multiple of {BITEMPORAL_EPOCH_RECORD_BYTES}",
                    input.len()
                ),
            ));
        }
        let record_count =
            u32::try_from(input.len() / BITEMPORAL_EPOCH_RECORD_BYTES).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "TAG_BITEMPORAL_EPOCH record_count exceeds u32::MAX",
                )
            })?;
        return encode_infinite_section(tag, 0, record_count, input);
    }
    encode_infinite_section(tag, 0, 0, input)
}

/// Zero-copy validated view over a `Tag 21..=24` section slice inside an `mmap`- or buffer-backed [`Bpack`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfiniteSectionView<'a> {
    header: InfiniteSectionHeader,
    tag: InfiniteSectionTag,
    raw_section: &'a [u8],
    payload: &'a [u8],
}

impl<'a> InfiniteSectionView<'a> {
    /// Parses and CRC-verifies `section_bytes` against `expected_tag` (`21..=24`).
    pub fn parse(expected_tag: u32, section_bytes: &'a [u8]) -> io::Result<Self> {
        let header = validate_infinite_section_envelope(expected_tag, section_bytes)?;
        let tag = InfiniteSectionTag::from_u8(header.tag_u8).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "invalid infinite section tag")
        })?;
        Ok(Self {
            header,
            tag,
            raw_section: section_bytes,
            payload: &section_bytes[INFINITE_SECTION_HEADER_BYTES..],
        })
    }

    /// Parses and CRC-verifies `section_bytes` for any valid Infinite Context tag (`21..=24`).
    pub fn parse_any(section_bytes: &'a [u8]) -> io::Result<Self> {
        let header = InfiniteSectionHeader::from_bytes(section_bytes)?;
        Self::parse(u32::from(header.tag_u8), section_bytes)
    }

    /// Constructs a view without re-scanning payload CRC-32 for a [`Bpack`] slice whose CRC-32
    /// has already been verified and cached via `OnceLock`.
    #[inline]
    pub(crate) fn from_prevalidated(
        expected_tag: u32,
        section_bytes: &'a [u8],
        num_facts: u32,
    ) -> Option<Self> {
        if section_bytes.len() < INFINITE_SECTION_HEADER_BYTES {
            return None;
        }
        let header = validate_infinite_section_header(
            expected_tag,
            &section_bytes[..INFINITE_SECTION_HEADER_BYTES],
            section_bytes.len(),
            Some(num_facts),
        )
        .ok()?;
        let tag = InfiniteSectionTag::from_u8(header.tag_u8)?;
        Some(Self {
            header,
            tag,
            raw_section: section_bytes,
            payload: &section_bytes[INFINITE_SECTION_HEADER_BYTES..],
        })
    }

    /// Decoded 16-byte envelope header.
    #[inline]
    #[must_use]
    pub const fn header(&self) -> &InfiniteSectionHeader {
        &self.header
    }

    /// Typed section tag (`21..=24`).
    #[inline]
    #[must_use]
    pub const fn tag(&self) -> InfiniteSectionTag {
        self.tag
    }

    /// Raw `u32` section tag (`21..=24`).
    #[inline]
    #[must_use]
    pub const fn tag_u32(&self) -> u32 {
        self.tag.as_u32()
    }

    /// Codec-specific `flags` field from the 16-byte envelope header.
    #[inline]
    #[must_use]
    pub const fn flags(&self) -> u16 {
        self.header.flags
    }

    /// Codec-declared `record_count` field from the 16-byte envelope header.
    #[inline]
    #[must_use]
    pub const fn record_count(&self) -> u32 {
        self.header.record_count
    }

    /// IEEE 802.3 CRC-32 checksum stored in the 16-byte envelope header.
    #[inline]
    #[must_use]
    pub const fn payload_crc32(&self) -> u32 {
        self.header.payload_crc32
    }

    /// Zero-copy slice of the inner codec payload (`&raw_section[16..]`).
    #[inline]
    #[must_use]
    pub const fn payload(&self) -> &'a [u8] {
        self.payload
    }

    /// Zero-copy slice of the complete section bytes (`[16B header | payload]`).
    #[inline]
    #[must_use]
    pub const fn raw_section(&self) -> &'a [u8] {
        self.raw_section
    }
}

macro_rules! define_typed_infinite_view {
    ($name:ident, $tag_const:ident, $doc:expr) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $name<'a>(InfiniteSectionView<'a>);

        impl<'a> $name<'a> {
            /// Parses and CRC-verifies `section_bytes` for this specific Infinite Context tag.
            #[inline]
            pub fn parse(section_bytes: &'a [u8]) -> io::Result<Self> {
                InfiniteSectionView::parse($tag_const, section_bytes).map(Self)
            }

            /// Borrows a zero-copy CRC-verified typed view from `pack`, returning `None`
            /// on legacy v1/v2 shards where this section is absent (or if payload CRC-32 fails).
            #[inline]
            #[must_use]
            pub fn from_bpack(pack: &'a Bpack) -> Option<Self> {
                pack.infinite_section_view($tag_const).map(Self)
            }

            /// Fallibly borrows a zero-copy CRC-verified typed view from `pack`, returning
            /// `Ok(None)` when absent and `Err(InvalidData)` if payload CRC-32 fails.
            #[inline]
            pub fn try_from_bpack(pack: &'a Bpack) -> io::Result<Option<Self>> {
                pack.try_infinite_section_view($tag_const)
                    .map(|opt| opt.map(Self))
            }

            /// Underlying generic [`InfiniteSectionView`].
            #[inline]
            #[must_use]
            pub const fn as_view(&self) -> InfiniteSectionView<'a> {
                self.0
            }

            /// Decoded 16-byte [`InfiniteSectionHeader`].
            #[inline]
            #[must_use]
            pub const fn header(&self) -> &InfiniteSectionHeader {
                self.0.header()
            }

            /// Envelope `flags: u16`.
            #[inline]
            #[must_use]
            pub const fn flags(&self) -> u16 {
                self.0.flags()
            }

            /// Envelope `record_count: u32`.
            #[inline]
            #[must_use]
            pub const fn record_count(&self) -> u32 {
                self.0.record_count()
            }

            /// Verified IEEE CRC-32 of [`Self::payload`].
            #[inline]
            #[must_use]
            pub const fn payload_crc32(&self) -> u32 {
                self.0.payload_crc32()
            }

            /// Zero-copy inner codec payload slice (`&raw_section[16..]`).
            #[inline]
            #[must_use]
            pub const fn payload(&self) -> &'a [u8] {
                self.0.payload()
            }

            /// Zero-copy full `.bpack` section slice (`[16B header | payload]`).
            #[inline]
            #[must_use]
            pub const fn raw_section(&self) -> &'a [u8] {
                self.0.raw_section()
            }
        }
    };
}

define_typed_infinite_view!(
    SummaryDagSectionView,
    TAG_SUMMARY_DAG,
    "Zero-copy typed view over `TAG_SUMMARY_DAG` (`21`)."
);
define_typed_infinite_view!(
    BitemporalEpochSectionView,
    TAG_BITEMPORAL_EPOCH,
    "Zero-copy typed view over `TAG_BITEMPORAL_EPOCH` (`22`)."
);
define_typed_infinite_view!(
    PolarQjlSectionView,
    TAG_POLAR_QJL_INDEX,
    "Zero-copy typed view over `TAG_POLAR_QJL_INDEX` (`23`)."
);
define_typed_infinite_view!(
    SuffixAutomatonSectionView,
    TAG_SUFFIX_AUTOMATON,
    "Zero-copy typed view over `TAG_SUFFIX_AUTOMATON` (`24`)."
);

/// Type alias for [`BitemporalEpochSectionView`].
pub type BitemporalEpochView<'a> = BitemporalEpochSectionView<'a>;

impl<'a> BitemporalEpochSectionView<'a> {
    /// Zero-copy $O(1)$ read of an 8-byte `(valid_from: u32, invalid_at: u32)` record at `dense_id`
    /// strictly bounded by `dense_id < self.record_count()` and `record_count * 8 == payload.len()`.
    #[inline]
    #[must_use]
    pub fn dense_window_8b(&self, dense_id: u32) -> Option<BitemporalEpochWindow> {
        if dense_id >= self.record_count() {
            return None;
        }
        let payload = self.payload();
        let expected_len = (self.record_count() as usize)
            .checked_mul(BITEMPORAL_EPOCH_RECORD_BYTES)?;
        if payload.len() != expected_len {
            return None;
        }
        let idx = dense_id as usize;
        let off = idx.checked_mul(BITEMPORAL_EPOCH_RECORD_BYTES)?;
        let end = off.checked_add(BITEMPORAL_EPOCH_RECORD_BYTES)?;
        if end > payload.len() {
            return None;
        }
        let valid_from = u32::from_le_bytes([
            payload[off],
            payload[off + 1],
            payload[off + 2],
            payload[off + 3],
        ]);
        let invalid_at = u32::from_le_bytes([
            payload[off + 4],
            payload[off + 5],
            payload[off + 6],
            payload[off + 7],
        ]);
        Some(BitemporalEpochWindow {
            valid_from,
            invalid_at,
        })
    }
}

/// Builder for assembling and framing multiple `Tag 21..=24` sections before injecting them
/// into a `.bpack` v2 image.
#[derive(Clone, Debug, Default)]
pub struct InfiniteSectionBuilder {
    framed_by_slot: [Option<Vec<u8>>; 4],
}

impl InfiniteSectionBuilder {
    /// Creates an empty [`InfiniteSectionBuilder`].
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Encodes `payload` inside a 16-byte [`InfiniteSectionHeader`] for `tag` (`21..=24`)
    /// and stages it in this builder.
    pub fn add_payload(
        &mut self,
        tag: u32,
        flags: u16,
        record_count: u32,
        payload: &[u8],
    ) -> io::Result<&mut Self> {
        let Some(slot) = slot_for_tag(tag) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid infinite section tag {tag} (expected 21..=24)"),
            ));
        };
        let framed = encode_infinite_section(tag, flags, record_count, payload)?;
        validate_infinite_section_envelope(tag, &framed)?;
        self.framed_by_slot[slot] = Some(framed);
        Ok(self)
    }

    /// Validates a pre-framed `BINF` section for `tag` (`21..=24`) and stages it in this builder.
    pub fn add_framed_section(&mut self, tag: u32, framed_bytes: &[u8]) -> io::Result<&mut Self> {
        let Some(slot) = slot_for_tag(tag) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid infinite section tag {tag} (expected 21..=24)"),
            ));
        };
        validate_infinite_section_envelope(tag, framed_bytes)?;
        self.framed_by_slot[slot] = Some(framed_bytes.to_vec());
        Ok(self)
    }

    /// Attaches all staged `Tag 21..=24` sections onto `raw_bpack` (`.bpack` v2).
    pub fn attach_to_bpack(&self, raw_bpack: &[u8]) -> io::Result<Vec<u8>> {
        let mut refs: Vec<(u32, &[u8])> = Vec::with_capacity(4);
        for (idx, opt) in self.framed_by_slot.iter().enumerate() {
            if let Some(bytes) = opt {
                refs.push((ALL_INFINITE_SECTION_TAGS[idx], bytes.as_slice()));
            }
        }
        attach_framed_infinite_sections_to_bpack(raw_bpack, &refs)
    }
}

#[inline]
pub(crate) const fn slot_for_tag(tag: u32) -> Option<usize> {
    if is_infinite_section_tag(tag) {
        Some((tag - INFINITE_SECTION_TAG_MIN) as usize)
    } else {
        None
    }
}

/// Attaches or updates one or more Infinite Context sections (`Tag 21..=24`) on a validated
/// `.bpack` v2 image, returning a new 64-byte-aligned `.bpack` v2 byte vector with updated
/// section directory and `O(1)` header + full-payload FNV-1a checksums.
///
/// Each `(tag, bytes)` entry in `sections` may be either:
/// - A pre-framed `BINF` envelope produced by [`encode_infinite_section`] (strictly validated
///   for tag match, `TAG_BITEMPORAL_EPOCH` row-count parity with `num_facts`, and payload CRC-32), or
/// - Raw unframed codec payload bytes (automatically wrapped in a canonical v1 `BINF` envelope
///   with `flags = 0`, `record_count = num_facts` for `TAG_BITEMPORAL_EPOCH` or `0` for other tags,
///   and `payload_crc32 = crc32_ieee(bytes)`).
///
/// Fails closed with [`io::ErrorKind::InvalidData`] if `raw_bpack` is malformed or v1, if any
/// `tag` is outside `21..=24`, if `sections` contains duplicate tags, if a `TAG_BITEMPORAL_EPOCH`
/// table does not match `num_facts * 8` bytes, or if a `BINF`-prefixed input has a truncated
/// header, wrong version/tag, or mismatched payload CRC-32.
pub fn attach_infinite_sections_to_bpack(
    raw_bpack: &[u8],
    sections: &[(u32, &[u8])],
) -> io::Result<Vec<u8>> {
    attach_sections_impl(raw_bpack, sections, false)
}

/// Strict variant of [`attach_infinite_sections_to_bpack`] requiring every entry in
/// `framed_sections` to already carry a valid 16-byte [`InfiniteSectionHeader`] (`BINF` v1).
pub fn attach_framed_infinite_sections_to_bpack(
    raw_bpack: &[u8],
    framed_sections: &[(u32, &[u8])],
) -> io::Result<Vec<u8>> {
    attach_sections_impl(raw_bpack, framed_sections, true)
}

fn attach_sections_impl(
    raw_bpack: &[u8],
    sections: &[(u32, &[u8])],
    require_preframed: bool,
) -> io::Result<Vec<u8>> {
    let parsed = Bpack::from_bytes(raw_bpack.to_vec())?;
    if parsed.version() < BPACK_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "infinite extension sections (Tags 21..=24) require .bpack v2",
        ));
    }
    let num_facts = parsed.num_facts();

    let mut staged: [Option<Vec<u8>>; 4] = [None, None, None, None];
    for &(tag, data) in sections {
        let Some(slot) = slot_for_tag(tag) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("cannot attach non-infinite section tag {tag} (expected 21..=24)"),
            ));
        };
        if staged[slot].is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("duplicate infinite section tag {tag} in attachment request"),
            ));
        }
        let framed = if require_preframed {
            validate_infinite_section_envelope_for_pack(tag, data, num_facts)?;
            data.to_vec()
        } else {
            let norm = normalize_infinite_section_bytes(tag, data)?;
            validate_infinite_section_envelope_for_pack(tag, &norm, num_facts)?;
            norm
        };
        staged[slot] = Some(framed);
    }

    let existing = parsed.raw_directory_sections();
    let mut merged_sections: Vec<(u32, &[u8])> = Vec::with_capacity(existing.len() + 4);
    let mut emitted_slot = [false; 4];

    for (tag, slice) in existing {
        if let Some(slot) = slot_for_tag(tag) {
            if let Some(ref replacement) = staged[slot] {
                merged_sections.push((tag, replacement.as_slice()));
                emitted_slot[slot] = true;
            } else {
                validate_infinite_section_envelope_for_pack(tag, slice, num_facts)?;
                merged_sections.push((tag, slice));
                emitted_slot[slot] = true;
            }
        } else {
            merged_sections.push((tag, slice));
        }
    }

    for slot in 0..4 {
        if !emitted_slot[slot] {
            if let Some(ref bytes) = staged[slot] {
                merged_sections.push((ALL_INFINITE_SECTION_TAGS[slot], bytes.as_slice()));
            }
        }
    }

    crate::bpack::rebuild_bpack_v2_with_sections(parsed.header(), &merged_sections)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_roundtrip_and_crc_verification() {
        let payload = b"deterministic-infinite-payload";
        let hdr = InfiniteSectionHeader::new(TAG_SUMMARY_DAG, 0x1234, 77, payload).unwrap();
        let raw = hdr.to_bytes();
        assert_eq!(&raw[0..4], b"BINF");
        assert_eq!(raw[4], 1);
        assert_eq!(raw[5], 21);

        let parsed = InfiniteSectionHeader::from_bytes(&raw).unwrap();
        assert_eq!(parsed, hdr);
        assert_eq!(parsed.typed_tag(), Some(InfiniteSectionTag::SummaryDag));

        let framed = encode_infinite_section(TAG_SUMMARY_DAG, 0x1234, 77, payload).unwrap();
        let view = InfiniteSectionView::parse_any(&framed).unwrap();
        assert_eq!(view.tag(), InfiniteSectionTag::SummaryDag);
        assert_eq!(view.flags(), 0x1234);
        assert_eq!(view.record_count(), 77);
        assert_eq!(view.payload(), payload);
    }

    #[test]
    fn invalid_headers_and_incomplete_bitemporal_tables_fail_closed() {
        assert_eq!(
            InfiniteSectionHeader::from_bytes(&[0u8; 15])
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        let mut bad = encode_infinite_section(TAG_SUFFIX_AUTOMATON, 0, 1, b"abc").unwrap();
        bad[16] ^= 0xFF;
        assert_eq!(
            validate_infinite_section_envelope(TAG_SUFFIX_AUTOMATON, &bad)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );

        // TAG_BITEMPORAL_EPOCH enforces record_count * 8 == payload.len() and caps row reads.
        let mismatch = encode_infinite_section(TAG_BITEMPORAL_EPOCH, 0, 3, &[0u8; 16]).unwrap();
        assert_eq!(
            validate_infinite_section_header(TAG_BITEMPORAL_EPOCH, &mismatch[..16], mismatch.len(), Some(3))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            BitemporalEpochSectionView::parse(&mismatch)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );

        let valid2 = encode_infinite_section(TAG_BITEMPORAL_EPOCH, 0, 2, &[0u8; 16]).unwrap();
        assert_eq!(
            validate_infinite_section_header(TAG_BITEMPORAL_EPOCH, &valid2[..16], valid2.len(), Some(3))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        let view2 = BitemporalEpochSectionView::parse(&valid2).unwrap();
        assert!(view2.dense_window_8b(0).is_some());
        assert!(view2.dense_window_8b(1).is_some());
        assert!(view2.dense_window_8b(2).is_none());
    }
}
