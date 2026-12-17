//! Phase 19 (`#153`): Infinite-Context Memory Core & `MTP × Babelea` Dual-Drafter
//! shared wire contracts, decoupled trait boundaries, and `.bpack` section tags `21..=24`.
//!
//! This module establishes the zero-dependency, fixed-layout binary contracts and
//! object-safe traits shared across the v0.6.0 Infinite-Context subsystems:
//! - **Reserved `.bpack` extension tags (`21..=24`)**: [`TAG_SUMMARY_DAG`],
//!   [`TAG_BITEMPORAL_EPOCH`], [`TAG_POLAR_QJL_INDEX`], and [`TAG_SUFFIX_AUTOMATON`],
//!   strictly above existing core and Phase 18 compressed container tags (`1..=20`).
//! - **Bi-temporal interaction epochs**: [`EpochId`], [`EPOCH_OPEN`], [`BiTemporalWindow`]
//!   (`8` bytes LE, half-open `[valid_from, invalid_at)`), [`ActiveEpochFilter`], and
//!   [`AllActiveEpochFilter`].
//! - **Lossless hierarchical summary DAG pointers**: [`SummaryNodeId`] and 32-byte
//!   [`LosslessSpanPtr`] with checked 64-bit `.bsrc` byte range, 32-bit `TokenArena`
//!   range, and pure-Rust FIPS 180-4 SHA-256 8-byte prefix verification.
//! - **3-tier KV-cache prefix-stable frame geometry**: [`EpochFrameLayout`] tracking
//!   contiguous `Frozen`, `EpochWarm`, and `AppendTail` byte and token boundaries with
//!   hard token budget and monotonic transition validation.
//! - **Decoupled Dual-Drafter contracts**: [`MtpShortBranch`] (`1..=4` short-horizon
//!   model MTP lookahead tokens + Q8 log-probability), [`DraftCandidateNode`],
//!   [`DraftProposalSummary`], [`ExternalDraftProposal`], and [`NullDraftProposal`].

use crate::ingest::biba_manifest::TRUST_MASK_VERIFIED_DEFAULT;
use core::fmt;
use core::ops::Range;

// ---------------------------------------------------------------------------
// .bpack Extension Section Tags (21..=24)
// ---------------------------------------------------------------------------

/// Highest `.bpack` section tag allocated prior to Phase 19
/// (`crate::bpack_compress::TAG_COMPRESSED_SECTION_TABLE = 20`).
pub const MAX_LEGACY_BPACK_TAG: u32 = 20;

/// `.bpack` extension section tag (`21`) for the zero-LLM lossless hierarchical summary DAG.
pub const TAG_SUMMARY_DAG: u32 = 21;

/// `.bpack` extension section tag (`22`) for bi-temporal epoch validity windows and inertia scores.
pub const TAG_BITEMPORAL_EPOCH: u32 = 22;

/// `.bpack` extension section tag (`23`) for the 3-bit PolarQuant + 1-bit QJL compressed subspace index.
pub const TAG_POLAR_QJL_INDEX: u32 = 23;

/// `.bpack` extension section tag (`24`) for the `u24` `TokenArena` infinite-context suffix automaton/array.
pub const TAG_SUFFIX_AUTOMATON: u32 = 24;

/// Canonical ordered list of all Phase 19 `.bpack` infinite-context extension tags (`21..=24`).
pub const INFINITE_EXTENSION_TAGS: [u32; 4] = [
    TAG_SUMMARY_DAG,
    TAG_BITEMPORAL_EPOCH,
    TAG_POLAR_QJL_INDEX,
    TAG_SUFFIX_AUTOMATON,
];

/// Returns `true` iff `tag` belongs to the Phase 19 infinite-context `.bpack` extension range (`21..=24`).
#[inline]
pub const fn is_infinite_extension_tag(tag: u32) -> bool {
    tag >= TAG_SUMMARY_DAG && tag <= TAG_SUFFIX_AUTOMATON
}

/// Returns the canonical diagnostic name for a Phase 19 extension tag (`21..=24`), or `None` otherwise.
#[inline]
pub const fn infinite_extension_tag_name(tag: u32) -> Option<&'static str> {
    match tag {
        TAG_SUMMARY_DAG => Some("SUMMARY_DAG"),
        TAG_BITEMPORAL_EPOCH => Some("BITEMPORAL_EPOCH"),
        TAG_POLAR_QJL_INDEX => Some("POLAR_QJL_INDEX"),
        TAG_SUFFIX_AUTOMATON => Some("SUFFIX_AUTOMATON"),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Shared Fail-Closed Validation & Wire Error
// ---------------------------------------------------------------------------

/// Fail-closed validation and wire serialization/deserialization error for [`crate::infinite`] contracts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InfiniteContractError {
    /// Wire slice byte length did not match the fixed record size.
    InvalidWireLength {
        /// Expected exact wire byte length.
        expected: usize,
        /// Actual provided slice length.
        actual: usize,
    },
    /// Reserved alignment/padding wire bytes were non-zero.
    NonZeroReservedBytes {
        /// Byte offset within the fixed wire record where non-zero reserved data was found.
        offset: usize,
    },
    /// Stepping an [`EpochId`] forward would overflow `u32` or collide with [`EPOCH_OPEN`].
    EpochOverflow {
        /// Starting raw epoch value.
        epoch: u32,
        /// Attempted forward step delta.
        delta: u32,
    },
    /// Stepping an [`EpochId`] backward underflowed below `0` or started from [`EPOCH_OPEN`].
    EpochUnderflow {
        /// Starting raw epoch value.
        epoch: u32,
        /// Attempted backward step delta.
        delta: u32,
    },
    /// [`EPOCH_OPEN`] (`u32::MAX`) was supplied where a concrete interaction epoch (`< u32::MAX`) is required.
    InvalidConcreteEpoch {
        /// Rejected raw epoch value.
        epoch: u32,
    },
    /// [`BiTemporalWindow`] had `valid_from > invalid_at`.
    InvertedBiTemporalWindow {
        /// Lower bound epoch (inclusive).
        valid_from: u32,
        /// Upper bound epoch (exclusive).
        invalid_at: u32,
    },
    /// `bsrc_offset + byte_len` overflowed `u64` in [`LosslessSpanPtr`].
    SpanByteRangeOverflow {
        /// Starting `.bsrc` byte offset.
        bsrc_offset: u64,
        /// Span byte length.
        byte_len: u32,
    },
    /// `token_start + token_len` overflowed `u32` in [`LosslessSpanPtr`].
    SpanTokenRangeOverflow {
        /// Starting token index in `TokenArena`.
        token_start: u32,
        /// Span token count.
        token_len: u32,
    },
    /// [`LosslessSpanPtr`] range exceeded the available `.bsrc` byte buffer (or 32-bit `usize` address space).
    SpanOutOfBounds {
        /// Requested `.bsrc` byte offset.
        bsrc_offset: u64,
        /// Requested byte length.
        byte_len: u32,
        /// Actual `.bsrc` buffer byte length.
        source_len: usize,
    },
    /// Standalone slice length passed to [`LosslessSpanPtr::verify_span_bytes`] differed from `byte_len`.
    SpanLengthMismatch {
        /// Expected byte length from [`LosslessSpanPtr::byte_len`].
        expected: usize,
        /// Actual byte slice length supplied.
        actual: usize,
    },
    /// Leading 8 bytes of the FIPS 180-4 SHA-256 digest did not match [`LosslessSpanPtr::sha256_prefix`].
    SpanSha256PrefixMismatch {
        /// Expected 8-byte SHA-256 prefix stored in [`LosslessSpanPtr`].
        expected: [u8; 8],
        /// Actual 8-byte SHA-256 prefix computed over the `.bsrc` slice.
        actual: [u8; 8],
    },
    /// Cumulative byte or token count across [`EpochFrameLayout`] tiers overflowed `u32` or `usize`.
    EpochFrameOverflow {
        /// Name of the overflowing cumulative dimension (`"bytes"` or `"tokens"`).
        field: &'static str,
    },
    /// Cumulative token count across [`EpochFrameLayout`] tiers exceeded `hard_budget`.
    EpochFrameBudgetExceeded {
        /// Computed `frozen_tokens + warm_tokens + tail_tokens`.
        total_tokens: usize,
        /// Maximum allowed token budget (`tau_hard`).
        hard_budget: usize,
    },
    /// Consecutive [`EpochFrameLayout`] snapshots violated 3-tier prefix monotonicity.
    EpochFrameNonMonotonic {
        /// Static description of the violated invariant.
        reason: &'static str,
    },
    /// [`MtpShortBranch::len`] was outside the valid `1..=4` range.
    InvalidMtpBranchLen {
        /// Invalid branch token length (`0` or `> 4`).
        len: u8,
    },
    /// [`MtpShortBranch::tokens`] contained non-zero data in an inactive trailing slot `>= len`.
    NonZeroTrailingMtpSlots {
        /// Active branch token length (`1..=3`).
        len: u8,
        /// 0-based index of the first non-zero trailing slot (`len as usize..4`).
        slot: usize,
    },
    /// A [`DraftCandidateNode`] violated topological parent or 1-based depth invariants.
    InvalidDraftCandidateNode {
        /// 0-based node index within the candidate sequence (`0` for standalone decode).
        index: usize,
        /// Static description of the violated tree invariant.
        reason: &'static str,
    },
    /// Candidate node slice exceeded [`MAX_DRAFT_CANDIDATE_NODES`] (`128`).
    DraftTreeCapacityExceeded {
        /// Supplied candidate node count.
        count: usize,
        /// Maximum supported node count (`128`).
        max: usize,
    },
}

impl fmt::Display for InfiniteContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidWireLength { expected, actual } => write!(
                f,
                "invalid infinite contract wire length: expected {expected} bytes, got {actual}"
            ),
            Self::NonZeroReservedBytes { offset } => write!(
                f,
                "non-zero reserved padding bytes at wire offset {offset}"
            ),
            Self::EpochOverflow { epoch, delta } => write!(
                f,
                "epoch step overflow: epoch {epoch} + delta {delta} reaches or exceeds EPOCH_OPEN"
            ),
            Self::EpochUnderflow { epoch, delta } => write!(
                f,
                "epoch step underflow: epoch {epoch} - delta {delta}"
            ),
            Self::InvalidConcreteEpoch { epoch } => write!(
                f,
                "invalid concrete epoch {epoch}: EPOCH_OPEN (u32::MAX) is reserved as open sentinel"
            ),
            Self::InvertedBiTemporalWindow {
                valid_from,
                invalid_at,
            } => write!(
                f,
                "inverted BiTemporalWindow: valid_from ({valid_from}) > invalid_at ({invalid_at})"
            ),
            Self::SpanByteRangeOverflow {
                bsrc_offset,
                byte_len,
            } => write!(
                f,
                "LosslessSpanPtr byte range overflow: offset {bsrc_offset} + len {byte_len}"
            ),
            Self::SpanTokenRangeOverflow {
                token_start,
                token_len,
            } => write!(
                f,
                "LosslessSpanPtr token range overflow: start {token_start} + len {token_len}"
            ),
            Self::SpanOutOfBounds {
                bsrc_offset,
                byte_len,
                source_len,
            } => write!(
                f,
                "LosslessSpanPtr [{bsrc_offset}..+{byte_len}) out of bounds for .bsrc length {source_len}"
            ),
            Self::SpanLengthMismatch { expected, actual } => write!(
                f,
                "LosslessSpanPtr slice length mismatch: expected {expected} bytes, got {actual}"
            ),
            Self::SpanSha256PrefixMismatch { expected, actual } => write!(
                f,
                "LosslessSpanPtr SHA-256 prefix mismatch: expected {:02x?}, got {:02x?}",
                expected, actual
            ),
            Self::EpochFrameOverflow { field } => {
                write!(f, "EpochFrameLayout cumulative {field} overflow")
            }
            Self::EpochFrameBudgetExceeded {
                total_tokens,
                hard_budget,
            } => write!(
                f,
                "EpochFrameLayout total tokens ({total_tokens}) exceeds hard budget ({hard_budget})"
            ),
            Self::EpochFrameNonMonotonic { reason } => {
                write!(f, "EpochFrameLayout monotonic contiguity violation: {reason}")
            }
            Self::InvalidMtpBranchLen { len } => write!(
                f,
                "invalid MtpShortBranch len {len}: expected 1..=4"
            ),
            Self::NonZeroTrailingMtpSlots { len, slot } => write!(
                f,
                "non-zero trailing MtpShortBranch token slot {slot} for active len {len}"
            ),
            Self::InvalidDraftCandidateNode { index, reason } => write!(
                f,
                "invalid DraftCandidateNode at index {index}: {reason}"
            ),
            Self::DraftTreeCapacityExceeded { count, max } => write!(
                f,
                "draft candidate node count {count} exceeds maximum tree capacity {max}"
            ),
        }
    }
}

impl std::error::Error for InfiniteContractError {}

// ---------------------------------------------------------------------------
// EpochId & BiTemporalWindow & ActiveEpochFilter
// ---------------------------------------------------------------------------

/// Open-ended upper-bound epoch sentinel (`u32::MAX`), indicating a fact remains currently valid.
pub const EPOCH_OPEN: u32 = u32::MAX;

/// Monotonically increasing interaction epoch identifier (`0..EPOCH_OPEN`), with
/// [`EPOCH_OPEN`] (`u32::MAX`) reserved as the open-ended validity horizon sentinel.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EpochId(pub u32);

const _: () = assert!(core::mem::size_of::<EpochId>() == 4);

impl EpochId {
    /// Fixed little-endian wire size in bytes (`4`).
    pub const WIRE_BYTES: usize = 4;

    /// Initial concrete interaction epoch (`0`).
    pub const GENESIS: Self = Self(0);

    /// Sentinel [`EpochId`] wrapping [`EPOCH_OPEN`] (`u32::MAX`).
    pub const OPEN: Self = Self(EPOCH_OPEN);

    /// Wrap a raw `u32` epoch value.
    #[inline]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Return the underlying `u32` representation.
    #[inline]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Returns `true` iff this [`EpochId`] equals [`EPOCH_OPEN`] (`u32::MAX`).
    #[inline]
    pub const fn is_open(self) -> bool {
        self.0 == EPOCH_OPEN
    }

    /// Returns `true` iff this [`EpochId`] is a concrete interaction epoch (`< EPOCH_OPEN`).
    #[inline]
    pub const fn is_concrete(self) -> bool {
        self.0 < EPOCH_OPEN
    }

    /// Advance by `delta` epochs, returning `None` if `self` is [`EPOCH_OPEN`] or the result
    /// would overflow `u32` or reach [`EPOCH_OPEN`].
    #[inline]
    pub const fn checked_add(self, delta: u32) -> Option<Self> {
        if self.is_open() {
            return None;
        }
        match self.0.checked_add(delta) {
            Some(next) if next < EPOCH_OPEN => Some(Self(next)),
            _ => None,
        }
    }

    /// Advance by `1` epoch, returning `None` if `self` is [`EPOCH_OPEN`] or `EPOCH_OPEN - 1`.
    #[inline]
    pub const fn checked_next(self) -> Option<Self> {
        self.checked_add(1)
    }

    /// Step backward by `delta` epochs, returning `None` if `self` is [`EPOCH_OPEN`] or underflows `0`.
    #[inline]
    pub const fn checked_sub(self, delta: u32) -> Option<Self> {
        if self.is_open() {
            return None;
        }
        match self.0.checked_sub(delta) {
            Some(prev) => Some(Self(prev)),
            None => None,
        }
    }

    /// Step backward by `1` epoch, returning `None` at `EpochId(0)` or [`EPOCH_OPEN`].
    #[inline]
    pub const fn checked_prev(self) -> Option<Self> {
        self.checked_sub(1)
    }

    /// Compute concrete epoch delta `self - earlier` when both epochs are concrete (`< EPOCH_OPEN`)
    /// and `self >= earlier`.
    #[inline]
    pub const fn checked_distance_since(self, earlier: Self) -> Option<u32> {
        if self.is_open() || earlier.is_open() {
            return None;
        }
        self.0.checked_sub(earlier.0)
    }

    /// Fallible variant of [`Self::checked_add`] returning [`InfiniteContractError::EpochOverflow`].
    #[inline]
    pub const fn try_add(self, delta: u32) -> Result<Self, InfiniteContractError> {
        match self.checked_add(delta) {
            Some(next) => Ok(next),
            None => Err(InfiniteContractError::EpochOverflow {
                epoch: self.0,
                delta,
            }),
        }
    }

    /// Fallible variant of [`Self::checked_next`] returning [`InfiniteContractError::EpochOverflow`].
    #[inline]
    pub const fn try_next(self) -> Result<Self, InfiniteContractError> {
        self.try_add(1)
    }

    /// Fallible variant of [`Self::checked_sub`] returning [`InfiniteContractError::EpochUnderflow`].
    #[inline]
    pub const fn try_sub(self, delta: u32) -> Result<Self, InfiniteContractError> {
        match self.checked_sub(delta) {
            Some(prev) => Ok(prev),
            None => Err(InfiniteContractError::EpochUnderflow {
                epoch: self.0,
                delta,
            }),
        }
    }

    /// Serialize into 4 little-endian bytes.
    #[inline]
    pub const fn to_le_bytes(self) -> [u8; Self::WIRE_BYTES] {
        self.0.to_le_bytes()
    }

    /// Deserialize from 4 little-endian bytes.
    #[inline]
    pub const fn from_le_bytes(
        bytes: [u8; Self::WIRE_BYTES],
    ) -> Result<Self, InfiniteContractError> {
        Ok(Self(u32::from_le_bytes(bytes)))
    }

    /// Deserialize from a byte slice, failing closed if `bytes.len() != 4`.
    #[inline]
    pub fn from_le_slice(bytes: &[u8]) -> Result<Self, InfiniteContractError> {
        let arr: [u8; Self::WIRE_BYTES] =
            bytes
                .try_into()
                .map_err(|_| InfiniteContractError::InvalidWireLength {
                    expected: Self::WIRE_BYTES,
                    actual: bytes.len(),
                })?;
        Self::from_le_bytes(arr)
    }
}

/// Fixed 8-byte half-open bi-temporal validity window `[valid_from, invalid_at)`.
///
/// An active open-ended fact uses `invalid_at == EPOCH_OPEN` (`u32::MAX`). When invalidated
/// at interaction epoch `e` (e.g. via non-destructive Sigma MUC retraction), `invalid_at`
/// transitions deterministically to `e` without mutating historical snapshots at `< e`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BiTemporalWindow {
    /// Inclusive starting epoch at which the fact became valid.
    pub valid_from: u32,
    /// Exclusive ending epoch at which the fact was superseded/retracted, or [`EPOCH_OPEN`].
    pub invalid_at: u32,
}

const _: () = assert!(core::mem::size_of::<BiTemporalWindow>() == 8);
const _: () = assert!(core::mem::align_of::<BiTemporalWindow>() == 4);

impl Default for BiTemporalWindow {
    #[inline]
    fn default() -> Self {
        Self::open_from(0)
    }
}

impl BiTemporalWindow {
    /// Fixed little-endian wire size in bytes (`8`).
    pub const WIRE_BYTES: usize = 8;

    /// Construct a validated `[valid_from, invalid_at)` window, rejecting inverted intervals
    /// where `valid_from > invalid_at`.
    #[inline]
    pub const fn new(valid_from: u32, invalid_at: u32) -> Result<Self, InfiniteContractError> {
        let win = Self {
            valid_from,
            invalid_at,
        };
        match win.validate() {
            Ok(()) => Ok(win),
            Err(e) => Err(e),
        }
    }

    /// Construct a half-open window `[valid_from, EPOCH_OPEN)` with upper sentinel [`EPOCH_OPEN`].
    ///
    /// Note: if `valid_from == EPOCH_OPEN` (`u32::MAX`), this produces the degenerate empty
    /// interval `[EPOCH_OPEN, EPOCH_OPEN)` (`is_open() == false`, `is_empty() == true`).
    /// Call [`Self::try_open_from`] when `valid_from` must be a concrete epoch (`< EPOCH_OPEN`)
    /// guaranteeing a non-empty open window.
    #[inline]
    pub const fn open_from(valid_from: u32) -> Self {
        Self {
            valid_from,
            invalid_at: EPOCH_OPEN,
        }
    }

    /// Construct a non-empty open-ended window `[valid_from, EPOCH_OPEN)` starting at a
    /// concrete interaction epoch (`valid_from < EPOCH_OPEN`), failing closed with
    /// [`InfiniteContractError::InvalidConcreteEpoch`] if `valid_from == EPOCH_OPEN`.
    #[inline]
    pub const fn try_open_from(valid_from: u32) -> Result<Self, InfiniteContractError> {
        if valid_from == EPOCH_OPEN {
            return Err(InfiniteContractError::InvalidConcreteEpoch { epoch: valid_from });
        }
        Ok(Self {
            valid_from,
            invalid_at: EPOCH_OPEN,
        })
    }

    /// Validate that `valid_from <= invalid_at` (fail-closed against inverted intervals).
    #[inline]
    pub const fn validate(&self) -> Result<(), InfiniteContractError> {
        if self.valid_from > self.invalid_at {
            return Err(InfiniteContractError::InvertedBiTemporalWindow {
                valid_from: self.valid_from,
                invalid_at: self.invalid_at,
            });
        }
        Ok(())
    }

    /// Half-open membership check returning `true` iff `epoch >= valid_from && epoch < invalid_at`.
    #[inline]
    pub const fn is_active_at(&self, epoch: u32) -> bool {
        epoch >= self.valid_from && epoch < self.invalid_at
    }

    /// Returns `true` iff `invalid_at == EPOCH_OPEN` and `valid_from < EPOCH_OPEN`.
    #[inline]
    pub const fn is_open(&self) -> bool {
        self.invalid_at == EPOCH_OPEN && self.valid_from < EPOCH_OPEN
    }

    /// Returns `true` iff the half-open interval covers zero epochs (`valid_from >= invalid_at`).
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.valid_from >= self.invalid_at
    }

    /// Return a non-destructively invalidated copy with `invalid_at = retire_epoch`,
    /// failing closed if `retire_epoch < self.valid_from`.
    #[inline]
    pub const fn invalidate_at(&self, retire_epoch: u32) -> Result<Self, InfiniteContractError> {
        Self::new(self.valid_from, retire_epoch)
    }

    /// Encode into 8 little-endian bytes (`0..4`: `valid_from`, `4..8`: `invalid_at`).
    #[inline]
    pub const fn to_le_bytes(&self) -> [u8; Self::WIRE_BYTES] {
        let vf = self.valid_from.to_le_bytes();
        let ia = self.invalid_at.to_le_bytes();
        [vf[0], vf[1], vf[2], vf[3], ia[0], ia[1], ia[2], ia[3]]
    }

    /// Decode from 8 little-endian bytes, failing closed with
    /// [`InfiniteContractError::InvertedBiTemporalWindow`] if `valid_from > invalid_at`.
    #[inline]
    pub const fn from_le_bytes(
        bytes: [u8; Self::WIRE_BYTES],
    ) -> Result<Self, InfiniteContractError> {
        let valid_from = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let invalid_at = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        Self::new(valid_from, invalid_at)
    }

    /// Decode from a byte slice, failing closed if `bytes.len() != 8` or `valid_from > invalid_at`.
    #[inline]
    pub fn from_le_slice(bytes: &[u8]) -> Result<Self, InfiniteContractError> {
        let arr: [u8; Self::WIRE_BYTES] =
            bytes
                .try_into()
                .map_err(|_| InfiniteContractError::InvalidWireLength {
                    expected: Self::WIRE_BYTES,
                    actual: bytes.len(),
                })?;
        Self::from_le_bytes(arr)
    }
}

/// Decoupled read-time predicate determining whether a `.bpack` fact `dense_id` is active
/// at interaction epoch `at_epoch`.
pub trait ActiveEpochFilter {
    /// Returns `true` iff `dense_id` is active (`valid_from <= at_epoch < invalid_at`) at `at_epoch`.
    fn is_fact_active(&self, dense_id: u32, at_epoch: u32) -> bool;
}

impl<T: ActiveEpochFilter + ?Sized> ActiveEpochFilter for &T {
    #[inline]
    fn is_fact_active(&self, dense_id: u32, at_epoch: u32) -> bool {
        (**self).is_fact_active(dense_id, at_epoch)
    }
}

impl ActiveEpochFilter for [BiTemporalWindow] {
    #[inline]
    fn is_fact_active(&self, dense_id: u32, at_epoch: u32) -> bool {
        let Ok(idx) = usize::try_from(dense_id) else {
            return false;
        };
        self.get(idx).is_some_and(|w| w.is_active_at(at_epoch))
    }
}

impl<const N: usize> ActiveEpochFilter for [BiTemporalWindow; N] {
    #[inline]
    fn is_fact_active(&self, dense_id: u32, at_epoch: u32) -> bool {
        self.as_slice().is_fact_active(dense_id, at_epoch)
    }
}

impl ActiveEpochFilter for Vec<BiTemporalWindow> {
    #[inline]
    fn is_fact_active(&self, dense_id: u32, at_epoch: u32) -> bool {
        self.as_slice().is_fact_active(dense_id, at_epoch)
    }
}

/// Default pass-through [`ActiveEpochFilter`] treating all facts as active (used on legacy
/// `.bpack` shards without [`TAG_BITEMPORAL_EPOCH`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AllActiveEpochFilter;

impl ActiveEpochFilter for AllActiveEpochFilter {
    #[inline]
    fn is_fact_active(&self, _dense_id: u32, _at_epoch: u32) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust FIPS 180-4 SHA-256 Helper (Zero External Crates, WASM32 Safe)
// ---------------------------------------------------------------------------

const SHA256_H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[inline]
fn sha256_compress_block(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    let mut i = 0;
    while i < 16 {
        let base = i * 4;
        w[i] = u32::from_be_bytes([
            block[base],
            block[base + 1],
            block[base + 2],
            block[base + 3],
        ]);
        i += 1;
    }
    while i < 64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
        i += 1;
    }

    let mut a = state[0];
    let mut b = state[1];
    let mut c = state[2];
    let mut d = state[3];
    let mut e = state[4];
    let mut f = state[5];
    let mut g = state[6];
    let mut h = state[7];

    let mut r = 0;
    while r < 64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[r])
            .wrapping_add(w[r]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
        r += 1;
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Compute the 32-byte FIPS 180-4 SHA-256 digest of `data` using zero external crates.
pub fn sha256_digest(data: &[u8]) -> [u8; 32] {
    let mut state = SHA256_H0;
    let mut chunks = data.chunks_exact(64);
    for chunk in &mut chunks {
        let block: &[u8; 64] = chunk.try_into().expect("chunks_exact(64) guarantees 64B");
        sha256_compress_block(&mut state, block);
    }

    let rem = chunks.remainder();
    let mut pad = [0u8; 128];
    pad[..rem.len()].copy_from_slice(rem);
    pad[rem.len()] = 0x80;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    if rem.len() < 56 {
        pad[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block: &[u8; 64] = pad[0..64].try_into().expect("64B first pad block");
        sha256_compress_block(&mut state, block);
    } else {
        pad[120..128].copy_from_slice(&bit_len.to_be_bytes());
        let block0: &[u8; 64] = pad[0..64].try_into().expect("64B first pad block");
        let block1: &[u8; 64] = pad[64..128].try_into().expect("64B second pad block");
        sha256_compress_block(&mut state, block0);
        sha256_compress_block(&mut state, block1);
    }

    let mut out = [0u8; 32];
    let mut idx = 0;
    while idx < 8 {
        let word = state[idx].to_be_bytes();
        let base = idx * 4;
        out[base] = word[0];
        out[base + 1] = word[1];
        out[base + 2] = word[2];
        out[base + 3] = word[3];
        idx += 1;
    }
    out
}

/// Compute the leading 8 bytes (`digest[0..8]`) of the FIPS 180-4 SHA-256 digest of `data`.
#[inline]
pub fn sha256_prefix_8(data: &[u8]) -> [u8; 8] {
    let digest = sha256_digest(data);
    [
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ]
}

// ---------------------------------------------------------------------------
// SummaryNodeId & 32-Byte LosslessSpanPtr
// ---------------------------------------------------------------------------

/// Dense 32-bit node identifier inside [`TAG_SUMMARY_DAG`] (`21`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SummaryNodeId(pub u32);

const _: () = assert!(core::mem::size_of::<SummaryNodeId>() == 4);

impl SummaryNodeId {
    /// Fixed little-endian wire size in bytes (`4`).
    pub const WIRE_BYTES: usize = 4;

    /// Sentinel representing an absent parent or null summary DAG reference (`u32::MAX`).
    pub const NONE: Self = Self(u32::MAX);

    /// Wrap a raw `u32` summary node ordinal.
    #[inline]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Return the underlying `u32` ordinal.
    #[inline]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Returns `true` iff `self == Self::NONE` (`u32::MAX`).
    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == Self::NONE.0
    }

    /// Serialize into 4 little-endian bytes.
    #[inline]
    pub const fn to_le_bytes(self) -> [u8; Self::WIRE_BYTES] {
        self.0.to_le_bytes()
    }

    /// Deserialize from 4 little-endian bytes.
    #[inline]
    pub const fn from_le_bytes(
        bytes: [u8; Self::WIRE_BYTES],
    ) -> Result<Self, InfiniteContractError> {
        Ok(Self(u32::from_le_bytes(bytes)))
    }

    /// Deserialize from a byte slice, failing closed if `bytes.len() != 4`.
    #[inline]
    pub fn from_le_slice(bytes: &[u8]) -> Result<Self, InfiniteContractError> {
        let arr: [u8; Self::WIRE_BYTES] =
            bytes
                .try_into()
                .map_err(|_| InfiniteContractError::InvalidWireLength {
                    expected: Self::WIRE_BYTES,
                    actual: bytes.len(),
                })?;
        Self::from_le_bytes(arr)
    }
}

/// Fixed 32-byte lossless source pointer anchoring a [`TAG_SUMMARY_DAG`] node back to its
/// immutable `.bsrc` byte span, `TAG_TOKEN_ARENA` token span, and 8-byte SHA-256 commitment.
///
/// ### 32-Byte Little-Endian Wire Layout
/// - `0..8`: `bsrc_offset: u64`
/// - `8..12`: `byte_len: u32`
/// - `12..16`: `token_start: u32`
/// - `16..20`: `token_len: u32`
/// - `20..28`: `sha256_prefix: [u8; 8]` (`SHA-256(bsrc[bsrc_offset..+byte_len])[0..8]`)
/// - `28..32`: reserved zero padding (`[0u8; 4]`, enforced zero on decode)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LosslessSpanPtr {
    /// 64-bit byte start offset in the `.bsrc` verbatim source store.
    pub bsrc_offset: u64,
    /// Byte length of the lossless `.bsrc` slice.
    pub byte_len: u32,
    /// 0-based start token offset in `TAG_TOKEN_ARENA`.
    pub token_start: u32,
    /// Number of tokens in `TAG_TOKEN_ARENA`.
    pub token_len: u32,
    /// First 8 bytes of the FIPS 180-4 SHA-256 digest of the `.bsrc` byte slice.
    pub sha256_prefix: [u8; 8],
}

const _: () = assert!(core::mem::size_of::<LosslessSpanPtr>() == 32);
const _: () = assert!(core::mem::align_of::<LosslessSpanPtr>() == 8);

impl LosslessSpanPtr {
    /// Fixed wire size in bytes (`32`).
    pub const WIRE_BYTES: usize = 32;

    /// Construct a validated [`LosslessSpanPtr`], checking that `bsrc_offset + byte_len` does
    /// not overflow `u64` and `token_start + token_len` does not overflow `u32`.
    #[inline]
    pub const fn new(
        bsrc_offset: u64,
        byte_len: u32,
        token_start: u32,
        token_len: u32,
        sha256_prefix: [u8; 8],
    ) -> Result<Self, InfiniteContractError> {
        let ptr = Self {
            bsrc_offset,
            byte_len,
            token_start,
            token_len,
            sha256_prefix,
        };
        match ptr.validate() {
            Ok(()) => Ok(ptr),
            Err(e) => Err(e),
        }
    }

    /// Build a [`LosslessSpanPtr`] directly from a `.bsrc` buffer slice, computing the 8-byte
    /// FIPS 180-4 SHA-256 prefix commitment and validating all byte and token bounds.
    pub fn from_bsrc_slice(
        bsrc_bytes: &[u8],
        bsrc_offset: u64,
        byte_len: u32,
        token_start: u32,
        token_len: u32,
    ) -> Result<Self, InfiniteContractError> {
        let byte_end = bsrc_offset.checked_add(byte_len as u64).ok_or(
            InfiniteContractError::SpanByteRangeOverflow {
                bsrc_offset,
                byte_len,
            },
        )?;
        let _token_end = token_start.checked_add(token_len).ok_or(
            InfiniteContractError::SpanTokenRangeOverflow {
                token_start,
                token_len,
            },
        )?;
        let start_usize =
            usize::try_from(bsrc_offset).map_err(|_| InfiniteContractError::SpanOutOfBounds {
                bsrc_offset,
                byte_len,
                source_len: bsrc_bytes.len(),
            })?;
        let end_usize =
            usize::try_from(byte_end).map_err(|_| InfiniteContractError::SpanOutOfBounds {
                bsrc_offset,
                byte_len,
                source_len: bsrc_bytes.len(),
            })?;
        let slice = bsrc_bytes.get(start_usize..end_usize).ok_or(
            InfiniteContractError::SpanOutOfBounds {
                bsrc_offset,
                byte_len,
                source_len: bsrc_bytes.len(),
            },
        )?;
        Ok(Self {
            bsrc_offset,
            byte_len,
            token_start,
            token_len,
            sha256_prefix: sha256_prefix_8(slice),
        })
    }

    /// Checked exclusive `.bsrc` byte end (`bsrc_offset + byte_len as u64`).
    #[inline]
    pub const fn checked_byte_end(&self) -> Result<u64, InfiniteContractError> {
        match self.bsrc_offset.checked_add(self.byte_len as u64) {
            Some(end) => Ok(end),
            None => Err(InfiniteContractError::SpanByteRangeOverflow {
                bsrc_offset: self.bsrc_offset,
                byte_len: self.byte_len,
            }),
        }
    }

    /// Checked exclusive `TokenArena` end (`token_start + token_len`).
    #[inline]
    pub const fn checked_token_end(&self) -> Result<u32, InfiniteContractError> {
        match self.token_start.checked_add(self.token_len) {
            Some(end) => Ok(end),
            None => Err(InfiniteContractError::SpanTokenRangeOverflow {
                token_start: self.token_start,
                token_len: self.token_len,
            }),
        }
    }

    /// Validate both `.bsrc` byte range and `TokenArena` token range against integer overflow.
    #[inline]
    pub const fn validate(&self) -> Result<(), InfiniteContractError> {
        if self.bsrc_offset.checked_add(self.byte_len as u64).is_none() {
            return Err(InfiniteContractError::SpanByteRangeOverflow {
                bsrc_offset: self.bsrc_offset,
                byte_len: self.byte_len,
            });
        }
        if self.token_start.checked_add(self.token_len).is_none() {
            return Err(InfiniteContractError::SpanTokenRangeOverflow {
                token_start: self.token_start,
                token_len: self.token_len,
            });
        }
        Ok(())
    }

    /// Encode into the canonical 32-byte little-endian wire layout (with 4 zeroed reserved bytes at `28..32`).
    #[inline]
    pub const fn encode_32(&self) -> [u8; Self::WIRE_BYTES] {
        let off = self.bsrc_offset.to_le_bytes();
        let bl = self.byte_len.to_le_bytes();
        let ts = self.token_start.to_le_bytes();
        let tl = self.token_len.to_le_bytes();
        let p = self.sha256_prefix;
        [
            off[0], off[1], off[2], off[3], off[4], off[5], off[6], off[7], bl[0], bl[1], bl[2],
            bl[3], ts[0], ts[1], ts[2], ts[3], tl[0], tl[1], tl[2], tl[3], p[0], p[1], p[2], p[3],
            p[4], p[5], p[6], p[7], 0, 0, 0, 0,
        ]
    }

    /// Decode from the canonical 32-byte little-endian wire layout, failing closed on non-zero
    /// reserved padding (`28..32`), `bsrc_offset + byte_len` `u64` overflow, or
    /// `token_start + token_len` `u32` overflow.
    #[inline]
    pub const fn decode_32(bytes: [u8; Self::WIRE_BYTES]) -> Result<Self, InfiniteContractError> {
        if bytes[28] != 0 || bytes[29] != 0 || bytes[30] != 0 || bytes[31] != 0 {
            return Err(InfiniteContractError::NonZeroReservedBytes { offset: 28 });
        }
        let bsrc_offset = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let byte_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let token_start = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let token_len = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let sha256_prefix = [
            bytes[20], bytes[21], bytes[22], bytes[23], bytes[24], bytes[25], bytes[26], bytes[27],
        ];
        Self::new(bsrc_offset, byte_len, token_start, token_len, sha256_prefix)
    }

    /// Alias for [`Self::encode_32`] matching the uniform `to_le_bytes` contract.
    #[inline]
    pub const fn to_le_bytes(&self) -> [u8; Self::WIRE_BYTES] {
        self.encode_32()
    }

    /// Alias for [`Self::decode_32`] matching the uniform `from_le_bytes` contract.
    #[inline]
    pub const fn from_le_bytes(
        bytes: [u8; Self::WIRE_BYTES],
    ) -> Result<Self, InfiniteContractError> {
        Self::decode_32(bytes)
    }

    /// Decode from an arbitrary byte slice, failing closed if `bytes.len() != 32`.
    #[inline]
    pub fn from_le_slice(bytes: &[u8]) -> Result<Self, InfiniteContractError> {
        let arr: [u8; Self::WIRE_BYTES] =
            bytes
                .try_into()
                .map_err(|_| InfiniteContractError::InvalidWireLength {
                    expected: Self::WIRE_BYTES,
                    actual: bytes.len(),
                })?;
        Self::decode_32(arr)
    }

    /// Verify a pre-extracted span byte slice against `byte_len` and `sha256_prefix`.
    pub fn verify_span_bytes(&self, span_bytes: &[u8]) -> Result<(), InfiniteContractError> {
        self.validate()?;
        let expected_len = usize::try_from(self.byte_len).map_err(|_| {
            InfiniteContractError::SpanLengthMismatch {
                expected: usize::MAX,
                actual: span_bytes.len(),
            }
        })?;
        if span_bytes.len() != expected_len {
            return Err(InfiniteContractError::SpanLengthMismatch {
                expected: expected_len,
                actual: span_bytes.len(),
            });
        }
        let actual = sha256_prefix_8(span_bytes);
        if actual != self.sha256_prefix {
            return Err(InfiniteContractError::SpanSha256PrefixMismatch {
                expected: self.sha256_prefix,
                actual,
            });
        }
        Ok(())
    }

    /// Bounds-check, slice, and verify [`Self::sha256_prefix`] against a full `.bsrc` byte buffer,
    /// returning the verified immutable subslice on match or failing closed on out-of-bounds/tampering.
    pub fn verify_in_bsrc<'a>(
        &self,
        bsrc_bytes: &'a [u8],
    ) -> Result<&'a [u8], InfiniteContractError> {
        let byte_end = self.checked_byte_end()?;
        let _token_end = self.checked_token_end()?;
        let start_usize = usize::try_from(self.bsrc_offset).map_err(|_| {
            InfiniteContractError::SpanOutOfBounds {
                bsrc_offset: self.bsrc_offset,
                byte_len: self.byte_len,
                source_len: bsrc_bytes.len(),
            }
        })?;
        let end_usize =
            usize::try_from(byte_end).map_err(|_| InfiniteContractError::SpanOutOfBounds {
                bsrc_offset: self.bsrc_offset,
                byte_len: self.byte_len,
                source_len: bsrc_bytes.len(),
            })?;
        let slice = bsrc_bytes.get(start_usize..end_usize).ok_or(
            InfiniteContractError::SpanOutOfBounds {
                bsrc_offset: self.bsrc_offset,
                byte_len: self.byte_len,
                source_len: bsrc_bytes.len(),
            },
        )?;
        let actual = sha256_prefix_8(slice);
        if actual != self.sha256_prefix {
            return Err(InfiniteContractError::SpanSha256PrefixMismatch {
                expected: self.sha256_prefix,
                actual,
            });
        }
        Ok(slice)
    }
}

// ---------------------------------------------------------------------------
// EpochFrameLayout (3-Tier KV-Cache Prefix-Stable Frame Geometry)
// ---------------------------------------------------------------------------

/// Contiguous half-open `(frozen, epoch_warm, append_tail)` ranges inside a packed frame.
pub type TierRanges = (Range<usize>, Range<usize>, Range<usize>);

/// Fixed 28-byte geometry descriptor for the 3-tier KV-cache prefix-stable frame:
/// `Frozen` (`[0..frozen)`), `EpochWarm` (`[frozen..frozen+warm)`), and
/// `AppendTail` (`[frozen+warm..frozen+warm+tail)`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct EpochFrameLayout {
    /// Immutable Tier-1 (`Frozen`) byte length (invariant across all turns and epochs).
    pub frozen_bytes: u32,
    /// Epoch-pinned Tier-2 (`EpochWarm`) byte length (invariant within a single `epoch`).
    pub warm_bytes: u32,
    /// Append-only Tier-3 (`AppendTail`) byte length accumulated within the current `epoch`.
    pub tail_bytes: u32,
    /// Immutable Tier-1 (`Frozen`) token count.
    pub frozen_tokens: u32,
    /// Epoch-pinned Tier-2 (`EpochWarm`) token count.
    pub warm_tokens: u32,
    /// Append-only Tier-3 (`AppendTail`) token count.
    pub tail_tokens: u32,
    /// Concrete interaction epoch ordinal (`< EPOCH_OPEN`).
    pub epoch: u32,
}

const _: () = assert!(core::mem::size_of::<EpochFrameLayout>() == 28);
const _: () = assert!(core::mem::align_of::<EpochFrameLayout>() == 4);

impl EpochFrameLayout {
    /// Fixed little-endian wire size in bytes (`28`).
    pub const WIRE_BYTES: usize = 28;

    /// Construct and validate a 3-tier [`EpochFrameLayout`].
    #[inline]
    pub fn new(
        frozen_bytes: u32,
        warm_bytes: u32,
        tail_bytes: u32,
        frozen_tokens: u32,
        warm_tokens: u32,
        tail_tokens: u32,
        epoch: u32,
    ) -> Result<Self, InfiniteContractError> {
        let layout = Self {
            frozen_bytes,
            warm_bytes,
            tail_bytes,
            frozen_tokens,
            warm_tokens,
            tail_tokens,
            epoch,
        };
        layout.validate()?;
        Ok(layout)
    }

    #[inline]
    fn checked_sum2_u32_to_usize(
        a: u32,
        b: u32,
        field: &'static str,
    ) -> Result<usize, InfiniteContractError> {
        let sum_u64 = (a as u64) + (b as u64);
        let sum_u32 = u32::try_from(sum_u64)
            .map_err(|_| InfiniteContractError::EpochFrameOverflow { field })?;
        usize::try_from(sum_u32).map_err(|_| InfiniteContractError::EpochFrameOverflow { field })
    }

    #[inline]
    fn checked_sum3_u32_to_usize(
        a: u32,
        b: u32,
        c: u32,
        field: &'static str,
    ) -> Result<usize, InfiniteContractError> {
        let sum_u64 = (a as u64) + (b as u64) + (c as u64);
        let sum_u32 = u32::try_from(sum_u64)
            .map_err(|_| InfiniteContractError::EpochFrameOverflow { field })?;
        usize::try_from(sum_u32).map_err(|_| InfiniteContractError::EpochFrameOverflow { field })
    }

    /// Checked cumulative byte length (`frozen_bytes + warm_bytes + tail_bytes`),
    /// widened via `u64` and bounds-checked into both `u32` and target `usize` (`wasm32`-safe).
    #[inline]
    pub fn total_bytes(&self) -> Result<usize, InfiniteContractError> {
        Self::checked_sum3_u32_to_usize(
            self.frozen_bytes,
            self.warm_bytes,
            self.tail_bytes,
            "bytes",
        )
    }

    /// Checked cumulative token count (`frozen_tokens + warm_tokens + tail_tokens`),
    /// widened via `u64` and bounds-checked into both `u32` and target `usize` (`wasm32`-safe).
    #[inline]
    pub fn total_tokens(&self) -> Result<usize, InfiniteContractError> {
        Self::checked_sum3_u32_to_usize(
            self.frozen_tokens,
            self.warm_tokens,
            self.tail_tokens,
            "tokens",
        )
    }

    /// Checked byte length of the epoch-pinned prefix (`frozen_bytes + warm_bytes`),
    /// widened via `u64` and bounds-checked into both `u32` and target `usize` (`wasm32`-safe).
    #[inline]
    pub fn prefix_stable_bytes(&self) -> Result<usize, InfiniteContractError> {
        Self::checked_sum2_u32_to_usize(self.frozen_bytes, self.warm_bytes, "bytes")
    }

    /// Checked token count of the epoch-pinned prefix (`frozen_tokens + warm_tokens`),
    /// widened via `u64` and bounds-checked into both `u32` and target `usize` (`wasm32`-safe).
    #[inline]
    pub fn prefix_stable_tokens(&self) -> Result<usize, InfiniteContractError> {
        Self::checked_sum2_u32_to_usize(self.frozen_tokens, self.warm_tokens, "tokens")
    }

    /// Return the contiguous, monotonically ordered half-open byte ranges
    /// `(frozen_range, warm_range, tail_range)` within the serialized frame buffer.
    pub fn tier_byte_ranges(&self) -> Result<TierRanges, InfiniteContractError> {
        let frozen_end = usize::try_from(self.frozen_bytes)
            .map_err(|_| InfiniteContractError::EpochFrameOverflow { field: "bytes" })?;
        let warm_end = self.prefix_stable_bytes()?;
        let tail_end = self.total_bytes()?;
        Ok((0..frozen_end, frozen_end..warm_end, warm_end..tail_end))
    }

    /// Return the contiguous, monotonically ordered half-open token ranges
    /// `(frozen_range, warm_range, tail_range)` within the packed token stream.
    pub fn tier_token_ranges(&self) -> Result<TierRanges, InfiniteContractError> {
        let frozen_end = usize::try_from(self.frozen_tokens)
            .map_err(|_| InfiniteContractError::EpochFrameOverflow { field: "tokens" })?;
        let warm_end = self.prefix_stable_tokens()?;
        let tail_end = self.total_tokens()?;
        Ok((0..frozen_end, frozen_end..warm_end, warm_end..tail_end))
    }

    /// Validate concrete epoch (`epoch < EPOCH_OPEN`) and non-overflowing contiguous byte/token boundaries.
    #[inline]
    pub fn validate(&self) -> Result<(), InfiniteContractError> {
        if self.epoch == EPOCH_OPEN {
            return Err(InfiniteContractError::InvalidConcreteEpoch { epoch: self.epoch });
        }
        let _ = self.total_bytes()?;
        let _ = self.total_tokens()?;
        Ok(())
    }

    /// Validate contiguous 3-tier frame geometry and enforce `total_tokens <= hard_budget`.
    #[inline]
    pub fn validate_within_budget(&self, hard_budget: usize) -> Result<(), InfiniteContractError> {
        self.validate()?;
        let total_tokens = self.total_tokens()?;
        if total_tokens > hard_budget {
            return Err(InfiniteContractError::EpochFrameBudgetExceeded {
                total_tokens,
                hard_budget,
            });
        }
        Ok(())
    }

    /// Verify 3-tier prefix-monotonic invariants from `self` (turn $t$) to `next` (turn $t + 1$):
    /// - `Frozen` byte and token counts never mutate across the session.
    /// - `next.epoch >= self.epoch`.
    /// - Within the same epoch (`next.epoch == self.epoch`), `EpochWarm` byte and token counts
    ///   remain identical and `AppendTail` only grows monotonically (`next.tail >= self.tail`).
    pub fn validate_monotonic_transition(&self, next: &Self) -> Result<(), InfiniteContractError> {
        self.validate()?;
        next.validate()?;
        if next.frozen_bytes != self.frozen_bytes || next.frozen_tokens != self.frozen_tokens {
            return Err(InfiniteContractError::EpochFrameNonMonotonic {
                reason: "Frozen tier bytes/tokens mutated across turns",
            });
        }
        if next.epoch < self.epoch {
            return Err(InfiniteContractError::EpochFrameNonMonotonic {
                reason: "epoch regressed backward",
            });
        }
        if next.epoch == self.epoch {
            if next.warm_bytes != self.warm_bytes || next.warm_tokens != self.warm_tokens {
                return Err(InfiniteContractError::EpochFrameNonMonotonic {
                    reason: "EpochWarm tier bytes/tokens mutated within the same epoch",
                });
            }
            if next.tail_bytes < self.tail_bytes || next.tail_tokens < self.tail_tokens {
                return Err(InfiniteContractError::EpochFrameNonMonotonic {
                    reason: "AppendTail tier shrank within the same epoch",
                });
            }
        }
        Ok(())
    }

    /// Serialize into 28 little-endian bytes (`7 * u32`).
    #[inline]
    pub const fn to_le_bytes(&self) -> [u8; Self::WIRE_BYTES] {
        let fb = self.frozen_bytes.to_le_bytes();
        let wb = self.warm_bytes.to_le_bytes();
        let tb = self.tail_bytes.to_le_bytes();
        let ft = self.frozen_tokens.to_le_bytes();
        let wt = self.warm_tokens.to_le_bytes();
        let tt = self.tail_tokens.to_le_bytes();
        let ep = self.epoch.to_le_bytes();
        [
            fb[0], fb[1], fb[2], fb[3], wb[0], wb[1], wb[2], wb[3], tb[0], tb[1], tb[2], tb[3],
            ft[0], ft[1], ft[2], ft[3], wt[0], wt[1], wt[2], wt[3], tt[0], tt[1], tt[2], tt[3],
            ep[0], ep[1], ep[2], ep[3],
        ]
    }

    /// Deserialize from 28 little-endian bytes, failing closed on concrete-epoch or sum overflow violations.
    #[inline]
    pub fn from_le_bytes(bytes: [u8; Self::WIRE_BYTES]) -> Result<Self, InfiniteContractError> {
        let frozen_bytes = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let warm_bytes = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let tail_bytes = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let frozen_tokens = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let warm_tokens = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let tail_tokens = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        let epoch = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        Self::new(
            frozen_bytes,
            warm_bytes,
            tail_bytes,
            frozen_tokens,
            warm_tokens,
            tail_tokens,
            epoch,
        )
    }

    /// Deserialize from a byte slice, failing closed if `bytes.len() != 28` or validation fails.
    #[inline]
    pub fn from_le_slice(bytes: &[u8]) -> Result<Self, InfiniteContractError> {
        let arr: [u8; Self::WIRE_BYTES] =
            bytes
                .try_into()
                .map_err(|_| InfiniteContractError::InvalidWireLength {
                    expected: Self::WIRE_BYTES,
                    actual: bytes.len(),
                })?;
        Self::from_le_bytes(arr)
    }
}

// ---------------------------------------------------------------------------
// MtpShortBranch, DraftCandidateNode & ExternalDraftProposal
// ---------------------------------------------------------------------------

/// Maximum token lookahead depth carried by a single [`MtpShortBranch`] (`4`).
pub const MAX_MTP_BRANCH_TOKENS: usize = 4;

/// Maximum candidate tree capacity (`128` nodes, matching 128-bit causal tree-attention masks).
pub const MAX_DRAFT_CANDIDATE_NODES: usize = 128;

/// Short-horizon (`1..=4` tokens) lookahead branch emitted by model-internal Multi-Token
/// Prediction (MTP) heads with a signed Q8 fixed-point cumulative log-probability.
///
/// ### 20-Byte Little-Endian Wire & `#[repr(C)]` Layout (Zero Implicit Padding)
/// - `0..16`: `tokens: [u32; 4]` (4 × `u32` LE; inactive slots `len as usize..4` MUST be `0`)
/// - `16`: `len: u8` (`1..=4`)
/// - `17`: `reserved: u8` (`0u8`, explicit zero-initialized C-ABI padding enforced zero)
/// - `18..20`: `logprob_q8: i16` (LE)
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MtpShortBranch {
    /// Fixed 4-slot token buffer; active predictions occupy `tokens[..len as usize]`,
    /// and trailing inactive slots `tokens[len as usize..4]` MUST be `0`.
    pub tokens: [u32; 4],
    /// Number of valid lookahead tokens in [`Self::tokens`] (`1..=4`).
    pub len: u8,
    /// Explicit zero-initialized C-ABI alignment byte at offset `17` (MUST be `0`).
    pub reserved: u8,
    /// Signed Q8 (`1/256`-scaled) cumulative log-probability of the short branch.
    pub logprob_q8: i16,
}

const _: () = assert!(core::mem::size_of::<MtpShortBranch>() == 20);
const _: () = assert!(core::mem::align_of::<MtpShortBranch>() == 4);
const _: () = assert!(
    core::mem::size_of::<[u32; 4]>()
        + core::mem::size_of::<u8>()
        + core::mem::size_of::<u8>()
        + core::mem::size_of::<i16>()
        == core::mem::size_of::<MtpShortBranch>()
);

impl MtpShortBranch {
    /// Fixed little-endian wire size in bytes (`20`).
    pub const WIRE_BYTES: usize = 20;

    /// Construct a validated [`MtpShortBranch`] from `1..=4` lookahead tokens and `logprob_q8`,
    /// zeroing [`Self::reserved`] and all unused trailing token slots.
    pub fn new(branch_tokens: &[u32], logprob_q8: i16) -> Result<Self, InfiniteContractError> {
        if branch_tokens.is_empty() || branch_tokens.len() > MAX_MTP_BRANCH_TOKENS {
            let bad_len = u8::try_from(branch_tokens.len()).unwrap_or(u8::MAX);
            return Err(InfiniteContractError::InvalidMtpBranchLen { len: bad_len });
        }
        let mut tokens = [0u32; MAX_MTP_BRANCH_TOKENS];
        tokens[..branch_tokens.len()].copy_from_slice(branch_tokens);
        Ok(Self {
            tokens,
            len: branch_tokens.len() as u8,
            reserved: 0,
            logprob_q8,
        })
    }

    /// Fail-closed check ensuring `self.reserved == 0`, `1 <= self.len <= 4`, and all
    /// trailing unused token slots `tokens[self.len as usize..4]` are canonically `0`.
    #[inline]
    pub const fn validate(&self) -> Result<(), InfiniteContractError> {
        if self.reserved != 0 {
            return Err(InfiniteContractError::NonZeroReservedBytes { offset: 17 });
        }
        if self.len < 1 || (self.len as usize) > MAX_MTP_BRANCH_TOKENS {
            return Err(InfiniteContractError::InvalidMtpBranchLen { len: self.len });
        }
        let mut slot = self.len as usize;
        while slot < MAX_MTP_BRANCH_TOKENS {
            if self.tokens[slot] != 0 {
                return Err(InfiniteContractError::NonZeroTrailingMtpSlots {
                    len: self.len,
                    slot,
                });
            }
            slot += 1;
        }
        Ok(())
    }

    /// Return the active token slice `&self.tokens[..self.len]`, failing closed if canonical invariants fail.
    #[inline]
    pub fn active_tokens(&self) -> Result<&[u32], InfiniteContractError> {
        self.validate()?;
        Ok(&self.tokens[..self.len as usize])
    }

    /// Serialize into 20 canonical little-endian bytes (`tokens[0..4]` with inactive slots
    /// `>= len` zeroed, `len`, `0u8` reserved byte, `logprob_q8`).
    #[inline]
    pub const fn to_le_bytes(&self) -> [u8; Self::WIRE_BYTES] {
        let active = if (self.len as usize) <= MAX_MTP_BRANCH_TOKENS {
            self.len as usize
        } else {
            0
        };
        let t0 = (if active > 0 { self.tokens[0] } else { 0 }).to_le_bytes();
        let t1 = (if active > 1 { self.tokens[1] } else { 0 }).to_le_bytes();
        let t2 = (if active > 2 { self.tokens[2] } else { 0 }).to_le_bytes();
        let t3 = (if active > 3 { self.tokens[3] } else { 0 }).to_le_bytes();
        let lp = self.logprob_q8.to_le_bytes();
        [
            t0[0], t0[1], t0[2], t0[3], t1[0], t1[1], t1[2], t1[3], t2[0], t2[1], t2[2], t2[3],
            t3[0], t3[1], t3[2], t3[3], self.len, 0, lp[0], lp[1],
        ]
    }

    /// Deserialize from 20 little-endian bytes, rejecting non-zero reserved byte `17`,
    /// `len` outside `1..=4`, or non-zero trailing unused token slots `tokens[len..4]`.
    #[inline]
    pub const fn from_le_bytes(
        bytes: [u8; Self::WIRE_BYTES],
    ) -> Result<Self, InfiniteContractError> {
        let tokens = [
            u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
        ];
        let len = bytes[16];
        let reserved = bytes[17];
        let logprob_q8 = i16::from_le_bytes([bytes[18], bytes[19]]);
        let branch = Self {
            tokens,
            len,
            reserved,
            logprob_q8,
        };
        match branch.validate() {
            Ok(()) => Ok(branch),
            Err(e) => Err(e),
        }
    }

    /// Deserialize from a byte slice, failing closed if `bytes.len() != 20` or canonical validation fails.
    #[inline]
    pub fn from_le_slice(bytes: &[u8]) -> Result<Self, InfiniteContractError> {
        let arr: [u8; Self::WIRE_BYTES] =
            bytes
                .try_into()
                .map_err(|_| InfiniteContractError::InvalidWireLength {
                    expected: Self::WIRE_BYTES,
                    actual: bytes.len(),
                })?;
        Self::from_le_bytes(arr)
    }
}

/// Topologically ordered candidate node emitted by an [`ExternalDraftProposal`] engine
/// (compatible with `ContinuationDraftTree` and Dual-Drafter tree grafting).
///
/// ### 12-Byte Little-Endian Wire & `#[repr(C)]` Layout (Zero Implicit Padding)
/// - `0..4`: `token: u32` (LE)
/// - `4..6`: `parent: i16` (LE; `-1` for depth-1 root children)
/// - `6`: `depth: u8` (`>= 1`)
/// - `7`: `reserved0: u8` (`0u8`, explicit zero-initialized C-ABI padding)
/// - `8..10`: `score_q8: u16` (LE)
/// - `10..12`: `reserved1: [u8; 2]` (`[0u8; 2]`, explicit zero-initialized C-ABI padding)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DraftCandidateNode {
    /// Candidate BPE or modality-prefixed 24-bit token ID.
    pub token: u32,
    /// Parent index in the candidate slice, or `-1` for depth-1 children of the generation cursor.
    pub parent: i16,
    /// 1-based continuation depth (`depth == 1` iff `parent == -1`).
    pub depth: u8,
    /// Explicit zero-initialized C-ABI alignment byte at offset `7` (MUST be `0`).
    pub reserved0: u8,
    /// Unsigned Q8 (`1/256`-scaled) empirical confidence / expected acceptance score.
    pub score_q8: u16,
    /// Explicit zero-initialized C-ABI trailing alignment bytes at offsets `10..12` (MUST be `[0; 2]`).
    pub reserved1: [u8; 2],
}

const _: () = assert!(core::mem::size_of::<DraftCandidateNode>() == 12);
const _: () = assert!(core::mem::align_of::<DraftCandidateNode>() == 4);
const _: () = assert!(
    core::mem::size_of::<u32>()
        + core::mem::size_of::<i16>()
        + core::mem::size_of::<u8>()
        + core::mem::size_of::<u8>()
        + core::mem::size_of::<u16>()
        + core::mem::size_of::<[u8; 2]>()
        == core::mem::size_of::<DraftCandidateNode>()
);

impl DraftCandidateNode {
    /// Fixed little-endian wire size in bytes (`12`).
    pub const WIRE_BYTES: usize = 12;

    /// Construct a validated standalone [`DraftCandidateNode`] with zeroed `reserved0` and `reserved1`.
    #[inline]
    pub const fn new(
        token: u32,
        parent: i16,
        depth: u8,
        score_q8: u16,
    ) -> Result<Self, InfiniteContractError> {
        let node = Self {
            token,
            parent,
            depth,
            reserved0: 0,
            score_q8,
            reserved1: [0; 2],
        };
        match node.validate_standalone(0) {
            Ok(()) => Ok(node),
            Err(e) => Err(e),
        }
    }

    /// Validate per-node local invariants (`reserved0 == 0`, `reserved1 == [0; 2]`,
    /// `parent >= -1`, `depth >= 1`, and root/depth consistency).
    #[inline]
    pub const fn validate_standalone(&self, index: usize) -> Result<(), InfiniteContractError> {
        if self.reserved0 != 0 {
            return Err(InfiniteContractError::NonZeroReservedBytes { offset: 7 });
        }
        if self.reserved1[0] != 0 || self.reserved1[1] != 0 {
            return Err(InfiniteContractError::NonZeroReservedBytes { offset: 10 });
        }
        if self.parent < -1 {
            return Err(InfiniteContractError::InvalidDraftCandidateNode {
                index,
                reason: "parent index must be >= -1",
            });
        }
        if self.depth == 0 {
            return Err(InfiniteContractError::InvalidDraftCandidateNode {
                index,
                reason: "depth must be >= 1",
            });
        }
        if self.parent == -1 && self.depth != 1 {
            return Err(InfiniteContractError::InvalidDraftCandidateNode {
                index,
                reason: "root child (parent == -1) must have depth == 1",
            });
        }
        if self.parent >= 0 && self.depth < 2 {
            return Err(InfiniteContractError::InvalidDraftCandidateNode {
                index,
                reason: "non-root node (parent >= 0) must have depth >= 2",
            });
        }
        Ok(())
    }

    /// Serialize into 12 canonical little-endian bytes (with zeroed reserved bytes at `7` and `10..12`).
    #[inline]
    pub const fn to_le_bytes(&self) -> [u8; Self::WIRE_BYTES] {
        let tok = self.token.to_le_bytes();
        let par = self.parent.to_le_bytes();
        let sc = self.score_q8.to_le_bytes();
        [
            tok[0], tok[1], tok[2], tok[3], par[0], par[1], self.depth, 0, sc[0], sc[1], 0, 0,
        ]
    }

    /// Deserialize from 12 little-endian bytes, failing closed on non-zero reserved padding
    /// or invalid standalone `parent` / `depth` values.
    #[inline]
    pub const fn from_le_bytes(
        bytes: [u8; Self::WIRE_BYTES],
    ) -> Result<Self, InfiniteContractError> {
        let node = Self {
            token: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            parent: i16::from_le_bytes([bytes[4], bytes[5]]),
            depth: bytes[6],
            reserved0: bytes[7],
            score_q8: u16::from_le_bytes([bytes[8], bytes[9]]),
            reserved1: [bytes[10], bytes[11]],
        };
        match node.validate_standalone(0) {
            Ok(()) => Ok(node),
            Err(e) => Err(e),
        }
    }

    /// Deserialize from a byte slice, failing closed if `bytes.len() != 12` or invariants fail.
    #[inline]
    pub fn from_le_slice(bytes: &[u8]) -> Result<Self, InfiniteContractError> {
        let arr: [u8; Self::WIRE_BYTES] =
            bytes
                .try_into()
                .map_err(|_| InfiniteContractError::InvalidWireLength {
                    expected: Self::WIRE_BYTES,
                    actual: bytes.len(),
                })?;
        Self::from_le_bytes(arr)
    }
}

/// Validate a complete slice of [`DraftCandidateNode`]s for topological acyclicity
/// (`-1 <= parent < idx`), exact parent-child depth continuity (`depth == parent.depth + 1`),
/// unique sibling `(parent, token)` edges, zeroed reserved padding, and capacity (`<= 128`).
pub fn validate_candidate_tree(nodes: &[DraftCandidateNode]) -> Result<(), InfiniteContractError> {
    if nodes.len() > MAX_DRAFT_CANDIDATE_NODES {
        return Err(InfiniteContractError::DraftTreeCapacityExceeded {
            count: nodes.len(),
            max: MAX_DRAFT_CANDIDATE_NODES,
        });
    }
    for (idx, node) in nodes.iter().enumerate() {
        node.validate_standalone(idx)?;
        if node.parent >= 0 {
            let p_idx = usize::try_from(node.parent).map_err(|_| {
                InfiniteContractError::InvalidDraftCandidateNode {
                    index: idx,
                    reason: "parent index must be >= -1",
                }
            })?;
            if p_idx >= idx {
                return Err(InfiniteContractError::InvalidDraftCandidateNode {
                    index: idx,
                    reason: "non-topological parent reference (parent >= index)",
                });
            }
            let expected_depth = nodes[p_idx].depth.checked_add(1).ok_or(
                InfiniteContractError::InvalidDraftCandidateNode {
                    index: idx,
                    reason: "candidate tree depth overflowed u8",
                },
            )?;
            if node.depth != expected_depth {
                return Err(InfiniteContractError::InvalidDraftCandidateNode {
                    index: idx,
                    reason: "node depth does not equal parent.depth + 1",
                });
            }
        }
        for prev in &nodes[..idx] {
            if prev.parent == node.parent && prev.token == node.token {
                return Err(InfiniteContractError::InvalidDraftCandidateNode {
                    index: idx,
                    reason: "duplicate sibling (parent, token) edge in candidate tree",
                });
            }
        }
    }
    Ok(())
}

/// Summary statistics returned by [`ExternalDraftProposal::propose_draft_candidates`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DraftProposalSummary {
    /// Number of valid topologically sorted [`DraftCandidateNode`] entries written into `out_nodes`.
    pub written: usize,
    /// Length in tokens of the longest context suffix matched by the external drafter.
    pub matched_suffix_len: u8,
    /// Aggregate Q8 (`1/256`-scaled) expected acceptance score for Dual-Drafter routing.
    pub expected_accept_q8: u16,
}

/// Object-safe interface decoupling external token-space drafters (e.g. infinite-context
/// `TokenArena` suffix automata) from the `MTP × Babelea` Dual-Drafter tree-grafting synthesizer.
pub trait ExternalDraftProposal {
    /// Populate `out_nodes` (writing at most `out_nodes.len().min(MAX_DRAFT_CANDIDATE_NODES)` nodes)
    /// with topologically sorted continuation candidates matching `context_tail`.
    ///
    /// Implementations MUST:
    /// - Perform zero heap allocations on the hot path by writing directly into `out_nodes`.
    /// - Mask out any source span whose fact is inactive at `at_epoch` according to `epoch_filter`.
    /// - Mask out any source span whose shard Biba trust tier bit is excluded by `allowed_trust_mask`.
    fn propose_draft_candidates(
        &self,
        context_tail: &[u32],
        at_epoch: u32,
        epoch_filter: &dyn ActiveEpochFilter,
        allowed_trust_mask: u8,
        out_nodes: &mut [DraftCandidateNode],
    ) -> Result<DraftProposalSummary, InfiniteContractError>;

    /// Convenience wrapper invoking [`Self::propose_draft_candidates`] with
    /// [`TRUST_MASK_VERIFIED_DEFAULT`] (`L1Corroborated | L2Verified | L3Axiom`, quarantining `L0Staging`).
    #[inline]
    fn propose_verified_candidates(
        &self,
        context_tail: &[u32],
        at_epoch: u32,
        epoch_filter: &dyn ActiveEpochFilter,
        out_nodes: &mut [DraftCandidateNode],
    ) -> Result<DraftProposalSummary, InfiniteContractError> {
        self.propose_draft_candidates(
            context_tail,
            at_epoch,
            epoch_filter,
            TRUST_MASK_VERIFIED_DEFAULT,
            out_nodes,
        )
    }
}

impl<T: ExternalDraftProposal + ?Sized> ExternalDraftProposal for &T {
    #[inline]
    fn propose_draft_candidates(
        &self,
        context_tail: &[u32],
        at_epoch: u32,
        epoch_filter: &dyn ActiveEpochFilter,
        allowed_trust_mask: u8,
        out_nodes: &mut [DraftCandidateNode],
    ) -> Result<DraftProposalSummary, InfiniteContractError> {
        (**self).propose_draft_candidates(
            context_tail,
            at_epoch,
            epoch_filter,
            allowed_trust_mask,
            out_nodes,
        )
    }
}

/// Default zero-candidate [`ExternalDraftProposal`] implementation (falls back purely to model MTP).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct NullDraftProposal;

impl ExternalDraftProposal for NullDraftProposal {
    #[inline]
    fn propose_draft_candidates(
        &self,
        _context_tail: &[u32],
        _at_epoch: u32,
        _epoch_filter: &dyn ActiveEpochFilter,
        _allowed_trust_mask: u8,
        _out_nodes: &mut [DraftCandidateNode],
    ) -> Result<DraftProposalSummary, InfiniteContractError> {
        Ok(DraftProposalSummary::default())
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn _assert_object_safe(_: &dyn ActiveEpochFilter, _: &dyn ExternalDraftProposal) {}

    #[test]
    fn extension_tags_are_contiguous_and_above_legacy_20() {
        assert_eq!(TAG_SUMMARY_DAG, 21);
        assert_eq!(TAG_BITEMPORAL_EPOCH, 22);
        assert_eq!(TAG_POLAR_QJL_INDEX, 23);
        assert_eq!(TAG_SUFFIX_AUTOMATON, 24);
        for t in 0..=MAX_LEGACY_BPACK_TAG {
            assert!(!is_infinite_extension_tag(t));
            assert_eq!(infinite_extension_tag_name(t), None);
        }
        for &t in &INFINITE_EXTENSION_TAGS {
            assert!(is_infinite_extension_tag(t));
            assert!(infinite_extension_tag_name(t).is_some());
        }
        assert!(!is_infinite_extension_tag(25));
        assert!(!is_infinite_extension_tag(u32::MAX));
    }

    #[test]
    fn epoch_id_stepping_and_sentinel_guards() {
        let e0 = EpochId::GENESIS;
        assert!(e0.is_concrete());
        assert!(!e0.is_open());
        assert_eq!(e0.checked_prev(), None);
        assert_eq!(e0.checked_next(), Some(EpochId(1)));
        assert_eq!(EpochId(10).checked_distance_since(EpochId(3)), Some(7));
        assert_eq!(EpochId(3).checked_distance_since(EpochId(10)), None);

        let max_concrete = EpochId(EPOCH_OPEN - 1);
        assert!(max_concrete.is_concrete());
        assert_eq!(max_concrete.checked_next(), None);
        assert_eq!(
            max_concrete.try_next(),
            Err(InfiniteContractError::EpochOverflow {
                epoch: EPOCH_OPEN - 1,
                delta: 1,
            })
        );
        assert_eq!(EpochId::OPEN.checked_next(), None);
        assert_eq!(EpochId::OPEN.checked_sub(1), None);

        let wire = EpochId(42).to_le_bytes();
        assert_eq!(EpochId::from_le_bytes(wire), Ok(EpochId(42)));
    }

    #[test]
    fn bitemporal_window_half_open_and_wire_validation() {
        let w = BiTemporalWindow::new(5, 10).unwrap();
        assert!(!w.is_active_at(4));
        assert!(w.is_active_at(5));
        assert!(w.is_active_at(9));
        assert!(!w.is_active_at(10));

        let raw = w.to_le_bytes();
        assert_eq!(BiTemporalWindow::from_le_bytes(raw), Ok(w));

        let inverted = BiTemporalWindow {
            valid_from: 11,
            invalid_at: 10,
        };
        assert_eq!(
            BiTemporalWindow::from_le_bytes(inverted.to_le_bytes()),
            Err(InfiniteContractError::InvertedBiTemporalWindow {
                valid_from: 11,
                invalid_at: 10,
            })
        );
    }

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            sha256_prefix_8(b""),
            [0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14]
        );
        assert_eq!(
            sha256_prefix_8(b"abc"),
            [0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea]
        );
        // 56-byte message crossing the single-block 55->56 padding threshold.
        let msg56 = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        let d56 = sha256_digest(msg56);
        assert_eq!(
            &d56[0..8],
            &[0x24, 0x8d, 0x6a, 0x61, 0xd2, 0x06, 0x38, 0xb8]
        );
        assert_eq!(
            &d56[24..32],
            &[0xf6, 0xec, 0xed, 0xd4, 0x19, 0xdb, 0x06, 0xc1]
        );
    }

    #[test]
    fn lossless_span_ptr_roundtrip_and_tamper_detection() {
        let bsrc = b"header\nfn deterministic_kernel() -> u32 { 42 }\ntrailer";
        let ptr = LosslessSpanPtr::from_bsrc_slice(bsrc, 7, 39, 100, 12).unwrap();
        let wire = ptr.encode_32();
        assert_eq!(wire.len(), 32);
        let decoded = LosslessSpanPtr::decode_32(wire).unwrap();
        assert_eq!(decoded, ptr);
        assert_eq!(
            decoded.verify_in_bsrc(bsrc).unwrap(),
            b"fn deterministic_kernel() -> u32 { 42 }"
        );

        let mut tampered = bsrc.to_vec();
        tampered[10] ^= 0x01;
        assert!(matches!(
            decoded.verify_in_bsrc(&tampered),
            Err(InfiniteContractError::SpanSha256PrefixMismatch { .. })
        ));
    }

    #[test]
    fn epoch_frame_layout_budget_and_monotonic_transitions() {
        let f1 = EpochFrameLayout::new(128, 256, 64, 32, 64, 16, 0).unwrap();
        assert!(f1.validate_within_budget(112).is_ok());
        assert_eq!(
            f1.validate_within_budget(111),
            Err(InfiniteContractError::EpochFrameBudgetExceeded {
                total_tokens: 112,
                hard_budget: 111,
            })
        );

        // Valid append-only tail growth within epoch 0.
        let f2 = EpochFrameLayout::new(128, 256, 96, 32, 64, 24, 0).unwrap();
        assert!(f1.validate_monotonic_transition(&f2).is_ok());

        // Valid rollover to epoch 1 (Frozen preserved, Tail folded into new EpochWarm).
        let f3 = EpochFrameLayout::new(128, 320, 0, 32, 80, 0, 1).unwrap();
        assert!(f2.validate_monotonic_transition(&f3).is_ok());
    }

    #[test]
    fn mtp_short_branch_and_draft_tree_validation() {
        assert_eq!(
            MtpShortBranch::new(&[], 0),
            Err(InfiniteContractError::InvalidMtpBranchLen { len: 0 })
        );
        assert_eq!(
            MtpShortBranch::new(&[1, 2, 3, 4, 5], 0),
            Err(InfiniteContractError::InvalidMtpBranchLen { len: 5 })
        );
        let b = MtpShortBranch::new(&[101, 202], -32).unwrap();
        assert_eq!(b.active_tokens().unwrap(), &[101, 202]);
        assert_eq!(MtpShortBranch::from_le_bytes(b.to_le_bytes()), Ok(b));

        // Non-zero inactive MTP slots must fail closed on both struct validate and wire decode.
        let dirty_mtp = MtpShortBranch {
            tokens: [101, 202, 999, 0],
            len: 2,
            reserved: 0,
            logprob_q8: -32,
        };
        assert_eq!(
            dirty_mtp.validate(),
            Err(InfiniteContractError::NonZeroTrailingMtpSlots { len: 2, slot: 2 })
        );
        // to_le_bytes() zeroes inactive trailing slots >= len.
        assert_eq!(
            MtpShortBranch::from_le_bytes(dirty_mtp.to_le_bytes()),
            Ok(b)
        );

        let mut raw_mtp = b.to_le_bytes();
        raw_mtp[12..16].copy_from_slice(&77u32.to_le_bytes());
        assert_eq!(
            MtpShortBranch::from_le_bytes(raw_mtp),
            Err(InfiniteContractError::NonZeroTrailingMtpSlots { len: 2, slot: 3 })
        );

        // try_open_from rejects EPOCH_OPEN sentinel.
        assert_eq!(
            BiTemporalWindow::try_open_from(EPOCH_OPEN),
            Err(InfiniteContractError::InvalidConcreteEpoch { epoch: EPOCH_OPEN })
        );
        assert_eq!(
            BiTemporalWindow::try_open_from(7),
            Ok(BiTemporalWindow::open_from(7))
        );

        let nodes = [
            DraftCandidateNode::new(10, -1, 1, 240).unwrap(),
            DraftCandidateNode::new(20, 0, 2, 200).unwrap(),
            DraftCandidateNode::new(30, 0, 2, 180).unwrap(),
            DraftCandidateNode::new(40, 1, 3, 160).unwrap(),
        ];
        assert!(validate_candidate_tree(&nodes).is_ok());

        // Duplicate sibling (parent, token) edge must fail closed.
        let dup_siblings = [
            DraftCandidateNode::new(10, -1, 1, 240).unwrap(),
            DraftCandidateNode::new(20, 0, 2, 200).unwrap(),
            DraftCandidateNode::new(20, 0, 2, 190).unwrap(),
        ];
        assert!(matches!(
            validate_candidate_tree(&dup_siblings),
            Err(InfiniteContractError::InvalidDraftCandidateNode { index: 2, .. })
        ));
    }
}
