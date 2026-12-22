//! Phase 20 SW2 (#156): Bi-Temporal Epoch CSR Management (`TAG_BITEMPORAL_EPOCH = 22`),
//! Bit-Exact Q16.16 Fixed-Point Survival & Inertia Decay, and Babelea Sigma
//! `unsat_engine` / `muc_trace`-Driven Non-Destructive Auto-Invalidation.
//!
//! ### Core Guarantees
//! 1. **Monotonic Interaction-Epoch Bi-Temporality**:
//!    - Every fact (`dense_id: u32`, excluding [`NO_FACT_SENTINEL`]) carries 4-axis epoch metadata:
//!      `ingested_epoch`, half-open validity window `` `[valid_from, invalid_at)` ``
//!      (with `invalid_at == EPOCH_ACTIVE` while valid), `superseded_by: Option<u32>`,
//!      and static fixed-point survival score `survival_omega_q16` in `` `[0, 65536]` ``.
//!    - Time-travel queries (`is_active_at(dense_id, as_of_epoch)`) evaluate
//!      `valid_from <= as_of_epoch && as_of_epoch < invalid_at` without wall-clock
//!      dependencies.
//! 2. **Cross-OS Bit-Exact Q16.16 Fixed-Point Inertia Decay**:
//!    - Computes static `Omega` (`0..=65536`) from information density, operational
//!      cues (constraint, preference, correction, state-override), and [`TrustTier`]
//!      provenance weight using pure integer arithmetic.
//!    - Modulates effective decay rate via score-dependent inertia
//!      `mu_q16 = 65536 - ((eta_q16 * omega_q16) >> 16)` (`eta_q16 < 65536`) so
//!      high-scoring facts persist ~1.5x-2.0x longer in half-life than low-scoring
//!      facts while guaranteeing `mu_q16 > 0` (no immortal facts).
//!    - Evaluates $2^{-\Delta e \cdot \mu / H_0}$ via exact integer half-life bit
//!      shift plus a 16-segment Q16.16 convex quadratic interpolator with single-shift
//!      monotonic rounding (zero `f64::exp`, 100% bit-identical on x86_64, ARM64,
//!      Windows, and `wasm32-unknown-unknown`).
//! 3. **Sigma MUC-Driven Non-Destructive Auto-Invalidation**:
//!    - Evaluates numeric/temporal [`TypedConstraintAtom`]s and [`DifferenceConstraint`]s in a
//!      domain strictly disjoint from symbolic [`SymbolicAssertion`]s (`KeyValue` / `Polarity`)
//!      with zero subject-hash XOR collisions.
//!    - Uses [`check_neighborhood_satisfiability`] on small components (`<= 256` constraints) and
//!      an exact unbounded deterministic Bellman-Ford + QuickXplain MUC solver on larger
//!      connected components up to [`MAX_COMPONENT_CONSTRAINTS`] (`65,536`, failing closed with
//!      [`BiTemporalError::ComponentTooLarge`] above that ceiling).
//!    - Stages victim invalidations transactionally so a rejected incoming fact under
//!      [`VictimSelectionPolicy::StrictBiba`] never mutates lower-trust existing facts.
//! 4. **Self-Verifying `TAG_BITEMPORAL_EPOCH = 22` Wire Codec (v2 + Legacy v1 Read-Only)**:
//!    - Compact little-endian wire container persisting rows, MUC receipts,
//!      [`VictimSelectionPolicy`], and all per-fact constraints, protected by magic/version header,
//!      IEEE 802.3 CRC-32 trailer, 32-bit overflow-safe length validation, and fail-closed
//!      `valid_from <= invalid_at` invariant checks.

use crate::code::constraint_atoms::{
    unpack_op_and_unit, ConstraintOp, TypedConstraintAtom, UnitDimension, CONSTRAINT_ATOM_BYTES,
    SAFE_HASH30_MASK, VALID_DAY_MAX, VALID_DAY_MIN,
};
use crate::code::muc_trace::{format_unsat_trace, MinimalUnsatCore};
use crate::code::unsat_engine::{
    check_neighborhood_satisfiability, difference_var_key, excluded_point_witness, DiffEdge,
    DifferenceConstraint, SatResult, UnsatKind, UnsatWitness, MAX_NEIGHBORHOOD_ATOMS,
};
pub use crate::federated::epistemic_diff::TrustTier;
use crate::ingest::media_deflate::crc32;
use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;

/// `.bpack` section tag for the Bi-Temporal Epoch CSR ledger (`TAG_BITEMPORAL_EPOCH = 22`).
pub const TAG_BITEMPORAL_EPOCH: u32 = 22;

/// Sentinel `invalid_at` epoch indicating a fact is currently active (`[valid_from, +inf)`).
pub const EPOCH_ACTIVE: u32 = u32::MAX;

/// Reserved sentinel `dense_id` (`u32::MAX`) representing `None` in wire `superseded_by` slots.
/// Rejected fail-closed on fact ingestion.
pub const NO_FACT_SENTINEL: u32 = u32::MAX;

/// Unit value `1.0` in Q16.16 fixed-point representation (`2^16 = 65_536`).
pub const Q16_ONE: u32 = 65_536;

/// Default base half-life $H_0$ in interaction epochs before inertia modulation (`mu = 1.0`).
pub const DEFAULT_BASE_HALF_LIFE_EPOCHS: u32 = 16;

/// Default inertia modulation factor $\eta = 0.5$ (`32_768` in Q16.16), extending half-life
/// up to `2.0x` at `Omega = 1.0` (`~1.5x-2.0x` across realistic high- vs low-scoring facts).
pub const DEFAULT_INERTIA_ETA_Q16: u32 = 32_768;

/// Hard upper cap on $\eta$ (`0.875 = 57_344` in Q16.16) enforced during decay evaluation so
/// `mu_q16 >= 8_192` strictly holds and no fact can become immortal.
pub const MAX_INERTIA_ETA_Q16: u32 = 57_344;

/// Minimum allowed effective decay rate `mu_q16` (`0.125 = 8_192` in Q16.16).
pub const MIN_INERTIA_MU_Q16: u32 = Q16_ONE - MAX_INERTIA_ETA_Q16;

/// Hard fail-closed upper bound on total constraints within a single connected component
/// evaluated by the unbounded Bellman-Ford / symbolic solver.
pub const MAX_COMPONENT_CONSTRAINTS: usize = 65_536;

/// 4-byte wire magic for `TAG_BITEMPORAL_EPOCH = 22` sections.
pub const BITEMPORAL_MAGIC: [u8; 4] = *b"BTEP";

/// Legacy v1 wire format version (metadata + receipts only; decoded as read-only when non-empty).
pub const BITEMPORAL_WIRE_VERSION_V1: u16 = 1;

/// Current wire format version for `TAG_BITEMPORAL_EPOCH = 22` (persists policy + all constraints).
pub const BITEMPORAL_WIRE_VERSION: u16 = 2;

const HEADER_BYTES: usize = 32;
const ROW_WIRE_BYTES: usize = 24;
const RECEIPT_FIXED_WIRE_BYTES: usize = 12;
const DIFF_WIRE_BYTES: usize = 20;
const ASSERTION_WIRE_BYTES: usize = 12;
const SKIP_WIRE_BYTES: usize = 28;
const V2_EXT_HEADER_BYTES: usize = 4;
const CRC_TRAILER_BYTES: usize = 4;
const NONE_DENSE_ID_RAW: u32 = NO_FACT_SENTINEL;
const F64_GUARD_REL: f64 = 1e-13;

/// Precomputed Q16.16 knots for $2^{-i/16}$ ($i \in 0..=16$), rounded to nearest integer.
///
/// Used by [`pow2_neg_q16`] for 100% cross-OS deterministic half-life decay interpolation.
const POW2_NEG_16TH_Q16: [u32; 17] = [
    65_536, // 2^(-0/16)  = 1.0000000000
    62_757, // 2^(-1/16)  = 0.9576032807
    60_097, // 2^(-2/16)  = 0.9170040432
    57_549, // 2^(-3/16)  = 0.8781260802
    55_109, // 2^(-4/16)  = 0.8408964153
    52_773, // 2^(-5/16)  = 0.8052451660
    50_535, // 2^(-6/16)  = 0.7711054127
    48_393, // 2^(-7/16)  = 0.7384130730
    46_341, // 2^(-8/16)  = 0.7071067812
    44_376, // 2^(-9/16)  = 0.6771277735
    42_495, // 2^(-10/16) = 0.6484197773
    40_693, // 2^(-11/16) = 0.6209289060
    38_968, // 2^(-12/16) = 0.5946035575
    37_316, // 2^(-13/16) = 0.5693943174
    35_734, // 2^(-14/16) = 0.5452538663
    34_219, // 2^(-15/16) = 0.5221368912
    32_768, // 2^(-16/16) = 0.5000000000
];

/// Strictly disjoint constraint namespaces preventing cross-domain collisions between numeric
/// inequalities/equalities, symbolic key-value bindings, and boolean polarity assertions.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ConstraintNamespace {
    /// Numeric / temporal intervals and difference-logic constraints.
    Numeric = 0,
    /// Functional symbolic key-value bindings `(subj_hash32, prop_id) == value_hash32`.
    KeyValue = 1,
    /// Boolean polarity assertions `(subj_hash32, prop_id) == positive`.
    Polarity = 2,
}

/// Half-open bi-temporal validity interval `` `[valid_from, invalid_at)` `` over monotonic
/// interaction epochs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BiTemporalWindow {
    pub valid_from: u32,
    pub invalid_at: u32,
}

impl BiTemporalWindow {
    /// Construct an open-ended active window `` `[valid_from, EPOCH_ACTIVE)` ``.
    #[inline]
    pub const fn active_from(valid_from: u32) -> Self {
        Self {
            valid_from,
            invalid_at: EPOCH_ACTIVE,
        }
    }

    /// Construct a bounded window `` `[valid_from, invalid_at)` ``, enforcing `valid_from <= invalid_at`.
    #[inline]
    pub const fn closed(valid_from: u32, invalid_at: u32) -> Result<Self, BiTemporalError> {
        if valid_from > invalid_at {
            return Err(BiTemporalError::InvertedValidityWindow {
                valid_from,
                invalid_at,
            });
        }
        Ok(Self {
            valid_from,
            invalid_at,
        })
    }

    /// Returns `true` iff this window has not been invalidated (`invalid_at == EPOCH_ACTIVE`).
    #[inline]
    pub const fn is_currently_active(self) -> bool {
        self.invalid_at == EPOCH_ACTIVE
    }

    /// Returns `true` iff `as_of_epoch` lies in `` `[valid_from, invalid_at)` ``.
    #[inline]
    pub const fn is_active_at(self, as_of_epoch: u32) -> bool {
        self.valid_from <= as_of_epoch && as_of_epoch < self.invalid_at
    }
}

/// Trait for deterministic half-open `` `[valid_from, invalid_at)` `` epoch filtering.
pub trait ActiveEpochFilter {
    /// Returns `true` iff `dense_id` is active at `as_of_epoch`
    /// (`valid_from <= as_of_epoch && as_of_epoch < invalid_at`).
    fn is_active_at(&self, dense_id: u32, as_of_epoch: u32) -> bool;

    /// Collect all `dense_id`s active at `as_of_epoch` in ascending `dense_id` order.
    fn active_dense_ids_at(&self, as_of_epoch: u32) -> Vec<u32>;
}

/// Operational cue bitflags contributing to a fact's static survival score `Omega`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct OperationalCues(u8);

impl OperationalCues {
    /// No special operational cue flags.
    pub const NONE: Self = Self(0);
    /// Hard invariant, requirement, or formal numeric/temporal constraint.
    pub const CONSTRAINT: Self = Self(1 << 0);
    /// Explicit user or architectural preference.
    pub const PREFERENCE: Self = Self(1 << 1);
    /// Explicit bugfix, erratum, or factual correction.
    pub const CORRECTION: Self = Self(1 << 2);
    /// Authoritative state override or spec supersession directive.
    pub const STATE_OVERRIDE: Self = Self(1 << 3);

    const ALL_MASK: u8 = 0x0F;

    /// Raw 4-bit cue mask.
    #[inline]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Construct from raw bits, returning `None` if unknown flag bits are set.
    #[inline]
    pub const fn from_bits(raw: u8) -> Option<Self> {
        if (raw & !Self::ALL_MASK) != 0 {
            None
        } else {
            Some(Self(raw))
        }
    }

    /// Combine two cue masks (`self | other`).
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Test whether all bits in `other` are present in `self`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

impl core::ops::BitOr for OperationalCues {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

/// Deterministic input signals used to compute a fact's static survival score `Omega` (`0..=65536`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurvivalSignals {
    /// Salient information density ratio in Q16.16 (`0..=65536`).
    pub info_density_q16: u32,
    /// Operational cue flags (constraint, preference, correction, state-override).
    pub cues: OperationalCues,
    /// Biba provenance trust tier.
    pub trust_tier: TrustTier,
}

impl Default for SurvivalSignals {
    fn default() -> Self {
        Self {
            info_density_q16: Q16_ONE / 2,
            cues: OperationalCues::NONE,
            trust_tier: TrustTier::L1,
        }
    }
}

impl SurvivalSignals {
    /// Construct survival signals with `info_density_q16` clamped to `0..=65536`.
    #[inline]
    pub const fn new(info_density_q16: u32, cues: OperationalCues, trust_tier: TrustTier) -> Self {
        let clamped = if info_density_q16 > Q16_ONE {
            Q16_ONE
        } else {
            info_density_q16
        };
        Self {
            info_density_q16: clamped,
            cues,
            trust_tier,
        }
    }

    /// Compute Q16.16 information density deterministically from `(distinct_salient_tokens, total_tokens)`
    /// via integer division, without floating-point arithmetic.
    #[inline]
    pub const fn from_token_counts(
        distinct_salient_tokens: u32,
        total_tokens: u32,
        cues: OperationalCues,
        trust_tier: TrustTier,
    ) -> Self {
        let density = if total_tokens == 0 {
            0
        } else {
            let num = (distinct_salient_tokens as u64) * (Q16_ONE as u64);
            let ratio = (num + (total_tokens as u64 / 2)) / (total_tokens as u64);
            if ratio > Q16_ONE as u64 {
                Q16_ONE
            } else {
                ratio as u32
            }
        };
        Self {
            info_density_q16: density,
            cues,
            trust_tier,
        }
    }
}

/// Parameters governing Q16.16 fixed-point survival inertia and half-life decay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecayConfig {
    /// Base half-life $H_0 \ge 1$ (in epochs) when `Omega = 0` (`mu_q16 = 65536`).
    pub base_half_life_epochs: u32,
    /// Inertia coupling factor $\eta \in [0, 65536)$ in Q16.16 (`mu_q16 = 65536 - ((eta * Omega) >> 16)`).
    pub eta_q16: u32,
}

impl Default for DecayConfig {
    fn default() -> Self {
        Self {
            base_half_life_epochs: DEFAULT_BASE_HALF_LIFE_EPOCHS,
            eta_q16: DEFAULT_INERTIA_ETA_Q16,
        }
    }
}

impl DecayConfig {
    /// Construct a validated [`DecayConfig`], rejecting zero half-life or `eta_q16 >= Q16_ONE`.
    #[inline]
    pub const fn try_new(
        base_half_life_epochs: u32,
        eta_q16: u32,
    ) -> Result<Self, BiTemporalError> {
        if base_half_life_epochs == 0 || eta_q16 >= Q16_ONE {
            return Err(BiTemporalError::InvalidDecayConfig {
                base_half_life_epochs,
                eta_q16,
            });
        }
        Ok(Self {
            base_half_life_epochs,
            eta_q16,
        })
    }
}

/// Deterministic tie-breaking policy when picking a victim inside a Sigma Minimal Unsatisfiable Core.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VictimSelectionPolicy {
    /// Standard chronological supersession: incoming fact at `e_new` supersedes conflicting active
    /// facts; among candidates in the MUC, selects the oldest `valid_from` epoch first, then lowest
    /// [`TrustTier`], then lowest `dense_id`.
    #[default]
    OlderEpochFirst,
    /// Trust-prioritized supersession among prior/peer MUC members: selects the lowest [`TrustTier`]
    /// first, then oldest `valid_from` epoch, then lowest `dense_id`.
    LowerTrustFirst,
    /// Strict Biba integrity guard: evaluates all MUC members (including the newly arriving fact)
    /// by `(trust_tier, valid_from, ingested_epoch, dense_id)`, so a strictly lower-trust incoming
    /// assertion cannot invalidate a higher-trust active invariant.
    StrictBiba,
}

impl VictimSelectionPolicy {
    #[inline]
    const fn to_wire_u8(self) -> u8 {
        match self {
            Self::OlderEpochFirst => 0,
            Self::LowerTrustFirst => 1,
            Self::StrictBiba => 2,
        }
    }

    #[inline]
    const fn from_wire_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::OlderEpochFirst),
            1 => Some(Self::LowerTrustFirst),
            2 => Some(Self::StrictBiba),
            _ => None,
        }
    }
}

/// Map [`TrustTier`] provenance to a Q16.16 survival weight in `0..=65536`.
#[inline]
pub const fn trust_tier_weight_q16(tier: TrustTier) -> u32 {
    match tier {
        TrustTier::ColdArchive => 8_192, // 0.1250
        TrustTier::L0 => 20_480,         // 0.3125
        TrustTier::L1 => 39_322,         // 0.6000
        TrustTier::L2 => 54_067,         // 0.8250
        TrustTier::L3 => Q16_ONE,        // 1.0000
    }
}

/// Map [`OperationalCues`] flags to an additive Q16.16 cue weight saturated at `65536`.
#[inline]
pub const fn operational_cues_weight_q16(cues: OperationalCues) -> u32 {
    let mut acc: u32 = 0;
    if cues.contains(OperationalCues::CONSTRAINT) {
        acc += 36_045; // 0.55
    }
    if cues.contains(OperationalCues::PREFERENCE) {
        acc += 19_661; // 0.30
    }
    if cues.contains(OperationalCues::CORRECTION) {
        acc += 29_491; // 0.45
    }
    if cues.contains(OperationalCues::STATE_OVERRIDE) {
        acc += 36_045; // 0.55
    }
    if acc > Q16_ONE {
        Q16_ONE
    } else {
        acc
    }
}

/// Compute static Q16.16 survival score `Omega` (`0..=65536`) deterministically from
/// information density (`35%`), operational cues (`35%`), and trust-tier provenance (`30%`).
#[inline]
pub const fn compute_survival_omega_q16(signals: &SurvivalSignals) -> u32 {
    // Exact convex combination weights summing to 65_536: 22_938 + 22_938 + 19_660 == 65_536.
    const W_DENSITY: u64 = 22_938;
    const W_CUES: u64 = 22_938;
    const W_TRUST: u64 = 19_660;

    let density = if signals.info_density_q16 > Q16_ONE {
        Q16_ONE as u64
    } else {
        signals.info_density_q16 as u64
    };
    let cues = operational_cues_weight_q16(signals.cues) as u64;
    let trust = trust_tier_weight_q16(signals.trust_tier) as u64;

    let weighted = W_DENSITY * density + W_CUES * cues + W_TRUST * trust;
    let omega = (weighted + 32_768) >> 16;
    if omega > Q16_ONE as u64 {
        Q16_ONE
    } else {
        omega as u32
    }
}

/// Compute score-dependent decay rate multiplier `mu_q16` in `[MIN_INERTIA_MU_Q16, 65536]`:
///
/// `mu_q16 = 65536 - ((eta_q16 * omega_q16) >> 16)`
///
/// High-scoring facts experience smaller `mu_q16` (slower decay / longer effective half-life),
/// while clamping `eta_q16 <= MAX_INERTIA_ETA_Q16` guarantees `mu_q16 >= MIN_INERTIA_MU_Q16 > 0`
/// so no fact is ever immortal.
#[inline]
pub const fn compute_inertia_mu_q16(omega_q16: u32, eta_q16: u32) -> u32 {
    let omega = if omega_q16 > Q16_ONE {
        Q16_ONE
    } else {
        omega_q16
    };
    let eta = if eta_q16 > MAX_INERTIA_ETA_Q16 {
        MAX_INERTIA_ETA_Q16
    } else {
        eta_q16
    };
    let reduction = ((eta as u64) * (omega as u64)) >> 16;
    let mu = Q16_ONE.saturating_sub(reduction as u32);
    if mu < MIN_INERTIA_MU_Q16 {
        MIN_INERTIA_MU_Q16
    } else {
        mu
    }
}

/// Return the effective inertia-modulated half-life in Q16.16 epochs:
/// $H_{\text{eff}} = H_0 / \mu(\Omega)$.
#[inline]
pub const fn effective_half_life_q16(omega_q16: u32, config: DecayConfig) -> u64 {
    let base_h = if config.base_half_life_epochs == 0 {
        1
    } else {
        config.base_half_life_epochs as u64
    };
    let mu = compute_inertia_mu_q16(omega_q16, config.eta_q16) as u64;
    // Scale by Q16_ONE twice so dividing by mu (Q16.16) yields Q16.16 epochs.
    ((base_h << 32) + (mu / 2)) / mu
}

/// Evaluate $2^{-x}$ in Q16.16 (`0..=65536`) for non-negative Q16.16 exponent `exponent_q16`
/// using exact integer half-life bit-shifting and a 16-segment convex quadratic interpolator.
///
/// Guaranteed 100% monotonic, float-free, and bit-identical across x86_64, ARM64, Windows,
/// and `wasm32-unknown-unknown`.
#[inline]
pub const fn pow2_neg_q16(exponent_q16: u64) -> u32 {
    let int_half_lives = exponent_q16 >> 16;
    if int_half_lives >= 32 {
        return 0;
    }
    let frac_q16 = (exponent_q16 & 0xFFFF) as u32;
    let seg = (frac_q16 >> 12) as usize; // 0..16
    let rem = (frac_q16 & 0x0FFF) as u64; // 0..4096

    let y0 = POW2_NEG_16TH_Q16[seg] as u64;
    let y1 = POW2_NEG_16TH_Q16[seg + 1] as u64;
    let d = y0 - y1;
    // Convexity sag coefficient scaled to segment amplitude (~15.4 Q16 units at midpoint of seg 0).
    let c = (y0 * 62) >> 16;

    // Single-shift numerator guarantees strict monotonicity at every integer step of `rem`:
    // f_num(r) = y0 * 4096^2 - d * 4096 * r - c * r * (4096 - r)
    let base_num = y0 << 24;
    let lin_sub = (d << 12) * rem;
    let quad_sub = c * rem * (4096 - rem);
    let interp_q16 = (base_num - lin_sub - quad_sub) >> 24;

    (interp_q16 >> (int_half_lives as u32)) as u32
}

/// Evaluate decayed survival score `Omega_eff(delta_e)` in Q16.16 (`0..=65536`) over
/// elapsed epochs `delta_e = current_epoch.saturating_sub(valid_from)`.
#[inline]
pub const fn evaluate_decayed_omega_q16(omega_q16: u32, delta_e: u32, config: DecayConfig) -> u32 {
    let omega = if omega_q16 > Q16_ONE {
        Q16_ONE
    } else {
        omega_q16
    };
    if omega == 0 {
        return 0;
    }
    if delta_e == 0 {
        return omega;
    }
    let base_h = if config.base_half_life_epochs == 0 {
        1
    } else {
        config.base_half_life_epochs as u64
    };
    let mu_q16 = compute_inertia_mu_q16(omega, config.eta_q16) as u64;
    // Normalized half-life exponent in Q16.16: x_q16 = (delta_e * mu_q16) / base_h
    let exponent_q16 = ((delta_e as u64) * mu_q16) / base_h;
    let factor_q16 = pow2_neg_q16(exponent_q16) as u64;
    (((omega as u64) * factor_q16 + 32_768) >> 16) as u32
}

/// High-level symbolic assertion evaluated in its own exact `(ConstraintNamespace, subj_hash32, prop_id)`
/// domain without colliding with numeric [`TypedConstraintAtom`]s or [`DifferenceConstraint`]s.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SymbolicAssertion {
    /// Functional single-valued key-value binding `(subj_hash32, prop_id) == value_hash32`.
    KeyValue {
        subj_hash32: u32,
        prop_id: u16,
        value_hash32: u32,
    },
    /// Boolean polarity assertion `(subj_hash32, prop_id) == positive`.
    Polarity {
        subj_hash32: u32,
        prop_id: u16,
        positive: bool,
    },
}

impl SymbolicAssertion {
    /// Return this assertion's disjoint [`ConstraintNamespace`].
    #[inline]
    pub const fn namespace(self) -> ConstraintNamespace {
        match self {
            Self::KeyValue { .. } => ConstraintNamespace::KeyValue,
            Self::Polarity { .. } => ConstraintNamespace::Polarity,
        }
    }

    #[inline]
    const fn domain_key(self) -> (ConstraintNamespace, u32, u16) {
        match self {
            Self::KeyValue {
                subj_hash32,
                prop_id,
                ..
            } => (ConstraintNamespace::KeyValue, subj_hash32, prop_id),
            Self::Polarity {
                subj_hash32,
                prop_id,
                ..
            } => (ConstraintNamespace::Polarity, subj_hash32, prop_id),
        }
    }

    #[inline]
    const fn raw_value(self) -> u32 {
        match self {
            Self::KeyValue { value_hash32, .. } => value_hash32,
            Self::Polarity { positive, .. } => {
                if positive {
                    1
                } else {
                    0
                }
            }
        }
    }

    #[inline]
    fn to_wire_bytes(self) -> [u8; ASSERTION_WIRE_BYTES] {
        let mut out = [0u8; ASSERTION_WIRE_BYTES];
        match self {
            Self::KeyValue {
                subj_hash32,
                prop_id,
                value_hash32,
            } => {
                out[0] = 0;
                out[1] = 0;
                out[2..4].copy_from_slice(&prop_id.to_le_bytes());
                out[4..8].copy_from_slice(&subj_hash32.to_le_bytes());
                out[8..12].copy_from_slice(&value_hash32.to_le_bytes());
            }
            Self::Polarity {
                subj_hash32,
                prop_id,
                positive,
            } => {
                out[0] = 1;
                out[1] = u8::from(positive);
                out[2..4].copy_from_slice(&prop_id.to_le_bytes());
                out[4..8].copy_from_slice(&subj_hash32.to_le_bytes());
                out[8..12].copy_from_slice(&0u32.to_le_bytes());
            }
        }
        out
    }

    #[inline]
    fn from_wire_bytes(buf: [u8; ASSERTION_WIRE_BYTES]) -> Result<Self, BiTemporalCodecError> {
        let kind = buf[0];
        let flag = buf[1];
        let prop_id = u16::from_le_bytes([buf[2], buf[3]]);
        let subj_hash32 = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        let value_hash32 = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        match kind {
            0 => {
                if flag != 0 {
                    return Err(BiTemporalCodecError::InvalidConstraintSection);
                }
                Ok(Self::KeyValue {
                    subj_hash32,
                    prop_id,
                    value_hash32,
                })
            }
            1 => {
                if flag > 1 || value_hash32 != 0 {
                    return Err(BiTemporalCodecError::InvalidConstraintSection);
                }
                Ok(Self::Polarity {
                    subj_hash32,
                    prop_id,
                    positive: flag == 1,
                })
            }
            _ => Err(BiTemporalCodecError::InvalidConstraintSection),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SymbolicEntry {
    dense_id: u32,
    assertion: SymbolicAssertion,
}

/// Input specification for ingesting a fact (and its optional formal constraints) into
/// [`BiTemporalEpochTable`] at a monotonic interaction epoch.
#[derive(Clone, Debug, PartialEq)]
pub struct EpochFactInput {
    pub dense_id: u32,
    /// Optional explicit valid-from epoch (defaults to the ingestion epoch when `None`).
    pub valid_from: Option<u32>,
    pub signals: SurvivalSignals,
    pub atoms: Vec<TypedConstraintAtom>,
    pub diff_constraints: Vec<DifferenceConstraint>,
    pub assertions: Vec<SymbolicAssertion>,
}

impl EpochFactInput {
    /// Start building an [`EpochFactInput`] for `dense_id` with default [`SurvivalSignals`].
    pub fn new(dense_id: u32) -> Self {
        Self {
            dense_id,
            valid_from: None,
            signals: SurvivalSignals::default(),
            atoms: Vec::new(),
            diff_constraints: Vec::new(),
            assertions: Vec::new(),
        }
    }

    /// Override `valid_from` explicitly (for retroactive or future-scheduled validity).
    pub fn with_valid_from(mut self, valid_from: u32) -> Self {
        self.valid_from = Some(valid_from);
        self
    }

    /// Set full [`SurvivalSignals`].
    pub fn with_signals(mut self, signals: SurvivalSignals) -> Self {
        self.signals = signals;
        self
    }

    /// Set Biba [`TrustTier`] on this fact's [`SurvivalSignals`].
    pub fn with_trust_tier(mut self, tier: TrustTier) -> Self {
        self.signals.trust_tier = tier;
        self
    }

    /// Set [`OperationalCues`] on this fact's [`SurvivalSignals`].
    pub fn with_cues(mut self, cues: OperationalCues) -> Self {
        self.signals.cues = cues;
        self
    }

    /// Set Q16.16 information density (`0..=65536`) on this fact's [`SurvivalSignals`].
    pub fn with_info_density_q16(mut self, info_density_q16: u32) -> Self {
        self.signals.info_density_q16 = info_density_q16.min(Q16_ONE);
        self
    }

    /// Attach a [`TypedConstraintAtom`] (`dense_id` is automatically normalized on ingest).
    pub fn with_atom(mut self, atom: TypedConstraintAtom) -> Self {
        self.atoms.push(atom);
        self
    }

    /// Attach a slice of [`TypedConstraintAtom`]s.
    pub fn with_atoms(mut self, atoms: &[TypedConstraintAtom]) -> Self {
        self.atoms.extend_from_slice(atoms);
        self
    }

    /// Attach an explicit [`DifferenceConstraint`] ($x_u - x_v \le \text{max\_diff}$).
    pub fn with_diff(mut self, diff: DifferenceConstraint) -> Self {
        self.diff_constraints.push(diff);
        self
    }

    /// Attach a slice of [`DifferenceConstraint`]s.
    pub fn with_diffs(mut self, diffs: &[DifferenceConstraint]) -> Self {
        self.diff_constraints.extend_from_slice(diffs);
        self
    }

    /// Attach a single-valued numeric equality constraint `(subj_hash32, prop_id) == value`.
    pub fn with_numeric_eq(
        mut self,
        subj_hash32: u32,
        prop_id: u16,
        unit: UnitDimension,
        value: f32,
    ) -> Self {
        self.atoms.push(TypedConstraintAtom::new(
            self.dense_id,
            subj_hash32,
            prop_id,
            ConstraintOp::Eq,
            unit,
            value,
            value,
            VALID_DAY_MIN,
            VALID_DAY_MAX,
        ));
        self
    }

    /// Attach a single-valued numeric interval/bound constraint on `(subj_hash32, prop_id)`.
    pub fn with_numeric_range(
        mut self,
        subj_hash32: u32,
        prop_id: u16,
        op: ConstraintOp,
        unit: UnitDimension,
        val_lo: f32,
        val_hi: f32,
    ) -> Self {
        self.atoms.push(TypedConstraintAtom::new(
            self.dense_id,
            subj_hash32,
            prop_id,
            op,
            unit,
            val_lo,
            val_hi,
            VALID_DAY_MIN,
            VALID_DAY_MAX,
        ));
        self
    }

    /// Attach a functional key-value assertion `(subj_hash32, prop_id) := value_hash32`.
    pub fn with_key_value(mut self, subj_hash32: u32, prop_id: u16, value_hash32: u32) -> Self {
        self.assertions.push(SymbolicAssertion::KeyValue {
            subj_hash32,
            prop_id,
            value_hash32,
        });
        self
    }

    /// Attach a boolean polarity assertion `(subj_hash32, prop_id) := positive`.
    pub fn with_polarity(mut self, subj_hash32: u32, prop_id: u16, positive: bool) -> Self {
        self.assertions.push(SymbolicAssertion::Polarity {
            subj_hash32,
            prop_id,
            positive,
        });
        self
    }
}

/// Per-fact bi-temporal epoch metadata row stored in [`BiTemporalEpochTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BiTemporalEpochRow {
    pub dense_id: u32,
    pub ingested_epoch: u32,
    pub valid_from: u32,
    pub invalid_at: u32,
    /// Transaction-time epoch at which this row was invalidated, cancelled, or capacity-skipped
    /// (`EPOCH_ACTIVE` while never invalidated/cancelled).
    pub invalidated_tx_epoch: u32,
    pub superseded_by: Option<u32>,
    pub survival_omega_q16: u32,
    pub trust_tier: TrustTier,
    pub cues: OperationalCues,
}

impl BiTemporalEpochRow {
    /// Return this row's half-open `` `[valid_from, invalid_at)` `` validity window.
    #[inline]
    pub const fn window(&self) -> BiTemporalWindow {
        BiTemporalWindow {
            valid_from: self.valid_from,
            invalid_at: self.invalid_at,
        }
    }

    /// Valid-time query: returns `true` iff `valid_from <= as_of_epoch && as_of_epoch < invalid_at`.
    #[inline]
    pub const fn is_active_at(&self, as_of_epoch: u32) -> bool {
        self.valid_from <= as_of_epoch && as_of_epoch < self.invalid_at
    }

    /// Full 2D bi-temporal query: evaluates whether this fact was known to be valid at
    /// `valid_epoch` given ledger knowledge as of transaction time `observed_ingested_epoch`.
    ///
    /// Preserves historical visibility prior to `invalidated_tx_epoch` (including scheduled facts
    /// later cancelled via [`BiTemporalEpochTable::cancel_scheduled_fact`] or skipped at activation).
    #[inline]
    pub const fn is_bitemporally_visible_at(
        &self,
        valid_epoch: u32,
        observed_ingested_epoch: u32,
    ) -> bool {
        if valid_epoch == EPOCH_ACTIVE || observed_ingested_epoch == EPOCH_ACTIVE {
            return false;
        }
        if self.ingested_epoch > observed_ingested_epoch {
            return false;
        }
        if self.invalidated_tx_epoch != EPOCH_ACTIVE
            && observed_ingested_epoch >= self.invalidated_tx_epoch
        {
            self.valid_from <= valid_epoch && valid_epoch < self.invalid_at
        } else {
            valid_epoch >= self.valid_from
        }
    }
}

/// Non-contradiction reason a future-scheduled fact was skipped at its `valid_from` epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduledSkipReason {
    /// Combined connected constraint component at activation exceeded [`MAX_COMPONENT_CONSTRAINTS`].
    ComponentTooLarge {
        constraint_count: usize,
        max_allowed: usize,
    },
}

/// Non-contradiction audit record emitted when a future-scheduled fact cannot activate at its
/// `valid_from` epoch due to solver capacity bounds (distinct from logical [`InvalidationReceipt`]s).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScheduledActivationSkip {
    pub dense_id: u32,
    pub epoch: u32,
    pub reason: ScheduledSkipReason,
}

/// Non-destructive MUC witness receipt emitted whenever Sigma `unsat_engine` / `muc_trace`
/// auto-invalidates a conflicting fact at an epoch transition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvalidationReceipt {
    pub victim_id: u32,
    pub killer_id: u32,
    pub epoch: u32,
    pub muc_fact_ids: Vec<u32>,
}

impl InvalidationReceipt {
    /// Format the MUC proof trace in canonical Babelea Sigma notation (`"[UNSAT #s1 vs #s2]"`).
    #[inline]
    pub fn format_muc_trace(&self) -> String {
        format_unsat_trace(&self.muc_fact_ids)
    }
}

/// Outcome returned after ingesting a single fact into [`BiTemporalEpochTable`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpochIngestOutcome {
    pub dense_id: u32,
    pub epoch: u32,
    pub survival_omega_q16: u32,
    /// Receipts for every fact invalidated during MUC resolution at `epoch`.
    pub receipts: Vec<InvalidationReceipt>,
}

/// Compressed Sparse Row (CSR) snapshot of epoch activations, epoch invalidations, and MUC receipts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BiTemporalEpochCsr {
    /// Sorted unique finite epochs referenced by any `valid_from` or finite `invalid_at`.
    pub distinct_epochs: Vec<u32>,
    /// CSR row offsets (`len == distinct_epochs.len() + 1`) into `valid_from_dense_ids`.
    pub valid_from_offsets: Vec<u32>,
    /// Flattened `dense_id`s activated at each epoch in `distinct_epochs`.
    pub valid_from_dense_ids: Vec<u32>,
    /// CSR row offsets (`len == distinct_epochs.len() + 1`) into `invalid_at_dense_ids`.
    pub invalid_at_offsets: Vec<u32>,
    /// Flattened `dense_id`s invalidated at each finite epoch in `distinct_epochs`.
    pub invalid_at_dense_ids: Vec<u32>,
    /// Sorted `dense_id`s alongside `(valid_from, invalid_at)` for $O(\log N)$ point lookup.
    pub sorted_windows: Vec<(u32, BiTemporalWindow)>,
    /// CSR row offsets (`len == receipts.len() + 1`) into `receipt_muc_flat`.
    pub receipt_muc_offsets: Vec<u32>,
    /// Flattened MUC witness `dense_id`s across all [`InvalidationReceipt`]s.
    pub receipt_muc_flat: Vec<u32>,
}

impl BiTemporalEpochCsr {
    /// Zero-copy CSR slice of `dense_id`s whose `valid_from == epoch`.
    pub fn facts_activated_at_epoch(&self, epoch: u32) -> &[u32] {
        let Ok(idx) = self.distinct_epochs.binary_search(&epoch) else {
            return &[];
        };
        let start = self.valid_from_offsets[idx] as usize;
        let end = self.valid_from_offsets[idx + 1] as usize;
        &self.valid_from_dense_ids[start..end]
    }

    /// Zero-copy CSR slice of `dense_id`s whose `invalid_at == epoch`.
    pub fn facts_invalidated_at_epoch(&self, epoch: u32) -> &[u32] {
        let Ok(idx) = self.distinct_epochs.binary_search(&epoch) else {
            return &[];
        };
        let start = self.invalid_at_offsets[idx] as usize;
        let end = self.invalid_at_offsets[idx + 1] as usize;
        &self.invalid_at_dense_ids[start..end]
    }

    /// Zero-copy CSR slice of `muc_fact_ids` for `receipt_index`.
    pub fn receipt_muc_slice(&self, receipt_index: usize) -> Option<&[u32]> {
        if receipt_index + 1 >= self.receipt_muc_offsets.len() {
            return None;
        }
        let start = self.receipt_muc_offsets[receipt_index] as usize;
        let end = self.receipt_muc_offsets[receipt_index + 1] as usize;
        self.receipt_muc_flat.get(start..end)
    }
}

impl ActiveEpochFilter for BiTemporalEpochCsr {
    fn is_active_at(&self, dense_id: u32, as_of_epoch: u32) -> bool {
        self.sorted_windows
            .binary_search_by_key(&dense_id, |&(id, _)| id)
            .ok()
            .is_some_and(|idx| self.sorted_windows[idx].1.is_active_at(as_of_epoch))
    }

    fn active_dense_ids_at(&self, as_of_epoch: u32) -> Vec<u32> {
        let upper_epoch_idx = self.distinct_epochs.partition_point(|&e| e <= as_of_epoch);
        if upper_epoch_idx == 0 {
            return Vec::new();
        }
        let activated_end = self.valid_from_offsets[upper_epoch_idx] as usize;
        let invalidated_end = self.invalid_at_offsets[upper_epoch_idx] as usize;
        let invalidated: HashSet<u32> = self.invalid_at_dense_ids[..invalidated_end]
            .iter()
            .copied()
            .collect();
        let mut active: Vec<u32> = self.valid_from_dense_ids[..activated_end]
            .iter()
            .copied()
            .filter(|id| !invalidated.contains(id))
            .collect();
        active.sort_unstable();
        active.dedup();
        active
    }
}

/// Ledger mutation or consistency-audit error for [`BiTemporalEpochTable`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BiTemporalError {
    DuplicateDenseId {
        dense_id: u32,
    },
    ReservedSentinelFactId {
        dense_id: u32,
    },
    NonMonotonicEpoch {
        latest_epoch: u32,
        attempted_epoch: u32,
    },
    ReservedSentinelEpoch {
        epoch: u32,
    },
    InvertedValidityWindow {
        valid_from: u32,
        invalid_at: u32,
    },
    InvalidDecayConfig {
        base_half_life_epochs: u32,
        eta_q16: u32,
    },
    InvalidConstraintPayload {
        dense_id: u32,
    },
    ComponentTooLarge {
        constraint_count: usize,
        max_allowed: usize,
    },
    ReadOnlyLegacyV1Ledger,
}

impl fmt::Display for BiTemporalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateDenseId { dense_id } => {
                write!(f, "duplicate dense_id {dense_id} in BiTemporalEpochTable")
            }
            Self::ReservedSentinelFactId { dense_id } => write!(
                f,
                "dense_id {dense_id} is reserved for NO_FACT_SENTINEL (u32::MAX)"
            ),
            Self::NonMonotonicEpoch {
                latest_epoch,
                attempted_epoch,
            } => write!(
                f,
                "non-monotonic epoch {attempted_epoch} < current latest_epoch {latest_epoch}"
            ),
            Self::ReservedSentinelEpoch { epoch } => write!(
                f,
                "epoch {epoch} is reserved for EPOCH_ACTIVE sentinel (u32::MAX)"
            ),
            Self::InvertedValidityWindow {
                valid_from,
                invalid_at,
            } => write!(
                f,
                "inverted bi-temporal validity window: valid_from ({valid_from}) > invalid_at ({invalid_at})"
            ),
            Self::InvalidDecayConfig {
                base_half_life_epochs,
                eta_q16,
            } => write!(
                f,
                "invalid DecayConfig: base_half_life_epochs={base_half_life_epochs}, eta_q16={eta_q16}"
            ),
            Self::InvalidConstraintPayload { dense_id } => write!(
                f,
                "invalid NaN or unknown operator flags in constraint payload for dense_id={dense_id}"
            ),
            Self::ComponentTooLarge {
                constraint_count,
                max_allowed,
            } => write!(
                f,
                "connected constraint component size {constraint_count} exceeds safety ceiling {max_allowed}"
            ),
            Self::ReadOnlyLegacyV1Ledger => write!(
                f,
                "legacy v1 decoded BiTemporalEpochTable lacks persisted constraints and is read-only"
            ),
        }
    }
}

impl std::error::Error for BiTemporalError {}

/// Fail-closed wire deserialization error for `TAG_BITEMPORAL_EPOCH = 22`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BiTemporalCodecError {
    Truncated {
        needed: usize,
        actual: usize,
    },
    BadMagic([u8; 4]),
    UnsupportedVersion(u16),
    UnknownHeaderFlags(u16),
    UnexpectedTag(u32),
    Crc32Mismatch {
        expected: u32,
        actual: u32,
    },
    LengthMismatch {
        expected: usize,
        actual: usize,
    },
    InvalidDecayConfig {
        base_half_life_epochs: u32,
        eta_q16: u32,
    },
    DuplicateDenseId {
        dense_id: u32,
    },
    ReservedSentinelEpoch {
        dense_id: u32,
        epoch: u32,
    },
    InvertedValidityWindow {
        dense_id: u32,
        valid_from: u32,
        invalid_at: u32,
    },
    EpochExceedsHeaderLatest {
        dense_id: u32,
        epoch: u32,
        latest_epoch: u32,
    },
    OmegaOutOfRange {
        dense_id: u32,
        omega_q16: u32,
    },
    InvalidRowMetadata {
        dense_id: u32,
        raw_meta: u32,
    },
    ActiveRowHasSuperseder {
        dense_id: u32,
        superseded_by: u32,
    },
    InvalidCsrOffsets,
    InvalidReceipt {
        receipt_index: usize,
    },
    InvalidVictimPolicy(u8),
    InvalidConstraintSection,
}

impl fmt::Display for BiTemporalCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated { needed, actual } => write!(
                f,
                "truncated TAG_BITEMPORAL_EPOCH payload: needed at least {needed} bytes, got {actual}"
            ),
            Self::BadMagic(m) => write!(f, "bad TAG_BITEMPORAL_EPOCH magic: {m:?}"),
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported TAG_BITEMPORAL_EPOCH wire version: {v}")
            }
            Self::UnknownHeaderFlags(fl) => {
                write!(f, "unknown TAG_BITEMPORAL_EPOCH header flags: 0x{fl:04x}")
            }
            Self::UnexpectedTag(tag) => write!(
                f,
                "unexpected section tag {tag} (expected TAG_BITEMPORAL_EPOCH = {TAG_BITEMPORAL_EPOCH})"
            ),
            Self::Crc32Mismatch { expected, actual } => write!(
                f,
                "TAG_BITEMPORAL_EPOCH CRC32 mismatch: expected 0x{expected:08x}, got 0x{actual:08x}"
            ),
            Self::LengthMismatch { expected, actual } => write!(
                f,
                "TAG_BITEMPORAL_EPOCH byte length mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidDecayConfig {
                base_half_life_epochs,
                eta_q16,
            } => write!(
                f,
                "invalid DecayConfig in header: base_half_life_epochs={base_half_life_epochs}, eta_q16={eta_q16}"
            ),
            Self::DuplicateDenseId { dense_id } => {
                write!(f, "duplicate dense_id {dense_id} in TAG_BITEMPORAL_EPOCH")
            }
            Self::ReservedSentinelEpoch { dense_id, epoch } => write!(
                f,
                "reserved sentinel epoch {epoch} used as finite timestamp on dense_id={dense_id}"
            ),
            Self::InvertedValidityWindow {
                dense_id,
                valid_from,
                invalid_at,
            } => write!(
                f,
                "inverted validity window [{valid_from}, {invalid_at}) on dense_id={dense_id}"
            ),
            Self::EpochExceedsHeaderLatest {
                dense_id,
                epoch,
                latest_epoch,
            } => write!(
                f,
                "row epoch {epoch} on dense_id={dense_id} exceeds header latest_epoch={latest_epoch}"
            ),
            Self::OmegaOutOfRange {
                dense_id,
                omega_q16,
            } => write!(
                f,
                "survival_omega_q16={omega_q16} exceeds Q16_ONE (65536) on dense_id={dense_id}"
            ),
            Self::InvalidRowMetadata { dense_id, raw_meta } => write!(
                f,
                "invalid packed row metadata 0x{raw_meta:08x} on dense_id={dense_id}"
            ),
            Self::ActiveRowHasSuperseder {
                dense_id,
                superseded_by,
            } => write!(
                f,
                "active row dense_id={dense_id} cannot carry superseded_by={superseded_by}"
            ),
            Self::InvalidCsrOffsets => {
                write!(f, "non-monotonic or out-of-bounds receipt CSR offsets")
            }
            Self::InvalidReceipt { receipt_index } => {
                write!(f, "invalid InvalidationReceipt at index {receipt_index}")
            }
            Self::InvalidVictimPolicy(raw) => {
                write!(f, "invalid VictimSelectionPolicy byte {raw}")
            }
            Self::InvalidConstraintSection => {
                write!(f, "invalid constraint CSR section in TAG_BITEMPORAL_EPOCH")
            }
        }
    }
}

impl std::error::Error for BiTemporalCodecError {}

#[derive(Clone, Debug, Default, PartialEq)]
struct FactConstraintBundle {
    atoms: Vec<TypedConstraintAtom>,
    diffs: Vec<DifferenceConstraint>,
    assertions: Vec<SymbolicAssertion>,
}

// ============================================================================
// Unbounded Deterministic Solver & QuickXplain MUC Extractor
// ============================================================================

#[inline]
fn units_compatible(u1: UnitDimension, u2: UnitDimension) -> bool {
    u1 == u2 || u1 == UnitDimension::Dimensionless || u2 == UnitDimension::Dimensionless
}

#[inline]
fn f32_fractional_half_ulp(v: f32) -> f64 {
    let a = v.abs();
    if !a.is_finite() || a == 0.0 || a.fract() == 0.0 {
        return 0.0;
    }
    let next = f32::from_bits(a.to_bits() + 1);
    0.5 * ((next as f64) - (a as f64))
}

fn check_single_atom_validity(atom: &TypedConstraintAtom) -> Option<UnsatWitness> {
    if atom.op() == ConstraintOp::DiffLe || atom.op() == ConstraintOp::Ne {
        return None;
    }
    let lo = atom.val_lo;
    let hi = atom.val_hi;
    let empty = lo > hi || (lo == hi && (atom.is_strict_lo() || atom.is_strict_hi()));
    if empty {
        Some(UnsatWitness {
            kind: UnsatKind::DisjointValueInterval {
                subj_hash32: atom.subj_hash32,
                prop_id: atom.prop_id,
                overlap_from_day: atom.valid_from_day,
                overlap_to_day: atom.valid_to_day,
            },
            witness_dense_ids: vec![atom.dense_id],
        })
    } else {
        None
    }
}

#[inline]
fn is_point_pinned_to(atom: &TypedConstraintAtom, target: f32) -> bool {
    atom.val_lo.is_finite()
        && atom.val_hi.is_finite()
        && !atom.is_strict_lo()
        && !atom.is_strict_hi()
        && atom.val_lo == target
        && atom.val_hi == target
}

#[inline]
fn intervals_disjoint(a: &TypedConstraintAtom, b: &TypedConstraintAtom) -> bool {
    let lo = a.val_lo.max(b.val_lo);
    let hi = a.val_hi.min(b.val_hi);

    if lo > hi {
        return true;
    }
    if lo == hi && lo.is_finite() {
        let strict_lo = if a.val_lo > b.val_lo {
            a.is_strict_lo()
        } else if b.val_lo > a.val_lo {
            b.is_strict_lo()
        } else {
            a.is_strict_lo() || b.is_strict_lo()
        };
        let strict_hi = if a.val_hi < b.val_hi {
            a.is_strict_hi()
        } else if b.val_hi < a.val_hi {
            b.is_strict_hi()
        } else {
            a.is_strict_hi() || b.is_strict_hi()
        };
        if strict_lo || strict_hi {
            return true;
        }
    }
    false
}

fn check_pair_functional_clash(
    a: &TypedConstraintAtom,
    b: &TypedConstraintAtom,
) -> Option<UnsatWitness> {
    if !a.is_single_valued() || !b.is_single_valued() {
        return None;
    }
    if a.op() == ConstraintOp::DiffLe || b.op() == ConstraintOp::DiffLe {
        return None;
    }
    if !units_compatible(a.unit(), b.unit()) {
        return None;
    }
    let ov_from = a.valid_from_day.max(b.valid_from_day);
    let ov_to = a.valid_to_day.min(b.valid_to_day);
    if ov_from > ov_to {
        return None;
    }

    let a_op = a.op();
    let b_op = b.op();
    let conflict = match (a_op == ConstraintOp::Ne, b_op == ConstraintOp::Ne) {
        (true, true) => false,
        (true, false) => is_point_pinned_to(b, a.val_lo),
        (false, true) => is_point_pinned_to(a, b.val_lo),
        (false, false) => intervals_disjoint(a, b),
    };

    if conflict {
        let mut ids = Vec::with_capacity(2);
        ids.push(a.dense_id);
        if b.dense_id != a.dense_id {
            ids.push(b.dense_id);
        }
        Some(UnsatWitness {
            kind: UnsatKind::DisjointValueInterval {
                subj_hash32: a.subj_hash32,
                prop_id: a.prop_id,
                overlap_from_day: ov_from,
                overlap_to_day: ov_to,
            },
            witness_dense_ids: ids,
        })
    } else {
        None
    }
}

fn intern_heap_var(
    vars: &mut Vec<u32>,
    var_units: &mut Vec<UnitDimension>,
    var_map: &mut HashMap<u32, usize>,
    key: u32,
) -> usize {
    if key == 0 {
        return 0;
    }
    if let Some(&idx) = var_map.get(&key) {
        return idx;
    }
    let idx = vars.len();
    vars.push(key);
    var_units.push(UnitDimension::Dimensionless);
    var_map.insert(key, idx);
    idx
}

fn bellman_ford_unbounded_at_day(
    edges: &[DiffEdge],
    num_vars: usize,
    probe_day: i16,
) -> Option<UnsatWitness> {
    let mut dist = vec![0.0f64; num_vars];
    let mut pred_node = vec![usize::MAX; num_vars];
    let mut pred_edge = vec![usize::MAX; num_vars];

    let mut has_strict_edge = false;
    let mut last_relaxed_node = usize::MAX;
    for iter in 0..num_vars {
        let mut changed = false;
        last_relaxed_node = usize::MAX;
        for (e_idx, e) in edges.iter().enumerate() {
            if probe_day < e.valid_from || probe_day > e.valid_to {
                continue;
            }
            if iter == 0 && e.strict < 0 {
                has_strict_edge = true;
            }
            let u = e.from;
            let v = e.to;
            let cand = dist[u] + (e.weight + e.half_ulp);
            let guard = cand.abs().max(dist[v].abs()) * F64_GUARD_REL;
            if cand + guard < dist[v] {
                dist[v] = cand;
                pred_node[v] = u;
                pred_edge[v] = e_idx;
                changed = true;
                last_relaxed_node = v;
            }
        }
        if !changed {
            last_relaxed_node = usize::MAX;
            break;
        }
    }

    if last_relaxed_node != usize::MAX {
        let mut anchor = last_relaxed_node;
        let mut valid_chain = true;
        for _ in 0..num_vars {
            let pn = pred_node[anchor];
            if pn == usize::MAX {
                valid_chain = false;
                break;
            }
            anchor = pn;
        }

        if valid_chain {
            let mut cycle_edges: Vec<usize> = Vec::with_capacity(num_vars);
            let mut visited_pos = vec![usize::MAX; num_vars];
            let mut cur = anchor;

            while cycle_edges.len() <= num_vars {
                if visited_pos[cur] != usize::MAX {
                    let start_pos = visited_pos[cur];
                    let slice = &cycle_edges[start_pos..];
                    let mut total_weight = 0.0f64;
                    let mut total_half_ulp = 0.0f64;
                    let mut max_abs = 0.0f64;
                    let mut ov_from = VALID_DAY_MIN;
                    let mut ov_to = VALID_DAY_MAX;
                    let mut ids: Vec<u32> = Vec::with_capacity(slice.len());

                    for &ei in slice.iter().rev() {
                        let edge = &edges[ei];
                        total_weight += edge.weight;
                        total_half_ulp += edge.half_ulp;
                        max_abs = max_abs.max(edge.weight.abs());
                        ov_from = ov_from.max(edge.valid_from);
                        ov_to = ov_to.min(edge.valid_to);
                        if !ids.contains(&edge.dense_id) {
                            ids.push(edge.dense_id);
                        }
                    }
                    if total_weight + total_half_ulp < -(max_abs * F64_GUARD_REL) {
                        return Some(UnsatWitness {
                            kind: UnsatKind::NegativeDifferenceCycle {
                                cycle_weight: total_weight,
                                overlap_from_day: ov_from,
                                overlap_to_day: ov_to,
                            },
                            witness_dense_ids: ids,
                        });
                    }
                    break;
                }
                visited_pos[cur] = cycle_edges.len();
                let pe = pred_edge[cur];
                let pn = pred_node[cur];
                if pe == usize::MAX || pn == usize::MAX {
                    break;
                }
                cycle_edges.push(pe);
                cur = pn;
            }
        }
    }

    if !has_strict_edge {
        return None;
    }

    for se in edges {
        if probe_day < se.valid_from || probe_day > se.valid_to || se.strict >= 0 {
            continue;
        }
        if se.from == se.to {
            if se.weight <= se.half_ulp {
                return Some(UnsatWitness {
                    kind: UnsatKind::NegativeDifferenceCycle {
                        cycle_weight: se.weight,
                        overlap_from_day: se.valid_from,
                        overlap_to_day: se.valid_to,
                    },
                    witness_dense_ids: vec![se.dense_id],
                });
            }
            continue;
        }

        let src = se.to;
        let dst = se.from;
        let mut s_dist = vec![f64::INFINITY; num_vars];
        let mut s_pred_node = vec![usize::MAX; num_vars];
        let mut s_pred_edge = vec![usize::MAX; num_vars];
        s_dist[src] = 0.0;

        for _ in 0..num_vars.saturating_sub(1) {
            let mut changed = false;
            for (e_idx, e) in edges.iter().enumerate() {
                if probe_day < e.valid_from || probe_day > e.valid_to {
                    continue;
                }
                let du = s_dist[e.from];
                if !du.is_finite() {
                    continue;
                }
                let cand = du + (e.weight + e.half_ulp);
                let dv = s_dist[e.to];
                let better = if !dv.is_finite() {
                    true
                } else {
                    let guard = cand.abs().max(dv.abs()) * F64_GUARD_REL;
                    cand + guard < dv
                };
                if better {
                    s_dist[e.to] = cand;
                    s_pred_node[e.to] = e.from;
                    s_pred_edge[e.to] = e_idx;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        if !s_dist[dst].is_finite() {
            continue;
        }

        let mut path_edges: Vec<usize> = Vec::with_capacity(num_vars);
        let mut cur = dst;
        let mut valid_path = true;
        while cur != src {
            if path_edges.len() >= num_vars {
                valid_path = false;
                break;
            }
            let pe = s_pred_edge[cur];
            let pn = s_pred_node[cur];
            if pe == usize::MAX || pn == usize::MAX {
                valid_path = false;
                break;
            }
            path_edges.push(pe);
            cur = pn;
        }
        if !valid_path {
            continue;
        }

        let mut total_weight = se.weight;
        let mut total_half_ulp = se.half_ulp;
        let mut max_abs = se.weight.abs();
        let mut ov_from = se.valid_from;
        let mut ov_to = se.valid_to;
        for &ei in path_edges.iter().rev() {
            let edge = &edges[ei];
            total_weight += edge.weight;
            total_half_ulp += edge.half_ulp;
            max_abs = max_abs.max(edge.weight.abs());
            ov_from = ov_from.max(edge.valid_from);
            ov_to = ov_to.min(edge.valid_to);
        }

        if total_weight <= total_half_ulp + (max_abs * F64_GUARD_REL) {
            let mut ids: Vec<u32> = Vec::with_capacity(path_edges.len() + 1);
            for &ei in path_edges.iter().rev() {
                let did = edges[ei].dense_id;
                if !ids.contains(&did) {
                    ids.push(did);
                }
            }
            if !ids.contains(&se.dense_id) {
                ids.push(se.dense_id);
            }
            return Some(UnsatWitness {
                kind: UnsatKind::NegativeDifferenceCycle {
                    cycle_weight: total_weight,
                    overlap_from_day: ov_from,
                    overlap_to_day: ov_to,
                },
                witness_dense_ids: ids,
            });
        }
    }

    None
}

#[inline]
fn canonical_f32(v: f32) -> f32 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    canonical_f32(v).to_bits()
}

#[derive(Clone, Copy, Debug)]
struct SweepLowerKey {
    val_lo: f32,
    strict_lo: bool,
    idx: usize,
}

impl PartialEq for SweepLowerKey {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for SweepLowerKey {}
impl PartialOrd for SweepLowerKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for SweepLowerKey {
    fn cmp(&self, other: &Self) -> Ordering {
        canonical_f32(self.val_lo)
            .total_cmp(&canonical_f32(other.val_lo))
            .then_with(|| self.strict_lo.cmp(&other.strict_lo))
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

#[derive(Clone, Copy, Debug)]
struct SweepUpperKey {
    val_hi: f32,
    strict_hi: bool,
    idx: usize,
}

impl PartialEq for SweepUpperKey {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for SweepUpperKey {}
impl PartialOrd for SweepUpperKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for SweepUpperKey {
    fn cmp(&self, other: &Self) -> Ordering {
        canonical_f32(self.val_hi)
            .total_cmp(&canonical_f32(other.val_hi))
            .then_with(|| (!self.strict_hi).cmp(&(!other.strict_hi)))
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

/// $O(K \log K)$ interval endpoint sweep finding any day `t` where a `Ne(v)`, a non-strict
/// `<= v` upper bound, and a non-strict `>= v` lower bound are simultaneously active.
type DayWitnessInterval = (i16, i16, u32);
type ValIntervalBuckets = HashMap<(u8, u32), Vec<DayWitnessInterval>>;

fn find_overlapping_triple_sweep(
    ne_intervals: &[DayWitnessInterval],
    up_intervals: &[DayWitnessInterval],
    lo_intervals: &[DayWitnessInterval],
    subj_hash32: u32,
    prop_id: u16,
) -> Option<UnsatWitness> {
    if ne_intervals.is_empty() || up_intervals.is_empty() || lo_intervals.is_empty() {
        return None;
    }

    // Event tuple: `(day, phase_0_start_1_end, kind_0_ne_1_up_2_lo, idx_in_kind)`
    let total_ivs = ne_intervals.len() + up_intervals.len() + lo_intervals.len();
    let mut events: Vec<(i32, u8, u8, usize)> = Vec::with_capacity(total_ivs * 2);
    for (idx, &(from_d, to_d, _)) in ne_intervals.iter().enumerate() {
        events.push((from_d as i32, 0, 0, idx));
        events.push((to_d as i32, 1, 0, idx));
    }
    for (idx, &(from_d, to_d, _)) in up_intervals.iter().enumerate() {
        events.push((from_d as i32, 0, 1, idx));
        events.push((to_d as i32, 1, 1, idx));
    }
    for (idx, &(from_d, to_d, _)) in lo_intervals.iter().enumerate() {
        events.push((from_d as i32, 0, 2, idx));
        events.push((to_d as i32, 1, 2, idx));
    }
    events.sort_unstable();

    let mut active_ne: BTreeSet<usize> = BTreeSet::new();
    let mut active_up: BTreeSet<usize> = BTreeSet::new();
    let mut active_lo: BTreeSet<usize> = BTreeSet::new();

    for (_day, phase, kind, idx) in events {
        if phase == 0 {
            match kind {
                0 => {
                    active_ne.insert(idx);
                }
                1 => {
                    active_up.insert(idx);
                }
                _ => {
                    active_lo.insert(idx);
                }
            }
            if let (Some(&ne_i), Some(&up_i), Some(&lo_i)) = (
                active_ne.iter().next(),
                active_up.iter().next(),
                active_lo.iter().next(),
            ) {
                let ne_iv = ne_intervals[ne_i];
                let up_iv = up_intervals[up_i];
                let lo_iv = lo_intervals[lo_i];
                let ov_from = ne_iv.0.max(up_iv.0).max(lo_iv.0);
                let ov_to = ne_iv.1.min(up_iv.1).min(lo_iv.1);
                debug_assert!(ov_from <= ov_to);
                let mut ids = vec![up_iv.2];
                if !ids.contains(&lo_iv.2) {
                    ids.push(lo_iv.2);
                }
                if !ids.contains(&ne_iv.2) {
                    ids.push(ne_iv.2);
                }
                return Some(UnsatWitness {
                    kind: UnsatKind::DisjointValueInterval {
                        subj_hash32,
                        prop_id,
                        overlap_from_day: ov_from,
                        overlap_to_day: ov_to,
                    },
                    witness_dense_ids: ids,
                });
            }
        } else {
            match kind {
                0 => {
                    active_ne.remove(&idx);
                }
                1 => {
                    active_up.remove(&idx);
                }
                _ => {
                    active_lo.remove(&idx);
                }
            }
        }
    }

    None
}

/// $O(G \log G)$ pairwise functional-clash and 3-way `Ne` point-pinch detector for large
/// single-attribute groups (`G > 64`), preventing $O(N^2)$ / $O(N^3)$ stalls on thousands of
/// compatible bounds (such as `1,024` `x != 10` + `1,024` `x <= 10`).
fn check_large_group_functional_clash(
    atoms: &[TypedConstraintAtom],
    group_order: &[usize],
    subj_hash32: u32,
    prop_id: u16,
) -> Option<UnsatWitness> {
    let mut sv_atoms: Vec<&TypedConstraintAtom> = Vec::with_capacity(group_order.len());
    let mut concrete_unit_mask: u8 = 0;
    for &ord_idx in group_order {
        let a = &atoms[ord_idx];
        if a.is_single_valued() && a.op() != ConstraintOp::DiffLe {
            let u = a.unit() as u8;
            if u != 0 {
                concrete_unit_mask |= 1 << u;
            }
            sv_atoms.push(a);
        }
    }
    if sv_atoms.len() < 2 {
        return None;
    }

    // Sub-pass A: 1D Helly interval + pinned-point-vs-Ne sweep per compatible unit slice.
    let mut unit_passes: Vec<u8> = Vec::with_capacity(7);
    if concrete_unit_mask == 0 {
        unit_passes.push(0);
    } else {
        for u in 1..=6u8 {
            if (concrete_unit_mask & (1 << u)) != 0 {
                unit_passes.push(u);
            }
        }
    }

    for target_u in unit_passes {
        let sub: Vec<&TypedConstraintAtom> = sv_atoms
            .iter()
            .copied()
            .filter(|a| {
                let u = a.unit() as u8;
                u == 0 || u == target_u
            })
            .collect();
        if sub.len() < 2 {
            continue;
        }
        let mut events: Vec<(i32, u8, usize)> = Vec::with_capacity(sub.len() * 2);
        for (i, a) in sub.iter().enumerate() {
            events.push((a.valid_from_day as i32, 0, i));
            events.push((a.valid_to_day as i32, 1, i));
        }
        events.sort_unstable();

        let mut active_lowers: BTreeSet<SweepLowerKey> = BTreeSet::new();
        let mut active_uppers: BTreeSet<SweepUpperKey> = BTreeSet::new();
        let mut active_ne: HashMap<u32, BTreeSet<usize>> = HashMap::new();
        let mut active_pinned: HashMap<u32, BTreeSet<usize>> = HashMap::new();

        for (_day, phase, i) in events {
            let a = sub[i];
            if phase == 0 {
                if a.op() == ConstraintOp::Ne {
                    if a.val_lo.is_finite() {
                        let v_bits = canonical_f32_bits(a.val_lo);
                        if let Some(pset) = active_pinned.get(&v_bits) {
                            if let Some(&p_idx) = pset.iter().next() {
                                let (first_i, second_i) =
                                    if p_idx < i { (p_idx, i) } else { (i, p_idx) };
                                if let Some(w) =
                                    check_pair_functional_clash(sub[first_i], sub[second_i])
                                {
                                    return Some(w);
                                }
                            }
                        }
                        active_ne.entry(v_bits).or_default().insert(i);
                    }
                } else {
                    active_lowers.insert(SweepLowerKey {
                        val_lo: a.val_lo,
                        strict_lo: a.is_strict_lo(),
                        idx: i,
                    });
                    active_uppers.insert(SweepUpperKey {
                        val_hi: a.val_hi,
                        strict_hi: a.is_strict_hi(),
                        idx: i,
                    });
                    if let (Some(l_max), Some(u_min)) = (
                        active_lowers.iter().next_back(),
                        active_uppers.iter().next(),
                    ) {
                        if l_max.idx != u_min.idx {
                            let (first_i, second_i) = if l_max.idx < u_min.idx {
                                (l_max.idx, u_min.idx)
                            } else {
                                (u_min.idx, l_max.idx)
                            };
                            if let Some(w) =
                                check_pair_functional_clash(sub[first_i], sub[second_i])
                            {
                                return Some(w);
                            }
                        }
                    }
                    if is_point_pinned_to(a, a.val_lo) {
                        let v_bits = canonical_f32_bits(a.val_lo);
                        if let Some(nset) = active_ne.get(&v_bits) {
                            if let Some(&n_idx) = nset.iter().next() {
                                let (first_i, second_i) =
                                    if n_idx < i { (n_idx, i) } else { (i, n_idx) };
                                if let Some(w) =
                                    check_pair_functional_clash(sub[first_i], sub[second_i])
                                {
                                    return Some(w);
                                }
                            }
                        }
                        active_pinned.entry(v_bits).or_default().insert(i);
                    }
                }
            } else if a.op() == ConstraintOp::Ne {
                if a.val_lo.is_finite() {
                    let v_bits = canonical_f32_bits(a.val_lo);
                    if let Some(nset) = active_ne.get_mut(&v_bits) {
                        nset.remove(&i);
                        if nset.is_empty() {
                            active_ne.remove(&v_bits);
                        }
                    }
                }
            } else {
                active_lowers.remove(&SweepLowerKey {
                    val_lo: a.val_lo,
                    strict_lo: a.is_strict_lo(),
                    idx: i,
                });
                active_uppers.remove(&SweepUpperKey {
                    val_hi: a.val_hi,
                    strict_hi: a.is_strict_hi(),
                    idx: i,
                });
                if is_point_pinned_to(a, a.val_lo) {
                    let v_bits = canonical_f32_bits(a.val_lo);
                    if let Some(pset) = active_pinned.get_mut(&v_bits) {
                        pset.remove(&i);
                        if pset.is_empty() {
                            active_pinned.remove(&v_bits);
                        }
                    }
                }
            }
        }
    }

    if sv_atoms.len() < 3 {
        return None;
    }

    // Sub-pass B: Bucketed + interval-deduplicated 3-way `Ne` point-pinch (`!= v`, `<= v`, `>= v`).
    let mut ne_by_val: ValIntervalBuckets = HashMap::new();
    let mut seen_ne: HashSet<(u8, u32, i16, i16)> = HashSet::new();
    let mut candidate_v_bits: HashSet<u32> = HashSet::new();
    let mut ne_keys_order: Vec<(u8, u32)> = Vec::new();

    for &a in &sv_atoms {
        if a.op() == ConstraintOp::Ne && a.val_lo.is_finite() {
            let u_id = a.unit() as u8;
            let v_bits = canonical_f32_bits(a.val_lo);
            candidate_v_bits.insert(v_bits);
            if seen_ne.insert((u_id, v_bits, a.valid_from_day, a.valid_to_day)) {
                let entry = ne_by_val.entry((u_id, v_bits)).or_insert_with(|| {
                    ne_keys_order.push((u_id, v_bits));
                    Vec::new()
                });
                entry.push((a.valid_from_day, a.valid_to_day, a.dense_id));
            }
        }
    }
    if ne_keys_order.is_empty() {
        return None;
    }

    let mut upper_by_val: ValIntervalBuckets = HashMap::new();
    let mut lower_by_val: ValIntervalBuckets = HashMap::new();
    let mut seen_up: HashSet<(u8, u32, i16, i16)> = HashSet::new();
    let mut seen_lo: HashSet<(u8, u32, i16, i16)> = HashSet::new();

    for &a in &sv_atoms {
        if a.op() == ConstraintOp::Ne {
            continue;
        }
        let u_id = a.unit() as u8;
        if !a.is_strict_hi() && a.val_hi.is_finite() {
            let v_bits = canonical_f32_bits(a.val_hi);
            if candidate_v_bits.contains(&v_bits)
                && seen_up.insert((u_id, v_bits, a.valid_from_day, a.valid_to_day))
            {
                upper_by_val.entry((u_id, v_bits)).or_default().push((
                    a.valid_from_day,
                    a.valid_to_day,
                    a.dense_id,
                ));
            }
        }
        if !a.is_strict_lo() && a.val_lo.is_finite() {
            let v_bits = canonical_f32_bits(a.val_lo);
            if candidate_v_bits.contains(&v_bits)
                && seen_lo.insert((u_id, v_bits, a.valid_from_day, a.valid_to_day))
            {
                lower_by_val.entry((u_id, v_bits)).or_default().push((
                    a.valid_from_day,
                    a.valid_to_day,
                    a.dense_id,
                ));
            }
        }
    }

    for (ne_unit, v_bits) in ne_keys_order {
        let ne_ivs = &ne_by_val[&(ne_unit, v_bits)];
        if ne_unit == 0 {
            // Dimensionless `Ne(v)` is compatible with upper/lower bounds of any unit (0..=6).
            let has_up = (0..=6u8).any(|u| upper_by_val.contains_key(&(u, v_bits)));
            let has_lo = (0..=6u8).any(|u| lower_by_val.contains_key(&(u, v_bits)));
            if !has_up || !has_lo {
                continue;
            }
            let mut up_merged = Vec::new();
            let mut lo_merged = Vec::new();
            for u in 0..=6u8 {
                if let Some(v) = upper_by_val.get(&(u, v_bits)) {
                    up_merged.extend_from_slice(v);
                }
                if let Some(v) = lower_by_val.get(&(u, v_bits)) {
                    lo_merged.extend_from_slice(v);
                }
            }
            if let Some(w) =
                find_overlapping_triple_sweep(ne_ivs, &up_merged, &lo_merged, subj_hash32, prop_id)
            {
                return Some(w);
            }
        } else {
            // Concrete `Ne(v)` is compatible with `{0 (Dimensionless), ne_unit}`.
            let up_exact = upper_by_val.get(&(ne_unit, v_bits));
            let up_dim = upper_by_val.get(&(0, v_bits));
            if up_exact.is_none() && up_dim.is_none() {
                continue;
            }
            let lo_exact = lower_by_val.get(&(ne_unit, v_bits));
            let lo_dim = lower_by_val.get(&(0, v_bits));
            if lo_exact.is_none() && lo_dim.is_none() {
                continue;
            }
            if up_dim.is_none() && lo_dim.is_none() {
                // Zero-copy fast path when only exact unit is present!
                if let Some(w) = find_overlapping_triple_sweep(
                    ne_ivs,
                    up_exact.unwrap(),
                    lo_exact.unwrap(),
                    subj_hash32,
                    prop_id,
                ) {
                    return Some(w);
                }
            } else {
                let mut up_merged = Vec::new();
                if let Some(v) = up_exact {
                    up_merged.extend_from_slice(v);
                }
                if let Some(v) = up_dim {
                    up_merged.extend_from_slice(v);
                }
                let mut lo_merged = Vec::new();
                if let Some(v) = lo_exact {
                    lo_merged.extend_from_slice(v);
                }
                if let Some(v) = lo_dim {
                    lo_merged.extend_from_slice(v);
                }
                if let Some(w) = find_overlapping_triple_sweep(
                    ne_ivs,
                    &up_merged,
                    &lo_merged,
                    subj_hash32,
                    prop_id,
                ) {
                    return Some(w);
                }
            }
        }
    }

    None
}

/// Exact heap-backed numeric interval & Bellman-Ford difference-constraint solver without the
/// 256-constraint micro-solver truncation limit.
fn check_unbounded_numeric_satisfiability(
    atoms: &[TypedConstraintAtom],
    diff_edges: &[DifferenceConstraint],
) -> SatResult {
    let mut has_inline_diff = false;
    for atom in atoms {
        if atom.op() == ConstraintOp::DiffLe {
            has_inline_diff = true;
        } else if let Some(w) = check_single_atom_validity(atom) {
            return SatResult::Unsat(w);
        }
    }

    let mut order: Vec<usize> = (0..atoms.len()).collect();
    order.sort_by_key(|&idx| {
        let a = &atoms[idx];
        (a.subj_hash32, a.prop_id, a.valid_from_day)
    });

    let mut group_start = 0usize;
    while group_start < order.len() {
        let first = &atoms[order[group_start]];
        let key = (first.subj_hash32, first.prop_id);
        let mut group_end = group_start + 1;
        while group_end < order.len() {
            let cur = &atoms[order[group_end]];
            if (cur.subj_hash32, cur.prop_id) != key {
                break;
            }
            group_end += 1;
        }

        if group_end - group_start <= 64 {
            for p in group_start..group_end {
                let a = &atoms[order[p]];
                for &q_ord in &order[(p + 1)..group_end] {
                    let b = &atoms[q_ord];
                    if b.valid_from_day > a.valid_to_day {
                        break;
                    }
                    if let Some(witness) = check_pair_functional_clash(a, b) {
                        return SatResult::Unsat(witness);
                    }
                }
            }

            if group_end - group_start >= 3 {
                for ne_idx in group_start..group_end {
                    let ne_atom = &atoms[order[ne_idx]];
                    if ne_atom.op() == ConstraintOp::Ne
                        && ne_atom.is_single_valued()
                        && ne_atom.val_lo.is_finite()
                    {
                        let target = ne_atom.val_lo;
                        for u_idx in group_start..group_end {
                            let upper = &atoms[order[u_idx]];
                            if u_idx != ne_idx
                                && upper.is_single_valued()
                                && upper.op() != ConstraintOp::Ne
                                && upper.op() != ConstraintOp::DiffLe
                                && !upper.is_strict_hi()
                                && units_compatible(ne_atom.unit(), upper.unit())
                                && upper.val_hi == target
                            {
                                for l_idx in group_start..group_end {
                                    let lower = &atoms[order[l_idx]];
                                    if l_idx != ne_idx
                                        && l_idx != u_idx
                                        && lower.is_single_valued()
                                        && lower.op() != ConstraintOp::Ne
                                        && lower.op() != ConstraintOp::DiffLe
                                        && !lower.is_strict_lo()
                                        && units_compatible(ne_atom.unit(), lower.unit())
                                        && lower.val_lo == target
                                    {
                                        let ov_from = ne_atom
                                            .valid_from_day
                                            .max(upper.valid_from_day)
                                            .max(lower.valid_from_day);
                                        let ov_to = ne_atom
                                            .valid_to_day
                                            .min(upper.valid_to_day)
                                            .min(lower.valid_to_day);
                                        if ov_from <= ov_to {
                                            let mut ids = vec![upper.dense_id];
                                            if !ids.contains(&lower.dense_id) {
                                                ids.push(lower.dense_id);
                                            }
                                            if !ids.contains(&ne_atom.dense_id) {
                                                ids.push(ne_atom.dense_id);
                                            }
                                            return SatResult::Unsat(UnsatWitness {
                                                kind: UnsatKind::DisjointValueInterval {
                                                    subj_hash32: key.0,
                                                    prop_id: key.1,
                                                    overlap_from_day: ov_from,
                                                    overlap_to_day: ov_to,
                                                },
                                                witness_dense_ids: ids,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else if let Some(witness) =
            check_large_group_functional_clash(atoms, &order[group_start..group_end], key.0, key.1)
        {
            return SatResult::Unsat(witness);
        }

        group_start = group_end;
    }

    if diff_edges.is_empty() && !has_inline_diff {
        return SatResult::Sat;
    }

    let mut vars: Vec<u32> = vec![0];
    let mut var_units: Vec<UnitDimension> = vec![UnitDimension::Dimensionless];
    let mut var_map: HashMap<u32, usize> = HashMap::new();
    var_map.insert(0, 0);
    let mut edges: Vec<DiffEdge> = Vec::with_capacity(diff_edges.len() + atoms.len());

    for dc in diff_edges {
        if !dc.max_diff.is_finite() {
            continue;
        }
        let u_key = dc.var_u & SAFE_HASH30_MASK;
        let v_key = dc.var_v & SAFE_HASH30_MASK;
        let u_node = intern_heap_var(&mut vars, &mut var_units, &mut var_map, u_key);
        let v_node = intern_heap_var(&mut vars, &mut var_units, &mut var_map, v_key);
        edges.push(DiffEdge {
            from: v_node,
            to: u_node,
            weight: dc.max_diff as f64,
            half_ulp: f32_fractional_half_ulp(dc.max_diff),
            strict: 0,
            dense_id: dc.dense_id,
            valid_from: dc.valid_from_day,
            valid_to: dc.valid_to_day,
        });
    }

    for atom in atoms {
        if atom.op() == ConstraintOp::DiffLe {
            if !atom.val_hi.is_finite() {
                continue;
            }
            let u_key = difference_var_key(atom.subj_hash32, atom.prop_id);
            let Some(raw_v) = atom.diff_rhs_var_hash32() else {
                continue;
            };
            let v_key = if atom.prop_id == 0 {
                raw_v
            } else {
                difference_var_key(raw_v, atom.prop_id)
            };
            let u_node = intern_heap_var(&mut vars, &mut var_units, &mut var_map, u_key);
            let v_node = intern_heap_var(&mut vars, &mut var_units, &mut var_map, v_key);
            let dim = atom.unit();
            if !units_compatible(var_units[u_node], dim)
                || !units_compatible(var_units[v_node], dim)
            {
                continue;
            }
            if dim != UnitDimension::Dimensionless {
                if var_units[u_node] == UnitDimension::Dimensionless {
                    var_units[u_node] = dim;
                }
                if var_units[v_node] == UnitDimension::Dimensionless {
                    var_units[v_node] = dim;
                }
            }
            edges.push(DiffEdge {
                from: v_node,
                to: u_node,
                weight: atom.val_hi as f64,
                half_ulp: f32_fractional_half_ulp(atom.val_hi),
                strict: if atom.is_strict_hi() { -1 } else { 0 },
                dense_id: atom.dense_id,
                valid_from: atom.valid_from_day,
                valid_to: atom.valid_to_day,
            });
        }
    }

    if edges.is_empty() {
        return SatResult::Sat;
    }

    for atom in atoms {
        if matches!(atom.op(), ConstraintOp::DiffLe | ConstraintOp::Ne) {
            continue;
        }
        let key_exact = difference_var_key(atom.subj_hash32, atom.prop_id);
        let Some(&u_node) = var_map.get(&key_exact) else {
            continue;
        };
        if !units_compatible(var_units[u_node], atom.unit()) {
            continue;
        }
        if atom.val_hi.is_finite() {
            edges.push(DiffEdge {
                from: 0,
                to: u_node,
                weight: atom.val_hi as f64,
                half_ulp: f32_fractional_half_ulp(atom.val_hi),
                strict: if atom.is_strict_hi() { -1 } else { 0 },
                dense_id: atom.dense_id,
                valid_from: atom.valid_from_day,
                valid_to: atom.valid_to_day,
            });
        }
        if atom.val_lo.is_finite() {
            edges.push(DiffEdge {
                from: u_node,
                to: 0,
                weight: -(atom.val_lo as f64),
                half_ulp: f32_fractional_half_ulp(atom.val_lo),
                strict: if atom.is_strict_lo() { -1 } else { 0 },
                dense_id: atom.dense_id,
                valid_from: atom.valid_from_day,
                valid_to: atom.valid_to_day,
            });
        }
    }

    let mut probe_days = Vec::new();
    let mut seen_days = HashSet::new();
    for e in &edges {
        if seen_days.insert(e.valid_from) {
            probe_days.push(e.valid_from);
        }
    }

    for day in probe_days {
        if let Some(witness) = bellman_ford_unbounded_at_day(&edges, vars.len(), day) {
            return SatResult::Unsat(witness);
        }
    }

    let excluded: Vec<(usize, TypedConstraintAtom)> = atoms
        .iter()
        .filter(|a| a.op() == ConstraintOp::Ne)
        .filter_map(|a| Some((*var_map.get(&difference_var_key(a.subj_hash32, a.prop_id))?, *a)))
        .filter(|&(node, a)| units_compatible(var_units[node], a.unit()))
        .collect();
    match excluded_point_witness(&edges, vars.len(), &excluded) {
        Some(witness) => SatResult::Unsat(witness),
        None => SatResult::Sat,
    }
}

/// Dispatch numeric satisfiability check to `< 10µs` stack fast-path (`<= 256`) or exact
/// heap-backed solver (`> 256`), failing closed above [`MAX_COMPONENT_CONSTRAINTS`].
fn eval_numeric_component_sat(
    atoms: &[TypedConstraintAtom],
    diffs: &[DifferenceConstraint],
) -> Result<SatResult, BiTemporalError> {
    let total = atoms.len().saturating_add(diffs.len());
    if total > MAX_COMPONENT_CONSTRAINTS {
        return Err(BiTemporalError::ComponentTooLarge {
            constraint_count: total,
            max_allowed: MAX_COMPONENT_CONSTRAINTS,
        });
    }
    if atoms.is_empty() && diffs.is_empty() {
        return Ok(SatResult::Sat);
    }
    if atoms.len() <= MAX_NEIGHBORHOOD_ATOMS && diffs.len() <= MAX_NEIGHBORHOOD_ATOMS {
        Ok(check_neighborhood_satisfiability(atoms, diffs))
    } else {
        Ok(check_unbounded_numeric_satisfiability(atoms, diffs))
    }
}

/// Evaluate symbolic key-value and polarity assertions in their strictly disjoint
/// `(ConstraintNamespace, subj_hash32, prop_id)` domain.
fn eval_symbolic_entries_sat(
    entries: &[SymbolicEntry],
    prefer_anchor: Option<u32>,
) -> Result<SatResult, BiTemporalError> {
    if entries.is_empty() {
        return Ok(SatResult::Sat);
    }
    let mut sorted = entries.to_vec();
    sorted.sort_unstable_by_key(|e| (e.assertion.domain_key(), e.dense_id));

    let mut start = 0usize;
    while start < sorted.len() {
        let key = sorted[start].assertion.domain_key();
        let mut end = start + 1;
        while end < sorted.len() && sorted[end].assertion.domain_key() == key {
            end += 1;
        }
        let bucket_len = end - start;
        if bucket_len > MAX_COMPONENT_CONSTRAINTS {
            return Err(BiTemporalError::ComponentTooLarge {
                constraint_count: bucket_len,
                max_allowed: MAX_COMPONENT_CONSTRAINTS,
            });
        }
        let group = &sorted[start..end];

        // 1. Check single-fact self-contradiction inside this bucket first.
        for pair in group.windows(2) {
            if pair[0].dense_id == pair[1].dense_id
                && pair[0].assertion.raw_value() != pair[1].assertion.raw_value()
            {
                return Ok(SatResult::Unsat(UnsatWitness {
                    kind: UnsatKind::DisjointValueInterval {
                        subj_hash32: key.1,
                        prop_id: key.2,
                        overlap_from_day: VALID_DAY_MIN,
                        overlap_to_day: VALID_DAY_MAX,
                    },
                    witness_dense_ids: vec![pair[0].dense_id],
                }));
            }
        }

        // 2. If `prefer_anchor` is present in this bucket, test conflicts against `prefer_anchor`
        //    first in ascending `dense_id` order.
        if let Some(anchor_id) = prefer_anchor {
            if let Some(anchor_entry) = group.iter().find(|e| e.dense_id == anchor_id) {
                let anchor_val = anchor_entry.assertion.raw_value();
                for other in group {
                    if other.dense_id != anchor_id && other.assertion.raw_value() != anchor_val {
                        let mut ids = vec![other.dense_id, anchor_id];
                        ids.sort_unstable();
                        return Ok(SatResult::Unsat(UnsatWitness {
                            kind: UnsatKind::DisjointValueInterval {
                                subj_hash32: key.1,
                                prop_id: key.2,
                                overlap_from_day: VALID_DAY_MIN,
                                overlap_to_day: VALID_DAY_MAX,
                            },
                            witness_dense_ids: ids,
                        }));
                    }
                }
            }
        }

        // 3. General cross-fact clash inside this bucket.
        let first = group[0];
        let first_val = first.assertion.raw_value();
        for other in &group[1..] {
            if other.assertion.raw_value() != first_val {
                let mut ids = vec![first.dense_id, other.dense_id];
                ids.sort_unstable();
                ids.dedup();
                return Ok(SatResult::Unsat(UnsatWitness {
                    kind: UnsatKind::DisjointValueInterval {
                        subj_hash32: key.1,
                        prop_id: key.2,
                        overlap_from_day: VALID_DAY_MIN,
                        overlap_to_day: VALID_DAY_MAX,
                    },
                    witness_dense_ids: ids,
                }));
            }
        }

        start = end;
    }

    Ok(SatResult::Sat)
}

fn filter_numeric_by_id_set(
    atoms: &[TypedConstraintAtom],
    diffs: &[DifferenceConstraint],
    keep: &HashSet<u32>,
) -> (Vec<TypedConstraintAtom>, Vec<DifferenceConstraint>) {
    let sub_a = atoms
        .iter()
        .copied()
        .filter(|a| keep.contains(&a.dense_id))
        .collect();
    let sub_d = diffs
        .iter()
        .copied()
        .filter(|d| keep.contains(&d.dense_id))
        .collect();
    (sub_a, sub_d)
}

/// QuickXplain recursive binary-search conflict minimizer ($O(k \log(N / k))$ solver calls).
/// Elements earlier in `candidates` have higher preference to remain in the extracted MUC.
fn quickxplain_rec(
    atoms: &[TypedConstraintAtom],
    diffs: &[DifferenceConstraint],
    background: &HashSet<u32>,
    delta_non_empty: bool,
    candidates: &[u32],
) -> Result<Vec<u32>, BiTemporalError> {
    if delta_non_empty {
        let (ba, bd) = filter_numeric_by_id_set(atoms, diffs, background);
        if eval_numeric_component_sat(&ba, &bd)?.is_unsat() {
            return Ok(Vec::new());
        }
    }
    if candidates.len() <= 1 {
        return Ok(candidates.to_vec());
    }

    let mid = candidates.len() / 2;
    let (c1, c2) = candidates.split_at(mid);

    let mut bg_with_c1 = background.clone();
    bg_with_c1.extend(c1.iter().copied());
    let d2 = quickxplain_rec(atoms, diffs, &bg_with_c1, !c1.is_empty(), c2)?;

    let mut bg_with_d2 = background.clone();
    bg_with_d2.extend(d2.iter().copied());
    let d1 = quickxplain_rec(atoms, diffs, &bg_with_d2, !d2.is_empty(), c1)?;

    let mut out = Vec::with_capacity(d1.len() + d2.len());
    out.extend_from_slice(&d1);
    out.extend_from_slice(&d2);
    Ok(out)
}

fn verify_unbounded_numeric_muc(
    muc_ids: &[u32],
    atoms: &[TypedConstraintAtom],
    diffs: &[DifferenceConstraint],
) -> Result<bool, BiTemporalError> {
    if muc_ids.is_empty() {
        return Ok(false);
    }
    let full_set: HashSet<u32> = muc_ids.iter().copied().collect();
    let (ca, cd) = filter_numeric_by_id_set(atoms, diffs, &full_set);
    if eval_numeric_component_sat(&ca, &cd)?.is_sat() {
        return Ok(false);
    }
    for &drop_id in muc_ids {
        let mut reduced = full_set.clone();
        reduced.remove(&drop_id);
        let (ra, rd) = filter_numeric_by_id_set(atoms, diffs, &reduced);
        if eval_numeric_component_sat(&ra, &rd)?.is_unsat() {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Extract a certified 1-minimal [`MinimalUnsatCore`] from an arbitrary-size numeric component
/// (up to [`MAX_COMPONENT_CONSTRAINTS`]), preferring cores containing `anchor_id`.
fn extract_numeric_muc_for_anchor(
    atoms: &[TypedConstraintAtom],
    diffs: &[DifferenceConstraint],
    anchor_id: u32,
) -> Result<Option<MinimalUnsatCore>, BiTemporalError> {
    let initial_witness = match eval_numeric_component_sat(atoms, diffs)? {
        SatResult::Sat => return Ok(None),
        SatResult::Unsat(w) => w,
    };

    // Fast witness tightening: if `initial_witness.witness_dense_ids` already contains `anchor_id`
    // and is UNSAT on its own (e.g. a 2-atom interval clash or 3-edge Bellman-Ford cycle inside a
    // 1,000-edge component), start minimization directly from those witness IDs!
    let mut seed_ids: Vec<u32> = initial_witness.witness_dense_ids.clone();
    seed_ids.sort_unstable();
    seed_ids.dedup();

    let use_seed = if seed_ids.contains(&anchor_id) {
        let seed_set: HashSet<u32> = seed_ids.iter().copied().collect();
        let (sa, sd) = filter_numeric_by_id_set(atoms, diffs, &seed_set);
        eval_numeric_component_sat(&sa, &sd)?.is_unsat()
    } else {
        false
    };

    let mut ordered_candidates: Vec<u32> = if use_seed {
        seed_ids
    } else {
        let mut all_ids_set = HashSet::new();
        for a in atoms {
            all_ids_set.insert(a.dense_id);
        }
        for d in diffs {
            all_ids_set.insert(d.dense_id);
        }
        let mut all_ids: Vec<u32> = all_ids_set.into_iter().collect();
        all_ids.sort_unstable();
        all_ids
    };

    // Place `anchor_id` at index 0 so QuickXplain strictly prefers retaining `anchor_id`.
    if let Some(pos) = ordered_candidates.iter().position(|&id| id == anchor_id) {
        ordered_candidates.remove(pos);
        ordered_candidates.insert(0, anchor_id);
    }

    let empty_bg = HashSet::new();
    let mut core_ids = quickxplain_rec(atoms, diffs, &empty_bg, false, &ordered_candidates)?;
    core_ids.sort_unstable();
    core_ids.dedup();

    let core_set: HashSet<u32> = core_ids.iter().copied().collect();
    let (final_a, final_d) = filter_numeric_by_id_set(atoms, diffs, &core_set);
    let final_kind = match eval_numeric_component_sat(&final_a, &final_d)? {
        SatResult::Unsat(w) => w.kind,
        SatResult::Sat => initial_witness.kind,
    };
    let verified = verify_unbounded_numeric_muc(&core_ids, &final_a, &final_d)?;

    Ok(Some(MinimalUnsatCore {
        dense_ids: core_ids,
        kind: final_kind,
        verified_minimal: verified,
    }))
}

#[inline]
fn diff_atom_var_keys(atom: &TypedConstraintAtom) -> Option<(u32, u32)> {
    let raw_v = atom.diff_rhs_var_hash32()?;
    let u = difference_var_key(atom.subj_hash32, atom.prop_id);
    let v = if atom.prop_id == 0 {
        raw_v
    } else {
        difference_var_key(raw_v, atom.prop_id)
    };
    Some((u, v))
}

struct Dsu {
    parent: Vec<usize>,
}

impl Dsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
}

fn intern_dsu_key(map: &mut HashMap<u32, usize>, dsu: &mut Dsu, key: u32) -> usize {
    if let Some(&idx) = map.get(&key) {
        idx
    } else {
        let idx = dsu.parent.len();
        dsu.parent.push(idx);
        map.insert(key, idx);
        idx
    }
}

/// Linear-time $O(N \alpha(N))$ connected numeric neighborhood extraction via Union-Find,
/// replacing quadratic fixed-point iteration on deep difference-constraint chains.
fn select_connected_numeric_neighborhood(
    target_atoms: &[TypedConstraintAtom],
    target_diffs: &[DifferenceConstraint],
    existing_atoms: &[TypedConstraintAtom],
    existing_diffs: &[DifferenceConstraint],
) -> (Vec<TypedConstraintAtom>, Vec<DifferenceConstraint>) {
    let mut attr_keys: HashSet<(u32, u16)> = HashSet::with_capacity(target_atoms.len());
    let mut seed_var_nodes: Vec<usize> =
        Vec::with_capacity((target_atoms.len() + target_diffs.len()) * 2);
    let mut key_to_dsu: HashMap<u32, usize> = HashMap::new();
    let mut dsu = Dsu::new(0);

    for a in target_atoms {
        if let Some((u, v)) = diff_atom_var_keys(a) {
            let nu = intern_dsu_key(&mut key_to_dsu, &mut dsu, u);
            let nv = intern_dsu_key(&mut key_to_dsu, &mut dsu, v);
            dsu.union(nu, nv);
            seed_var_nodes.push(nu);
        } else {
            attr_keys.insert((a.subj_hash32, a.prop_id));
            let k = difference_var_key(a.subj_hash32, a.prop_id);
            let nk = intern_dsu_key(&mut key_to_dsu, &mut dsu, k);
            seed_var_nodes.push(nk);
        }
    }
    for d in target_diffs {
        let u = d.var_u & SAFE_HASH30_MASK;
        let v = d.var_v & SAFE_HASH30_MASK;
        let nu = intern_dsu_key(&mut key_to_dsu, &mut dsu, u);
        let nv = intern_dsu_key(&mut key_to_dsu, &mut dsu, v);
        dsu.union(nu, nv);
        seed_var_nodes.push(nu);
    }

    for d in existing_diffs {
        let u = d.var_u & SAFE_HASH30_MASK;
        let v = d.var_v & SAFE_HASH30_MASK;
        let nu = intern_dsu_key(&mut key_to_dsu, &mut dsu, u);
        let nv = intern_dsu_key(&mut key_to_dsu, &mut dsu, v);
        dsu.union(nu, nv);
    }
    for a in existing_atoms {
        if let Some((u, v)) = diff_atom_var_keys(a) {
            let nu = intern_dsu_key(&mut key_to_dsu, &mut dsu, u);
            let nv = intern_dsu_key(&mut key_to_dsu, &mut dsu, v);
            dsu.union(nu, nv);
        }
    }

    let mut target_roots: HashSet<usize> = HashSet::with_capacity(seed_var_nodes.len());
    for node in seed_var_nodes {
        target_roots.insert(dsu.find(node));
    }

    let rel_atoms: Vec<TypedConstraintAtom> = existing_atoms
        .iter()
        .copied()
        .filter(|a| {
            if let Some((u, v)) = diff_atom_var_keys(a) {
                let in_u = key_to_dsu
                    .get(&u)
                    .copied()
                    .is_some_and(|nu| target_roots.contains(&dsu.find(nu)));
                let in_v = key_to_dsu
                    .get(&v)
                    .copied()
                    .is_some_and(|nv| target_roots.contains(&dsu.find(nv)));
                in_u || in_v
            } else {
                attr_keys.contains(&(a.subj_hash32, a.prop_id))
                    || key_to_dsu
                        .get(&difference_var_key(a.subj_hash32, a.prop_id))
                        .copied()
                        .is_some_and(|nk| target_roots.contains(&dsu.find(nk)))
            }
        })
        .collect();

    let rel_diffs: Vec<DifferenceConstraint> = existing_diffs
        .iter()
        .copied()
        .filter(|d| {
            let u = d.var_u & SAFE_HASH30_MASK;
            let v = d.var_v & SAFE_HASH30_MASK;
            let in_u = key_to_dsu
                .get(&u)
                .copied()
                .is_some_and(|nu| target_roots.contains(&dsu.find(nu)));
            let in_v = key_to_dsu
                .get(&v)
                .copied()
                .is_some_and(|nv| target_roots.contains(&dsu.find(nv)));
            in_u || in_v
        })
        .collect();

    (rel_atoms, rel_diffs)
}

/// Undo checkpoint ensuring atomic rollback on fail-closed ingestion errors.
struct LedgerUndoCheckpoint {
    prev_epoch: u32,
    prev_rows_len: usize,
    prev_receipts_len: usize,
    prev_skips_len: usize,
    mutated_rows: Vec<(usize, BiTemporalEpochRow)>,
}

/// Bi-Temporal Epoch Ledger integrating half-open `` `[valid_from, invalid_at)` `` CSR epoch
/// tracking, Q16.16 fixed-point inertia decay, and Babelea Sigma MUC-driven non-destructive
/// auto-invalidation.
#[derive(Clone, Debug, PartialEq)]
pub struct BiTemporalEpochTable {
    rows: Vec<BiTemporalEpochRow>,
    id_to_slot: HashMap<u32, usize>,
    constraints: Vec<FactConstraintBundle>,
    receipts: Vec<InvalidationReceipt>,
    activation_skips: Vec<ScheduledActivationSkip>,
    latest_epoch: u32,
    decay_config: DecayConfig,
    victim_policy: VictimSelectionPolicy,
    read_only_v1: bool,
}

impl Default for BiTemporalEpochTable {
    fn default() -> Self {
        Self::new()
    }
}

impl BiTemporalEpochTable {
    /// Create an empty [`BiTemporalEpochTable`] with default [`DecayConfig`] and
    /// [`VictimSelectionPolicy::OlderEpochFirst`].
    pub fn new() -> Self {
        Self {
            rows: Vec::new(),
            id_to_slot: HashMap::new(),
            constraints: Vec::new(),
            receipts: Vec::new(),
            activation_skips: Vec::new(),
            latest_epoch: 0,
            decay_config: DecayConfig::default(),
            victim_policy: VictimSelectionPolicy::OlderEpochFirst,
            read_only_v1: false,
        }
    }

    /// Create an empty [`BiTemporalEpochTable`] with custom [`DecayConfig`] and
    /// [`VictimSelectionPolicy`].
    pub fn with_config(
        decay_config: DecayConfig,
        victim_policy: VictimSelectionPolicy,
    ) -> Result<Self, BiTemporalError> {
        let validated =
            DecayConfig::try_new(decay_config.base_half_life_epochs, decay_config.eta_q16)?;
        Ok(Self {
            rows: Vec::new(),
            id_to_slot: HashMap::new(),
            constraints: Vec::new(),
            receipts: Vec::new(),
            activation_skips: Vec::new(),
            latest_epoch: 0,
            decay_config: validated,
            victim_policy,
            read_only_v1: false,
        })
    }

    /// Returns `true` iff this table was decoded from a legacy v1 wire payload
    /// (which lacked serialized constraints and victim-selection policy, making it read-only).
    #[inline]
    pub fn is_read_only_legacy_v1(&self) -> bool {
        self.read_only_v1
    }

    /// Total number of facts recorded in the ledger (both currently active and historically
    /// invalidated; non-destructive invalidation never deletes rows).
    #[inline]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Returns `true` iff no facts have been recorded yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Monotonic latest interaction epoch observed by this ledger.
    #[inline]
    pub fn latest_epoch(&self) -> u32 {
        self.latest_epoch
    }

    /// Active [`DecayConfig`] governing Q16.16 survival inertia and half-life decay.
    #[inline]
    pub fn decay_config(&self) -> DecayConfig {
        self.decay_config
    }

    /// Active [`VictimSelectionPolicy`] governing MUC conflict resolution.
    #[inline]
    pub fn victim_policy(&self) -> VictimSelectionPolicy {
        self.victim_policy
    }

    /// Update [`VictimSelectionPolicy`] for subsequent epoch ingestions.
    #[inline]
    pub fn set_victim_policy(&mut self, policy: VictimSelectionPolicy) {
        self.victim_policy = policy;
    }

    /// All recorded [`BiTemporalEpochRow`]s (active and invalidated) in ingestion order.
    #[inline]
    pub fn rows(&self) -> &[BiTemporalEpochRow] {
        &self.rows
    }

    /// $O(1)$ lookup of a fact's [`BiTemporalEpochRow`] by `dense_id`.
    #[inline]
    pub fn row(&self, dense_id: u32) -> Option<&BiTemporalEpochRow> {
        let &slot = self.id_to_slot.get(&dense_id)?;
        self.rows.get(slot)
    }

    /// All non-destructive [`InvalidationReceipt`]s emitted so far.
    #[inline]
    pub fn receipts(&self) -> &[InvalidationReceipt] {
        &self.receipts
    }

    /// Return all [`InvalidationReceipt`]s where `victim_id == dense_id`.
    pub fn receipts_for_victim(&self, dense_id: u32) -> Vec<&InvalidationReceipt> {
        self.receipts
            .iter()
            .filter(|r| r.victim_id == dense_id)
            .collect()
    }

    /// All non-contradiction [`ScheduledActivationSkip`]s recorded when a future-scheduled fact
    /// exceeded solver component capacity at activation.
    #[inline]
    pub fn scheduled_activation_skips(&self) -> &[ScheduledActivationSkip] {
        &self.activation_skips
    }

    /// Return all [`ScheduledActivationSkip`]s for `dense_id`.
    pub fn scheduled_skips_for_fact(&self, dense_id: u32) -> Vec<&ScheduledActivationSkip> {
        self.activation_skips
            .iter()
            .filter(|s| s.dense_id == dense_id)
            .collect()
    }

    /// Follow `superseded_by` links starting at `start_dense_id` (cycle-safe), returning the
    /// chronological supersession lineage `[start_dense_id, ..., latest_successor]`.
    pub fn supersession_chain(&self, start_dense_id: u32) -> Vec<u32> {
        let mut chain = Vec::new();
        let mut visited = HashSet::new();
        let mut cur = start_dense_id;
        while visited.insert(cur) {
            let Some(r) = self.row(cur) else {
                break;
            };
            chain.push(cur);
            match r.superseded_by {
                Some(next) if next != cur => cur = next,
                _ => break,
            }
        }
        chain
    }

    /// Valid-time visibility query: `valid_from <= as_of_epoch && as_of_epoch < invalid_at`.
    #[inline]
    pub fn is_active_at(&self, dense_id: u32, as_of_epoch: u32) -> bool {
        self.row(dense_id)
            .is_some_and(|r| r.is_active_at(as_of_epoch))
    }

    /// Full 2D bi-temporal visibility query at `(valid_epoch, observed_ingested_epoch)`.
    #[inline]
    pub fn is_bitemporally_visible_at(
        &self,
        dense_id: u32,
        valid_epoch: u32,
        observed_ingested_epoch: u32,
    ) -> bool {
        self.row(dense_id)
            .is_some_and(|r| r.is_bitemporally_visible_at(valid_epoch, observed_ingested_epoch))
    }

    /// Evaluate bit-exact Q16.16 effective survival score (`0..=65536`) of `dense_id` at
    /// `current_epoch`.
    ///
    /// Returns `0` if `dense_id` is unknown or inactive at `current_epoch`
    /// (`current_epoch < valid_from` or `current_epoch >= invalid_at`).
    #[inline]
    pub fn effective_survival_q16(&self, dense_id: u32, current_epoch: u32) -> u32 {
        let Some(r) = self.row(dense_id) else {
            return 0;
        };
        if !r.is_active_at(current_epoch) {
            return 0;
        }
        let delta_e = current_epoch.saturating_sub(r.valid_from);
        evaluate_decayed_omega_q16(r.survival_omega_q16, delta_e, self.decay_config)
    }

    /// Evaluate the raw Q16.16 decay curve over `current_epoch.saturating_sub(valid_from)` even
    /// if the fact was later invalidated (for historical decay auditing).
    #[inline]
    pub fn raw_decayed_survival_q16(&self, dense_id: u32, current_epoch: u32) -> Option<u32> {
        let r = self.row(dense_id)?;
        let delta_e = current_epoch.saturating_sub(r.valid_from);
        Some(evaluate_decayed_omega_q16(
            r.survival_omega_q16,
            delta_e,
            self.decay_config,
        ))
    }

    /// Return all active facts at `current_epoch` paired with their Q16.16 effective survival
    /// score, sorted descending by score and tie-broken ascending by `dense_id`.
    pub fn ranked_active_at(&self, current_epoch: u32) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = self
            .rows
            .iter()
            .filter(|r| r.is_active_at(current_epoch))
            .map(|r| {
                let delta_e = current_epoch.saturating_sub(r.valid_from);
                let score =
                    evaluate_decayed_omega_q16(r.survival_omega_q16, delta_e, self.decay_config);
                (r.dense_id, score)
            })
            .collect();
        out.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    fn begin_checkpoint(&self) -> LedgerUndoCheckpoint {
        LedgerUndoCheckpoint {
            prev_epoch: self.latest_epoch,
            prev_rows_len: self.rows.len(),
            prev_receipts_len: self.receipts.len(),
            prev_skips_len: self.activation_skips.len(),
            mutated_rows: Vec::new(),
        }
    }

    fn rollback_checkpoint(&mut self, ckpt: LedgerUndoCheckpoint) {
        self.receipts.truncate(ckpt.prev_receipts_len);
        self.activation_skips.truncate(ckpt.prev_skips_len);
        for slot in ckpt.prev_rows_len..self.rows.len() {
            let did = self.rows[slot].dense_id;
            self.id_to_slot.remove(&did);
        }
        self.rows.truncate(ckpt.prev_rows_len);
        self.constraints.truncate(ckpt.prev_rows_len);
        for (slot, old_row) in ckpt.mutated_rows.into_iter().rev() {
            if slot < self.rows.len() {
                self.rows[slot] = old_row;
            }
        }
        self.latest_epoch = ckpt.prev_epoch;
    }

    fn validate_fact_input(
        &self,
        epoch: u32,
        input: &EpochFactInput,
    ) -> Result<u32, BiTemporalError> {
        if self.read_only_v1 {
            return Err(BiTemporalError::ReadOnlyLegacyV1Ledger);
        }
        if epoch == EPOCH_ACTIVE {
            return Err(BiTemporalError::ReservedSentinelEpoch { epoch });
        }
        if epoch < self.latest_epoch {
            return Err(BiTemporalError::NonMonotonicEpoch {
                latest_epoch: self.latest_epoch,
                attempted_epoch: epoch,
            });
        }
        if input.dense_id == NO_FACT_SENTINEL {
            return Err(BiTemporalError::ReservedSentinelFactId {
                dense_id: input.dense_id,
            });
        }
        if self.id_to_slot.contains_key(&input.dense_id) {
            return Err(BiTemporalError::DuplicateDenseId {
                dense_id: input.dense_id,
            });
        }
        let valid_from = input.valid_from.unwrap_or(epoch);
        if valid_from == EPOCH_ACTIVE {
            return Err(BiTemporalError::ReservedSentinelEpoch { epoch: valid_from });
        }

        let own_total = input
            .atoms
            .len()
            .saturating_add(input.diff_constraints.len())
            .saturating_add(input.assertions.len());
        if own_total > MAX_COMPONENT_CONSTRAINTS {
            return Err(BiTemporalError::ComponentTooLarge {
                constraint_count: own_total,
                max_allowed: MAX_COMPONENT_CONSTRAINTS,
            });
        }

        for a in &input.atoms {
            let Ok((op, _, _)) = unpack_op_and_unit(a.op_and_unit) else {
                return Err(BiTemporalError::InvalidConstraintPayload {
                    dense_id: input.dense_id,
                });
            };
            if (op != ConstraintOp::DiffLe && a.val_lo.is_nan()) || a.val_hi.is_nan() {
                return Err(BiTemporalError::InvalidConstraintPayload {
                    dense_id: input.dense_id,
                });
            }
        }
        for d in &input.diff_constraints {
            if d.max_diff.is_nan() {
                return Err(BiTemporalError::InvalidConstraintPayload {
                    dense_id: input.dense_id,
                });
            }
        }

        Ok(valid_from)
    }

    /// Ingest a single [`EpochFactInput`] at monotonic `epoch`, automatically detecting any
    /// contradictions against active facts via Babelea Sigma `unsat_engine` / unbounded solver and
    /// transitioning victim facts non-destructively (`invalid_at = epoch`).
    pub fn ingest_fact(
        &mut self,
        epoch: u32,
        input: EpochFactInput,
    ) -> Result<EpochIngestOutcome, BiTemporalError> {
        let valid_from = self.validate_fact_input(epoch, &input)?;
        let mut ckpt = self.begin_checkpoint();
        match self.ingest_fact_with_checkpoint(epoch, valid_from, input, &mut ckpt) {
            Ok(outcome) => Ok(outcome),
            Err(err) => {
                self.rollback_checkpoint(ckpt);
                Err(err)
            }
        }
    }

    fn ingest_fact_with_checkpoint(
        &mut self,
        epoch: u32,
        valid_from: u32,
        input: EpochFactInput,
        ckpt: &mut LedgerUndoCheckpoint,
    ) -> Result<EpochIngestOutcome, BiTemporalError> {
        let prev_epoch = self.latest_epoch;
        self.latest_epoch = epoch;

        // If advancing to `epoch` newly activated any previously future-scheduled facts
        // (`prev_epoch < r.valid_from <= epoch`), reconcile them sequentially in exact
        // `(valid_from, slot)` order while excluding unprocessed scheduled siblings.
        if epoch > prev_epoch {
            self.reconcile_newly_activated_between(prev_epoch, epoch, ckpt)?;
        }

        let omega_q16 = compute_survival_omega_q16(&input.signals);
        let own_atoms: Vec<TypedConstraintAtom> = input
            .atoms
            .into_iter()
            .map(|mut a| {
                a.dense_id = input.dense_id;
                if a.valid_from_day > a.valid_to_day {
                    core::mem::swap(&mut a.valid_from_day, &mut a.valid_to_day);
                }
                a
            })
            .collect();
        let own_diffs: Vec<DifferenceConstraint> = input
            .diff_constraints
            .into_iter()
            .map(|mut d| {
                d.dense_id = input.dense_id;
                d.var_u &= SAFE_HASH30_MASK;
                d.var_v &= SAFE_HASH30_MASK;
                if d.valid_from_day > d.valid_to_day {
                    core::mem::swap(&mut d.valid_from_day, &mut d.valid_to_day);
                }
                d
            })
            .collect();
        let own_assertions = input.assertions;

        let slot = self.rows.len();
        self.rows.push(BiTemporalEpochRow {
            dense_id: input.dense_id,
            ingested_epoch: epoch,
            valid_from,
            invalid_at: EPOCH_ACTIVE,
            invalidated_tx_epoch: EPOCH_ACTIVE,
            superseded_by: None,
            survival_omega_q16: omega_q16,
            trust_tier: input.signals.trust_tier,
            cues: input.signals.cues,
        });
        self.id_to_slot.insert(input.dense_id, slot);
        self.constraints.push(FactConstraintBundle {
            atoms: own_atoms,
            diffs: own_diffs,
            assertions: own_assertions,
        });

        let receipts = if valid_from <= epoch {
            // Exclude any previously scheduled facts whose `valid_from > epoch` (already inactive at
            // `epoch`), and resolve conflicts solely against already-committed active facts.
            let empty_excluded = HashSet::new();
            self.resolve_muc_conflicts_for_anchor(input.dense_id, epoch, &empty_excluded, ckpt)?
        } else {
            // Pre-flight check on future scheduling (`valid_from > epoch`): reject up front if
            // combined connected-component constraint count at `valid_from` already exceeds
            // `MAX_COMPONENT_CONSTRAINTS` so oversized scheduled batches never wedge the ledger.
            self.preflight_check_scheduled_capacity_at(input.dense_id, valid_from)?;
            Vec::new()
        };

        Ok(EpochIngestOutcome {
            dense_id: input.dense_id,
            epoch,
            survival_omega_q16: omega_q16,
            receipts,
        })
    }

    /// Ingest a batch of [`EpochFactInput`]s arriving at the same interaction `epoch` in
    /// sequence, comparing each fact solely against already-admitted active facts and rolling back
    /// atomically on any error.
    pub fn ingest_epoch_batch(
        &mut self,
        epoch: u32,
        inputs: &[EpochFactInput],
    ) -> Result<Vec<EpochIngestOutcome>, BiTemporalError> {
        if self.read_only_v1 {
            return Err(BiTemporalError::ReadOnlyLegacyV1Ledger);
        }
        if epoch == EPOCH_ACTIVE {
            return Err(BiTemporalError::ReservedSentinelEpoch { epoch });
        }
        if epoch < self.latest_epoch {
            return Err(BiTemporalError::NonMonotonicEpoch {
                latest_epoch: self.latest_epoch,
                attempted_epoch: epoch,
            });
        }
        let mut seen_in_batch = HashSet::with_capacity(inputs.len());
        let mut valid_froms = Vec::with_capacity(inputs.len());
        for item in inputs {
            if item.dense_id == NO_FACT_SENTINEL {
                return Err(BiTemporalError::ReservedSentinelFactId {
                    dense_id: item.dense_id,
                });
            }
            if self.id_to_slot.contains_key(&item.dense_id) || !seen_in_batch.insert(item.dense_id)
            {
                return Err(BiTemporalError::DuplicateDenseId {
                    dense_id: item.dense_id,
                });
            }
            let vf = self.validate_fact_input(epoch, item)?;
            valid_froms.push(vf);
        }

        let mut ckpt = self.begin_checkpoint();
        let mut outcomes = Vec::with_capacity(inputs.len());
        for (item, vf) in inputs.iter().zip(valid_froms) {
            match self.ingest_fact_with_checkpoint(epoch, vf, item.clone(), &mut ckpt) {
                Ok(out) => outcomes.push(out),
                Err(err) => {
                    self.rollback_checkpoint(ckpt);
                    return Err(err);
                }
            }
        }
        Ok(outcomes)
    }

    /// Pre-flight capacity verification at `target_epoch` across all currently non-invalidated
    /// rows whose `[r.valid_from, r.invalid_at)` covers `target_epoch` (including `scheduled_id`).
    fn preflight_check_scheduled_capacity_at(
        &self,
        scheduled_id: u32,
        target_epoch: u32,
    ) -> Result<(), BiTemporalError> {
        let Some(&sched_slot) = self.id_to_slot.get(&scheduled_id) else {
            return Ok(());
        };
        let own_atoms = &self.constraints[sched_slot].atoms;
        let own_diffs = &self.constraints[sched_slot].diffs;
        let own_assertions = &self.constraints[sched_slot].assertions;
        if own_atoms.is_empty() && own_diffs.is_empty() && own_assertions.is_empty() {
            return Ok(());
        }

        let own_sym_keys: HashSet<(ConstraintNamespace, u32, u16)> =
            own_assertions.iter().map(|a| a.domain_key()).collect();

        let mut other_atoms = Vec::new();
        let mut other_diffs = Vec::new();
        let mut rel_sym_count = 0usize;

        for (slot, row) in self.rows.iter().enumerate() {
            if slot != sched_slot && row.is_active_at(target_epoch) {
                other_atoms.extend_from_slice(&self.constraints[slot].atoms);
                other_diffs.extend_from_slice(&self.constraints[slot].diffs);
                if !own_sym_keys.is_empty() {
                    for assertion in &self.constraints[slot].assertions {
                        if own_sym_keys.contains(&assertion.domain_key()) {
                            rel_sym_count += 1;
                        }
                    }
                }
            }
        }

        let sym_total = own_assertions.len().saturating_add(rel_sym_count);
        if sym_total > MAX_COMPONENT_CONSTRAINTS {
            return Err(BiTemporalError::ComponentTooLarge {
                constraint_count: sym_total,
                max_allowed: MAX_COMPONENT_CONSTRAINTS,
            });
        }

        if !own_atoms.is_empty() || !own_diffs.is_empty() {
            let (rel_atoms, rel_diffs) = select_connected_numeric_neighborhood(
                own_atoms,
                own_diffs,
                &other_atoms,
                &other_diffs,
            );
            let num_total = own_atoms
                .len()
                .saturating_add(rel_atoms.len())
                .saturating_add(own_diffs.len())
                .saturating_add(rel_diffs.len());
            if num_total > MAX_COMPONENT_CONSTRAINTS {
                return Err(BiTemporalError::ComponentTooLarge {
                    constraint_count: num_total,
                    max_allowed: MAX_COMPONENT_CONSTRAINTS,
                });
            }
        }

        Ok(())
    }

    /// Explicitly cancel a pending future-scheduled fact (`valid_from > current_epoch && invalid_at == EPOCH_ACTIVE`)
    /// after advancing `latest_epoch` monotonically to `current_epoch` and reconciling any scheduled
    /// activations up to `current_epoch`.
    ///
    /// Sets `invalid_at = valid_from` (empty `[valid_from, valid_from)` validity window) and returns
    /// `Ok(true)` if `dense_id` was pending and cancelled, or `Ok(false)` if `dense_id` was unknown,
    /// already cancelled/invalidated, or had already entered validity (`valid_from <= current_epoch`).
    pub fn cancel_scheduled_fact(
        &mut self,
        current_epoch: u32,
        dense_id: u32,
    ) -> Result<bool, BiTemporalError> {
        if self.read_only_v1 {
            return Err(BiTemporalError::ReadOnlyLegacyV1Ledger);
        }
        if current_epoch == EPOCH_ACTIVE {
            return Err(BiTemporalError::ReservedSentinelEpoch {
                epoch: current_epoch,
            });
        }
        if current_epoch < self.latest_epoch {
            return Err(BiTemporalError::NonMonotonicEpoch {
                latest_epoch: self.latest_epoch,
                attempted_epoch: current_epoch,
            });
        }
        if dense_id == NO_FACT_SENTINEL {
            return Err(BiTemporalError::ReservedSentinelFactId { dense_id });
        }

        let prev_epoch = self.latest_epoch;
        self.latest_epoch = current_epoch;
        if current_epoch > prev_epoch {
            let mut ckpt = self.begin_checkpoint();
            self.reconcile_newly_activated_between(prev_epoch, current_epoch, &mut ckpt)?;
        }

        let Some(&slot) = self.id_to_slot.get(&dense_id) else {
            return Ok(false);
        };
        if self.rows[slot].invalid_at == EPOCH_ACTIVE && self.rows[slot].valid_from > current_epoch
        {
            self.rows[slot].invalid_at = self.rows[slot].valid_from;
            self.rows[slot].invalidated_tx_epoch = current_epoch;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn reconcile_newly_activated_between(
        &mut self,
        prev_epoch: u32,
        new_epoch: u32,
        ckpt: &mut LedgerUndoCheckpoint,
    ) -> Result<(), BiTemporalError> {
        let mut newly_active: Vec<(u32, usize, u32)> = self
            .rows
            .iter()
            .enumerate()
            .filter(|(_, r)| {
                r.invalid_at == EPOCH_ACTIVE
                    && r.valid_from > prev_epoch
                    && r.valid_from <= new_epoch
            })
            .map(|(slot, r)| (r.valid_from, slot, r.dense_id))
            .collect();
        // Sort chronologically by `valid_from`, then sequentially by `slot` (admission sequence)
        // so simultaneous scheduled batch facts activate strictly one-by-one.
        newly_active.sort_unstable();

        let mut unprocessed_siblings: HashSet<u32> =
            newly_active.iter().map(|&(_, _, id)| id).collect();

        for (act_epoch, cand_slot, id) in newly_active {
            unprocessed_siblings.remove(&id);
            if self.is_active_at(id, act_epoch) {
                match self.resolve_muc_conflicts_for_anchor(
                    id,
                    act_epoch,
                    &unprocessed_siblings,
                    ckpt,
                ) {
                    Ok(_) => {}
                    Err(BiTemporalError::ComponentTooLarge {
                        constraint_count,
                        max_allowed,
                    }) => {
                        // Never wedge `latest_epoch` advancement when an intermediate open-ended
                        // fact pushed a previously scheduled fact's component past
                        // `MAX_COMPONENT_CONSTRAINTS`: neutralize ONLY this unactivated scheduled
                        // candidate (`[act_epoch, act_epoch)`) with `superseded_by = None` and
                        // record a dedicated `ScheduledActivationSkip` (never a bogus logical MUC
                        // contradiction receipt!).
                        if cand_slot < ckpt.prev_rows_len {
                            ckpt.mutated_rows.push((cand_slot, self.rows[cand_slot]));
                        }
                        self.rows[cand_slot].invalid_at = act_epoch;
                        self.rows[cand_slot].invalidated_tx_epoch = act_epoch;
                        self.rows[cand_slot].superseded_by = None;
                        self.activation_skips.push(ScheduledActivationSkip {
                            dense_id: id,
                            epoch: act_epoch,
                            reason: ScheduledSkipReason::ComponentTooLarge {
                                constraint_count,
                                max_allowed,
                            },
                        });
                    }
                    Err(other) => return Err(other),
                }
            }
        }
        Ok(())
    }

    fn resolve_muc_conflicts_for_anchor(
        &mut self,
        anchor_id: u32,
        epoch: u32,
        excluded_unprocessed_ids: &HashSet<u32>,
        ckpt: &mut LedgerUndoCheckpoint,
    ) -> Result<Vec<InvalidationReceipt>, BiTemporalError> {
        let Some(&anchor_slot) = self.id_to_slot.get(&anchor_id) else {
            return Ok(Vec::new());
        };
        let own_atoms = self.constraints[anchor_slot].atoms.clone();
        let own_diffs = self.constraints[anchor_slot].diffs.clone();
        let own_assertions = self.constraints[anchor_slot].assertions.clone();
        if own_atoms.is_empty() && own_diffs.is_empty() && own_assertions.is_empty() {
            return Ok(Vec::new());
        }

        let own_sym_entries: Vec<SymbolicEntry> = own_assertions
            .iter()
            .copied()
            .map(|assertion| SymbolicEntry {
                dense_id: anchor_id,
                assertion,
            })
            .collect();

        // Step 1: Unbounded fail-closed self-contradiction check on `anchor_id` alone (1-element MUC).
        let self_unsat = eval_symbolic_entries_sat(&own_sym_entries, Some(anchor_id))?.is_unsat()
            || eval_numeric_component_sat(&own_atoms, &own_diffs)?.is_unsat();
        if self_unsat {
            if anchor_slot < ckpt.prev_rows_len {
                ckpt.mutated_rows
                    .push((anchor_slot, self.rows[anchor_slot]));
            }
            self.rows[anchor_slot].invalid_at = epoch;
            self.rows[anchor_slot].invalidated_tx_epoch = epoch;
            self.rows[anchor_slot].superseded_by = Some(anchor_id);
            let receipt = InvalidationReceipt {
                victim_id: anchor_id,
                killer_id: anchor_id,
                epoch,
                muc_fact_ids: vec![anchor_id],
            };
            self.receipts.push(receipt.clone());
            return Ok(vec![receipt]);
        }

        // Step 2: Gather constraints ONLY from already-admitted facts active at `epoch`
        // (strictly excluding `excluded_unprocessed_ids`).
        let own_sym_keys: HashSet<(ConstraintNamespace, u32, u16)> =
            own_assertions.iter().map(|a| a.domain_key()).collect();

        let mut other_atoms = Vec::new();
        let mut other_diffs = Vec::new();
        let mut rel_sym_entries = Vec::new();
        for (slot, row) in self.rows.iter().enumerate() {
            if row.dense_id != anchor_id
                && !excluded_unprocessed_ids.contains(&row.dense_id)
                && row.is_active_at(epoch)
            {
                other_atoms.extend_from_slice(&self.constraints[slot].atoms);
                other_diffs.extend_from_slice(&self.constraints[slot].diffs);
                if !own_sym_keys.is_empty() {
                    for &assertion in &self.constraints[slot].assertions {
                        if own_sym_keys.contains(&assertion.domain_key()) {
                            rel_sym_entries.push(SymbolicEntry {
                                dense_id: row.dense_id,
                                assertion,
                            });
                        }
                    }
                }
            }
        }
        if other_atoms.is_empty() && other_diffs.is_empty() && rel_sym_entries.is_empty() {
            return Ok(Vec::new());
        }

        let (mut rel_atoms, mut rel_diffs) = if own_atoms.is_empty() && own_diffs.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            select_connected_numeric_neighborhood(
                &own_atoms,
                &own_diffs,
                &other_atoms,
                &other_diffs,
            )
        };

        // Check total connected component bounds up front (fail-closed above 65,536 constraints).
        let numeric_component_size = own_atoms
            .len()
            .saturating_add(rel_atoms.len())
            .saturating_add(own_diffs.len())
            .saturating_add(rel_diffs.len());
        if numeric_component_size > MAX_COMPONENT_CONSTRAINTS {
            return Err(BiTemporalError::ComponentTooLarge {
                constraint_count: numeric_component_size,
                max_allowed: MAX_COMPONENT_CONSTRAINTS,
            });
        }
        let symbolic_component_size = own_sym_entries.len().saturating_add(rel_sym_entries.len());
        if symbolic_component_size > MAX_COMPONENT_CONSTRAINTS {
            return Err(BiTemporalError::ComponentTooLarge {
                constraint_count: symbolic_component_size,
                max_allowed: MAX_COMPONENT_CONSTRAINTS,
            });
        }

        // Step 3: Stage candidate victim invalidations transactionally!
        // If `anchor_id` is ever chosen as victim (e.g. rejected against a higher-trust fact under
        // `StrictBiba`), discard all staged invalidations of existing facts and commit ONLY
        // `anchor_id`'s rejection receipt!
        let mut staged_victim_ids: HashSet<u32> = HashSet::new();
        let mut staged_commits: Vec<(usize, u32, InvalidationReceipt)> = Vec::new();

        loop {
            rel_atoms.retain(|a| {
                !staged_victim_ids.contains(&a.dense_id) && self.is_active_at(a.dense_id, epoch)
            });
            rel_diffs.retain(|d| {
                !staged_victim_ids.contains(&d.dense_id) && self.is_active_at(d.dense_id, epoch)
            });
            rel_sym_entries.retain(|e| {
                !staged_victim_ids.contains(&e.dense_id) && self.is_active_at(e.dense_id, epoch)
            });

            if rel_atoms.is_empty() && rel_diffs.is_empty() && rel_sym_entries.is_empty() {
                break;
            }

            // First check disjoint symbolic domain conflicts involving `anchor_id`.
            let mut maybe_muc: Option<MinimalUnsatCore> = None;
            if !own_sym_entries.is_empty() && !rel_sym_entries.is_empty() {
                let mut combined_sym =
                    Vec::with_capacity(own_sym_entries.len() + rel_sym_entries.len());
                combined_sym.extend_from_slice(&own_sym_entries);
                combined_sym.extend_from_slice(&rel_sym_entries);
                if let SatResult::Unsat(w) =
                    eval_symbolic_entries_sat(&combined_sym, Some(anchor_id))?
                {
                    let mut ids = w.witness_dense_ids;
                    ids.sort_unstable();
                    ids.dedup();
                    maybe_muc = Some(MinimalUnsatCore {
                        dense_ids: ids,
                        kind: w.kind,
                        verified_minimal: true,
                    });
                }
            }

            // Next check numeric / difference-logic domain conflicts involving `anchor_id`.
            if maybe_muc.is_none() && (!rel_atoms.is_empty() || !rel_diffs.is_empty()) {
                let mut combined_atoms = Vec::with_capacity(own_atoms.len() + rel_atoms.len());
                combined_atoms.extend_from_slice(&own_atoms);
                combined_atoms.extend_from_slice(&rel_atoms);

                let mut combined_diffs = Vec::with_capacity(own_diffs.len() + rel_diffs.len());
                combined_diffs.extend_from_slice(&own_diffs);
                combined_diffs.extend_from_slice(&rel_diffs);

                maybe_muc =
                    extract_numeric_muc_for_anchor(&combined_atoms, &combined_diffs, anchor_id)?;
            }

            let Some(muc) = maybe_muc else {
                break;
            };

            let (victim_id, killer_id) = self.pick_muc_victim_and_killer(&muc.dense_ids, anchor_id);
            debug_assert!(
                muc.dense_ids.contains(&victim_id) && muc.dense_ids.contains(&killer_id),
                "both victim_id={victim_id} and killer_id={killer_id} must belong to MUC {:?}",
                muc.dense_ids
            );

            let Some(&victim_slot) = self.id_to_slot.get(&victim_id) else {
                break;
            };

            let receipt = InvalidationReceipt {
                victim_id,
                killer_id,
                epoch,
                muc_fact_ids: muc.dense_ids,
            };

            if victim_id == anchor_id {
                // Incoming/anchor fact is rejected! Abort all staged invalidations of existing
                // facts and commit ONLY `anchor_id`'s own rejection state and receipt.
                staged_commits.clear();
                if anchor_slot < ckpt.prev_rows_len {
                    ckpt.mutated_rows
                        .push((anchor_slot, self.rows[anchor_slot]));
                }
                self.rows[anchor_slot].invalid_at = epoch;
                self.rows[anchor_slot].invalidated_tx_epoch = epoch;
                self.rows[anchor_slot].superseded_by = Some(killer_id);
                self.receipts.push(receipt.clone());
                return Ok(vec![receipt]);
            }

            staged_victim_ids.insert(victim_id);
            staged_commits.push((victim_slot, killer_id, receipt));
        }

        // `anchor_id` survived all active conflicts: commit all staged victim invalidations!
        let mut emitted = Vec::with_capacity(staged_commits.len());
        for (victim_slot, killer_id, receipt) in staged_commits {
            if victim_slot < ckpt.prev_rows_len {
                ckpt.mutated_rows
                    .push((victim_slot, self.rows[victim_slot]));
            }
            self.rows[victim_slot].invalid_at = epoch;
            self.rows[victim_slot].invalidated_tx_epoch = epoch;
            self.rows[victim_slot].superseded_by = Some(killer_id);
            self.receipts.push(receipt.clone());
            emitted.push(receipt);
        }

        Ok(emitted)
    }

    fn pick_strongest_killer_in_muc(&self, muc_ids: &[u32], victim_id: u32) -> u32 {
        muc_ids
            .iter()
            .copied()
            .filter(|&id| id != victim_id)
            .max_by_key(|&id| {
                let r = &self.rows[self.id_to_slot[&id]];
                (
                    r.trust_tier.rank(),
                    r.valid_from,
                    r.ingested_epoch,
                    core::cmp::Reverse(r.dense_id),
                )
            })
            .unwrap_or(victim_id)
    }

    fn pick_muc_victim_and_killer(&self, muc_ids: &[u32], anchor_id: u32) -> (u32, u32) {
        if muc_ids.len() <= 1 {
            let only = muc_ids.first().copied().unwrap_or(anchor_id);
            return (only, only);
        }

        let anchor_in_muc = muc_ids.contains(&anchor_id);

        match self.victim_policy {
            VictimSelectionPolicy::OlderEpochFirst => {
                let victim = muc_ids
                    .iter()
                    .copied()
                    .filter(|&id| !anchor_in_muc || id != anchor_id)
                    .min_by_key(|&id| {
                        let r = &self.rows[self.id_to_slot[&id]];
                        (r.valid_from, r.trust_tier.rank(), r.dense_id)
                    })
                    .unwrap_or(anchor_id);
                let killer = if anchor_in_muc && victim != anchor_id {
                    anchor_id
                } else {
                    self.pick_strongest_killer_in_muc(muc_ids, victim)
                };
                (victim, killer)
            }
            VictimSelectionPolicy::LowerTrustFirst => {
                let victim = muc_ids
                    .iter()
                    .copied()
                    .filter(|&id| !anchor_in_muc || id != anchor_id)
                    .min_by_key(|&id| {
                        let r = &self.rows[self.id_to_slot[&id]];
                        (r.trust_tier.rank(), r.valid_from, r.dense_id)
                    })
                    .unwrap_or(anchor_id);
                let killer = if anchor_in_muc && victim != anchor_id {
                    anchor_id
                } else {
                    self.pick_strongest_killer_in_muc(muc_ids, victim)
                };
                (victim, killer)
            }
            VictimSelectionPolicy::StrictBiba => {
                let victim = muc_ids
                    .iter()
                    .copied()
                    .min_by_key(|&id| {
                        let r = &self.rows[self.id_to_slot[&id]];
                        (
                            r.trust_tier.rank(),
                            r.valid_from,
                            r.ingested_epoch,
                            r.dense_id,
                        )
                    })
                    .unwrap_or(anchor_id);
                let killer = if anchor_in_muc && victim != anchor_id {
                    anchor_id
                } else {
                    self.pick_strongest_killer_in_muc(muc_ids, victim)
                };
                (victim, killer)
            }
        }
    }

    /// Audit formal satisfiability across all facts active at `as_of_epoch`, partitioning the
    /// active symbolic and numeric constraints into exact connected components and invoking the
    /// unbounded solver whenever a single component exceeds 256 constraints (failing closed with
    /// [`BiTemporalError::ComponentTooLarge`] above [`MAX_COMPONENT_CONSTRAINTS`]).
    pub fn audit_active_consistency(&self, as_of_epoch: u32) -> Result<SatResult, BiTemporalError> {
        if self.read_only_v1 {
            return Err(BiTemporalError::ReadOnlyLegacyV1Ledger);
        }

        let mut all_atoms = Vec::new();
        let mut all_diffs = Vec::new();
        let mut all_sym = Vec::new();
        for (slot, row) in self.rows.iter().enumerate() {
            if row.is_active_at(as_of_epoch) {
                all_atoms.extend_from_slice(&self.constraints[slot].atoms);
                all_diffs.extend_from_slice(&self.constraints[slot].diffs);
                for &assertion in &self.constraints[slot].assertions {
                    all_sym.push(SymbolicEntry {
                        dense_id: row.dense_id,
                        assertion,
                    });
                }
            }
        }

        // 1. Check disjoint symbolic domain across all active assertions.
        if !all_sym.is_empty() {
            let sym_res = eval_symbolic_entries_sat(&all_sym, None)?;
            if sym_res.is_unsat() {
                return Ok(sym_res);
            }
        }

        if all_atoms.is_empty() && all_diffs.is_empty() {
            return Ok(SatResult::Sat);
        }
        if all_atoms.len() <= MAX_NEIGHBORHOOD_ATOMS && all_diffs.len() <= MAX_NEIGHBORHOOD_ATOMS {
            return Ok(check_neighborhood_satisfiability(&all_atoms, &all_diffs));
        }

        // 2. Partition numeric atoms and difference edges into exact connected components in O(N)
        //    via Union-Find over canonical variable keys so components > 256 are never truncated.
        let mut key_to_dsu: HashMap<u32, usize> = HashMap::new();
        let mut dsu = Dsu::new(0);

        let mut atom_rep_nodes: Vec<usize> = Vec::with_capacity(all_atoms.len());
        for a in &all_atoms {
            if let Some((u, v)) = diff_atom_var_keys(a) {
                let nu = intern_dsu_key(&mut key_to_dsu, &mut dsu, u);
                let nv = intern_dsu_key(&mut key_to_dsu, &mut dsu, v);
                dsu.union(nu, nv);
                atom_rep_nodes.push(nu);
            } else {
                let k = difference_var_key(a.subj_hash32, a.prop_id);
                let nk = intern_dsu_key(&mut key_to_dsu, &mut dsu, k);
                atom_rep_nodes.push(nk);
            }
        }

        let mut diff_rep_nodes: Vec<usize> = Vec::with_capacity(all_diffs.len());
        for d in &all_diffs {
            let u = d.var_u & SAFE_HASH30_MASK;
            let v = d.var_v & SAFE_HASH30_MASK;
            let nu = intern_dsu_key(&mut key_to_dsu, &mut dsu, u);
            let nv = intern_dsu_key(&mut key_to_dsu, &mut dsu, v);
            dsu.union(nu, nv);
            diff_rep_nodes.push(nu);
        }

        let mut root_to_comp: HashMap<usize, usize> = HashMap::new();
        let mut comp_order: Vec<usize> = Vec::new();
        let mut comp_atoms: Vec<Vec<TypedConstraintAtom>> = Vec::new();
        let mut comp_diffs: Vec<Vec<DifferenceConstraint>> = Vec::new();

        for (a, rep) in all_atoms.into_iter().zip(atom_rep_nodes) {
            let root = dsu.find(rep);
            let c_idx = *root_to_comp.entry(root).or_insert_with(|| {
                let idx = comp_order.len();
                comp_order.push(idx);
                comp_atoms.push(Vec::new());
                comp_diffs.push(Vec::new());
                idx
            });
            comp_atoms[c_idx].push(a);
        }
        for (d, rep) in all_diffs.into_iter().zip(diff_rep_nodes) {
            let root = dsu.find(rep);
            let c_idx = *root_to_comp.entry(root).or_insert_with(|| {
                let idx = comp_order.len();
                comp_order.push(idx);
                comp_atoms.push(Vec::new());
                comp_diffs.push(Vec::new());
                idx
            });
            comp_diffs[c_idx].push(d);
        }

        for c_idx in comp_order {
            let res = eval_numeric_component_sat(&comp_atoms[c_idx], &comp_diffs[c_idx])?;
            if res.is_unsat() {
                return Ok(res);
            }
        }

        Ok(SatResult::Sat)
    }

    /// Verify formal satisfiability across all facts active at `as_of_epoch` using exact
    /// connected-component partitioning and the unbounded solver for components `> 256`
    /// (failing closed as `SatResult::Unsat` if a component exceeds [`MAX_COMPONENT_CONSTRAINTS`]
    /// or if called on a read-only legacy v1 snapshot).
    pub fn verify_active_satisfiability_at(&self, as_of_epoch: u32) -> SatResult {
        match self.audit_active_consistency(as_of_epoch) {
            Ok(res) => res,
            Err(_) => {
                let first_active = self
                    .rows
                    .iter()
                    .find(|r| r.is_active_at(as_of_epoch))
                    .map(|r| vec![r.dense_id])
                    .unwrap_or_default();
                SatResult::Unsat(UnsatWitness {
                    kind: UnsatKind::DisjointValueInterval {
                        subj_hash32: 0,
                        prop_id: 0,
                        overlap_from_day: VALID_DAY_MIN,
                        overlap_to_day: VALID_DAY_MAX,
                    },
                    witness_dense_ids: first_active,
                })
            }
        }
    }

    /// Materialize an immutable Compressed Sparse Row ([`BiTemporalEpochCsr`]) index over all
    /// epoch activations, invalidations, and MUC receipts.
    pub fn build_csr(&self) -> BiTemporalEpochCsr {
        let mut distinct_epochs: Vec<u32> = Vec::with_capacity(self.rows.len() * 2);
        for r in &self.rows {
            distinct_epochs.push(r.valid_from);
            if r.invalid_at != EPOCH_ACTIVE {
                distinct_epochs.push(r.invalid_at);
            }
        }
        distinct_epochs.sort_unstable();
        distinct_epochs.dedup();

        let num_e = distinct_epochs.len();
        let mut vf_buckets: Vec<Vec<u32>> = vec![Vec::new(); num_e];
        let mut ia_buckets: Vec<Vec<u32>> = vec![Vec::new(); num_e];
        let mut sorted_windows: Vec<(u32, BiTemporalWindow)> = Vec::with_capacity(self.rows.len());

        for r in &self.rows {
            sorted_windows.push((r.dense_id, r.window()));
            if let Ok(idx) = distinct_epochs.binary_search(&r.valid_from) {
                vf_buckets[idx].push(r.dense_id);
            }
            if r.invalid_at != EPOCH_ACTIVE {
                if let Ok(idx) = distinct_epochs.binary_search(&r.invalid_at) {
                    ia_buckets[idx].push(r.dense_id);
                }
            }
        }
        sorted_windows.sort_unstable_by_key(|&(id, _)| id);

        let mut valid_from_offsets = Vec::with_capacity(num_e + 1);
        let mut valid_from_dense_ids = Vec::with_capacity(self.rows.len());
        valid_from_offsets.push(0);
        for mut b in vf_buckets {
            b.sort_unstable();
            valid_from_dense_ids.extend_from_slice(&b);
            valid_from_offsets.push(valid_from_dense_ids.len() as u32);
        }

        let mut invalid_at_offsets = Vec::with_capacity(num_e + 1);
        let mut invalid_at_dense_ids = Vec::new();
        invalid_at_offsets.push(0);
        for mut b in ia_buckets {
            b.sort_unstable();
            invalid_at_dense_ids.extend_from_slice(&b);
            invalid_at_offsets.push(invalid_at_dense_ids.len() as u32);
        }

        let mut receipt_muc_offsets = Vec::with_capacity(self.receipts.len() + 1);
        let mut receipt_muc_flat = Vec::new();
        receipt_muc_offsets.push(0);
        for rec in &self.receipts {
            receipt_muc_flat.extend_from_slice(&rec.muc_fact_ids);
            receipt_muc_offsets.push(receipt_muc_flat.len() as u32);
        }

        BiTemporalEpochCsr {
            distinct_epochs,
            valid_from_offsets,
            valid_from_dense_ids,
            invalid_at_offsets,
            invalid_at_dense_ids,
            sorted_windows,
            receipt_muc_offsets,
            receipt_muc_flat,
        }
    }

    /// Encode this table into a self-verifying `TAG_BITEMPORAL_EPOCH = 22` v2 binary wire payload.
    pub fn encode_wire(&self) -> Vec<u8> {
        encode_bitemporal_epoch_section(self)
    }

    /// Decode and validate a `TAG_BITEMPORAL_EPOCH = 22` binary wire payload (v2 or legacy v1)
    /// with zero panics.
    pub fn decode_wire(bytes: &[u8]) -> Result<Self, BiTemporalCodecError> {
        decode_bitemporal_epoch_section(bytes)
    }
}

impl ActiveEpochFilter for BiTemporalEpochTable {
    #[inline]
    fn is_active_at(&self, dense_id: u32, as_of_epoch: u32) -> bool {
        BiTemporalEpochTable::is_active_at(self, dense_id, as_of_epoch)
    }

    fn active_dense_ids_at(&self, as_of_epoch: u32) -> Vec<u32> {
        let mut out: Vec<u32> = self
            .rows
            .iter()
            .filter(|r| r.is_active_at(as_of_epoch))
            .map(|r| r.dense_id)
            .collect();
        out.sort_unstable();
        out
    }
}

#[inline]
fn pack_row_metadata(omega_q16: u32, tier: TrustTier, cues: OperationalCues) -> u32 {
    let omega = omega_q16.min(Q16_ONE);
    let tier_bits = (tier.rank() as u32) & 0x07;
    let cue_bits = (cues.bits() as u32) & 0x0F;
    omega | (tier_bits << 17) | (cue_bits << 20)
}

#[inline]
fn unpack_row_metadata(
    dense_id: u32,
    raw: u32,
) -> Result<(u32, TrustTier, OperationalCues), BiTemporalCodecError> {
    if (raw & 0xFF00_0000) != 0 {
        return Err(BiTemporalCodecError::InvalidRowMetadata {
            dense_id,
            raw_meta: raw,
        });
    }
    let omega_q16 = raw & 0x0001_FFFF;
    if omega_q16 > Q16_ONE {
        return Err(BiTemporalCodecError::OmegaOutOfRange {
            dense_id,
            omega_q16,
        });
    }
    let tier_raw = ((raw >> 17) & 0x07) as u8;
    let tier = match tier_raw {
        0 => TrustTier::ColdArchive,
        1 => TrustTier::L0,
        2 => TrustTier::L1,
        3 => TrustTier::L2,
        4 => TrustTier::L3,
        _ => {
            return Err(BiTemporalCodecError::InvalidRowMetadata {
                dense_id,
                raw_meta: raw,
            })
        }
    };
    let cues_raw = ((raw >> 20) & 0x0F) as u8;
    let Some(cues) = OperationalCues::from_bits(cues_raw) else {
        return Err(BiTemporalCodecError::InvalidRowMetadata {
            dense_id,
            raw_meta: raw,
        });
    };
    Ok((omega_q16, tier, cues))
}

#[inline]
fn encode_diff_constraint_le(dc: &DifferenceConstraint) -> [u8; DIFF_WIRE_BYTES] {
    let mut out = [0u8; DIFF_WIRE_BYTES];
    out[0..4].copy_from_slice(&dc.dense_id.to_le_bytes());
    out[4..8].copy_from_slice(&dc.var_u.to_le_bytes());
    out[8..12].copy_from_slice(&dc.var_v.to_le_bytes());
    out[12..16].copy_from_slice(&dc.max_diff.to_le_bytes());
    out[16..18].copy_from_slice(&dc.valid_from_day.to_le_bytes());
    out[18..20].copy_from_slice(&dc.valid_to_day.to_le_bytes());
    out
}

#[inline]
fn decode_diff_constraint_le(
    buf: [u8; DIFF_WIRE_BYTES],
) -> Result<DifferenceConstraint, BiTemporalCodecError> {
    let dense_id = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    let var_u = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
    let var_v = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
    let max_diff = f32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
    let valid_from_day = i16::from_le_bytes([buf[16], buf[17]]);
    let valid_to_day = i16::from_le_bytes([buf[18], buf[19]]);

    if (var_u & !SAFE_HASH30_MASK) != 0
        || (var_v & !SAFE_HASH30_MASK) != 0
        || max_diff.is_nan()
        || valid_from_day > valid_to_day
    {
        return Err(BiTemporalCodecError::InvalidConstraintSection);
    }

    Ok(DifferenceConstraint {
        dense_id,
        var_u,
        var_v,
        max_diff,
        valid_from_day,
        valid_to_day,
    })
}

#[inline]
fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16, BiTemporalCodecError> {
    let end = offset
        .checked_add(2)
        .ok_or(BiTemporalCodecError::Truncated {
            needed: usize::MAX,
            actual: bytes.len(),
        })?;
    let slice = bytes
        .get(offset..end)
        .ok_or(BiTemporalCodecError::Truncated {
            needed: end,
            actual: bytes.len(),
        })?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, BiTemporalCodecError> {
    let end = offset
        .checked_add(4)
        .ok_or(BiTemporalCodecError::Truncated {
            needed: usize::MAX,
            actual: bytes.len(),
        })?;
    let slice = bytes
        .get(offset..end)
        .ok_or(BiTemporalCodecError::Truncated {
            needed: end,
            actual: bytes.len(),
        })?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_csr_offsets_checked(
    bytes: &[u8],
    start: usize,
    count: usize,
    err_kind: BiTemporalCodecError,
) -> Result<Vec<u32>, BiTemporalCodecError> {
    let mut offsets = Vec::with_capacity(count);
    for i in 0..count {
        let off = read_u32_le(bytes, start + i * 4)?;
        offsets.push(off);
    }
    if offsets.first().copied() != Some(0) {
        return Err(err_kind);
    }
    for pair in offsets.windows(2) {
        if pair[0] > pair[1] {
            return Err(err_kind);
        }
    }
    Ok(offsets)
}

/// Overflow-safe helper computing `section_end + CRC_TRAILER_BYTES` without panicking when
/// `section_end` is near `usize::MAX` on 32-bit `wasm32` targets.
#[inline]
fn wire_total_needed_with_crc(section_end: usize) -> usize {
    section_end.saturating_add(CRC_TRAILER_BYTES)
}

/// Encode a [`BiTemporalEpochTable`] into a compact `TAG_BITEMPORAL_EPOCH = 22` v2 wire section.
///
/// ### Wire Layout (Little-Endian, Version 2)
/// - `0..32`: Fixed Header (`magic = "BTEP"`, `version = 2`, `flags = 0`, `tag = 22`,
///   `num_rows`, `num_receipts`, `latest_epoch`, `base_half_life_epochs`, `eta_q16`)
/// - `rows`: `num_rows * 24` bytes (`dense_id`, `ingested_epoch`, `valid_from`, `invalid_at`,
///   `superseded_by_raw`, `packed_omega_tier_cues`)
/// - `receipt_csr_offsets`: `(num_receipts + 1) * 4` bytes of `u32` monotonic CSR offsets
/// - `receipt_headers`: `num_receipts * 12` bytes (`victim_id`, `killer_id`, `epoch`)
/// - `receipt_muc_ids`: `total_muc_ids * 4` bytes of flattened `u32` MUC witness IDs
/// - `v2_policy_header`: `4` bytes (`victim_policy_u8`, `reserved: [0u8; 3]`)
/// - `v2_constraint_csr_offsets`: `3 * (num_rows + 1) * 4` bytes (`atom_offsets`, `diff_offsets`,
///   `assertion_offsets`)
/// - `v2_atoms_flat`: `total_atoms * 24` bytes ([`TypedConstraintAtom`])
/// - `v2_diffs_flat`: `total_diffs * 20` bytes ([`DifferenceConstraint`])
/// - `v2_assertions_flat`: `total_assertions * 12` bytes ([`SymbolicAssertion`])
/// - `trailer`: 4-byte IEEE 802.3 CRC-32 over all preceding bytes
pub fn encode_bitemporal_epoch_section(table: &BiTemporalEpochTable) -> Vec<u8> {
    let num_rows = table.rows.len();
    let num_receipts = table.receipts.len();
    let total_muc_ids: usize = table.receipts.iter().map(|r| r.muc_fact_ids.len()).sum();
    let total_atoms: usize = table.constraints.iter().map(|c| c.atoms.len()).sum();
    let total_diffs: usize = table.constraints.iter().map(|c| c.diffs.len()).sum();
    let total_assertions: usize = table.constraints.iter().map(|c| c.assertions.len()).sum();
    let num_skips = table.activation_skips.len();

    let total_bytes = HEADER_BYTES
        + num_rows * ROW_WIRE_BYTES
        + (num_receipts + 1) * 4
        + num_receipts * RECEIPT_FIXED_WIRE_BYTES
        + total_muc_ids * 4
        + V2_EXT_HEADER_BYTES
        + 3 * (num_rows + 1) * 4
        + total_atoms * CONSTRAINT_ATOM_BYTES
        + total_diffs * DIFF_WIRE_BYTES
        + total_assertions * ASSERTION_WIRE_BYTES
        + num_rows * 4
        + 4
        + num_skips * SKIP_WIRE_BYTES
        + CRC_TRAILER_BYTES;

    let mut out = Vec::with_capacity(total_bytes);

    // 32-byte header
    out.extend_from_slice(&BITEMPORAL_MAGIC);
    out.extend_from_slice(&BITEMPORAL_WIRE_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // reserved flags
    out.extend_from_slice(&TAG_BITEMPORAL_EPOCH.to_le_bytes());
    out.extend_from_slice(&(num_rows as u32).to_le_bytes());
    out.extend_from_slice(&(num_receipts as u32).to_le_bytes());
    out.extend_from_slice(&table.latest_epoch.to_le_bytes());
    out.extend_from_slice(&table.decay_config.base_half_life_epochs.to_le_bytes());
    out.extend_from_slice(&table.decay_config.eta_q16.to_le_bytes());
    debug_assert_eq!(out.len(), HEADER_BYTES);

    // Fixed 24-byte row table
    for r in &table.rows {
        out.extend_from_slice(&r.dense_id.to_le_bytes());
        out.extend_from_slice(&r.ingested_epoch.to_le_bytes());
        out.extend_from_slice(&r.valid_from.to_le_bytes());
        out.extend_from_slice(&r.invalid_at.to_le_bytes());
        let sup_raw = r.superseded_by.unwrap_or(NONE_DENSE_ID_RAW);
        out.extend_from_slice(&sup_raw.to_le_bytes());
        let packed_meta = pack_row_metadata(r.survival_omega_q16, r.trust_tier, r.cues);
        out.extend_from_slice(&packed_meta.to_le_bytes());
    }

    // Receipt MUC CSR offsets: (num_receipts + 1) * 4 bytes
    let mut running_offset: u32 = 0;
    out.extend_from_slice(&running_offset.to_le_bytes());
    for rec in &table.receipts {
        running_offset = running_offset.saturating_add(rec.muc_fact_ids.len() as u32);
        out.extend_from_slice(&running_offset.to_le_bytes());
    }

    // Receipt fixed headers: num_receipts * 12 bytes
    for rec in &table.receipts {
        out.extend_from_slice(&rec.victim_id.to_le_bytes());
        out.extend_from_slice(&rec.killer_id.to_le_bytes());
        out.extend_from_slice(&rec.epoch.to_le_bytes());
    }

    // Receipt CSR flattened MUC IDs
    for rec in &table.receipts {
        for &fid in &rec.muc_fact_ids {
            out.extend_from_slice(&fid.to_le_bytes());
        }
    }

    // Version 2 Extension: VictimSelectionPolicy + Per-Row Constraint CSR
    out.extend_from_slice(&[table.victim_policy.to_wire_u8(), 0, 0, 0]);

    let mut atom_off: u32 = 0;
    out.extend_from_slice(&atom_off.to_le_bytes());
    for c in &table.constraints {
        atom_off = atom_off.saturating_add(c.atoms.len() as u32);
        out.extend_from_slice(&atom_off.to_le_bytes());
    }

    let mut diff_off: u32 = 0;
    out.extend_from_slice(&diff_off.to_le_bytes());
    for c in &table.constraints {
        diff_off = diff_off.saturating_add(c.diffs.len() as u32);
        out.extend_from_slice(&diff_off.to_le_bytes());
    }

    let mut assert_off: u32 = 0;
    out.extend_from_slice(&assert_off.to_le_bytes());
    for c in &table.constraints {
        assert_off = assert_off.saturating_add(c.assertions.len() as u32);
        out.extend_from_slice(&assert_off.to_le_bytes());
    }

    for c in &table.constraints {
        for atom in &c.atoms {
            out.extend_from_slice(&atom.to_le_bytes());
        }
    }
    for c in &table.constraints {
        for dc in &c.diffs {
            out.extend_from_slice(&encode_diff_constraint_le(dc));
        }
    }
    for c in &table.constraints {
        for assertion in &c.assertions {
            out.extend_from_slice(&assertion.to_wire_bytes());
        }
    }

    // Per-row transaction-time invalidation epoch (`num_rows * 4` bytes)
    for r in &table.rows {
        out.extend_from_slice(&r.invalidated_tx_epoch.to_le_bytes());
    }

    // Scheduled activation skips (`4 + num_skips * 28` bytes)
    out.extend_from_slice(&(num_skips as u32).to_le_bytes());
    for sk in &table.activation_skips {
        out.extend_from_slice(&sk.dense_id.to_le_bytes());
        out.extend_from_slice(&sk.epoch.to_le_bytes());
        match sk.reason {
            ScheduledSkipReason::ComponentTooLarge {
                constraint_count,
                max_allowed,
            } => {
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&(constraint_count as u64).to_le_bytes());
                out.extend_from_slice(&(max_allowed as u64).to_le_bytes());
            }
        }
    }

    let checksum = crc32(&out);
    out.extend_from_slice(&checksum.to_le_bytes());
    debug_assert_eq!(out.len(), total_bytes);
    out
}

/// Decode and validate a `TAG_BITEMPORAL_EPOCH = 22` wire section (version 2 or legacy version 1)
/// with zero panics and fail-closed integrity checking (magic, version, flags, tag, CRC-32,
/// 32-bit overflow-safe bounds, policy, constraints, and `valid_from <= invalid_at` invariants).
pub fn decode_bitemporal_epoch_section(
    bytes: &[u8],
) -> Result<BiTemporalEpochTable, BiTemporalCodecError> {
    let min_bytes = HEADER_BYTES + 4 + CRC_TRAILER_BYTES; // header + 1 CSR offset (0) + CRC32
    if bytes.len() < min_bytes {
        return Err(BiTemporalCodecError::Truncated {
            needed: min_bytes,
            actual: bytes.len(),
        });
    }

    let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if magic != BITEMPORAL_MAGIC {
        return Err(BiTemporalCodecError::BadMagic(magic));
    }
    let version = read_u16_le(bytes, 4)?;
    if version != BITEMPORAL_WIRE_VERSION_V1 && version != BITEMPORAL_WIRE_VERSION {
        return Err(BiTemporalCodecError::UnsupportedVersion(version));
    }
    let flags = read_u16_le(bytes, 6)?;
    if flags != 0 {
        return Err(BiTemporalCodecError::UnknownHeaderFlags(flags));
    }
    let tag = read_u32_le(bytes, 8)?;
    if tag != TAG_BITEMPORAL_EPOCH {
        return Err(BiTemporalCodecError::UnexpectedTag(tag));
    }

    // Verify CRC-32 BEFORE allocating any heap buffers from untrusted header counts.
    let payload_end = bytes.len() - CRC_TRAILER_BYTES;
    let expected_crc = read_u32_le(bytes, payload_end)?;
    let actual_crc = crc32(&bytes[..payload_end]);
    if expected_crc != actual_crc {
        return Err(BiTemporalCodecError::Crc32Mismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }

    let num_rows = read_u32_le(bytes, 12)? as usize;
    let num_receipts = read_u32_le(bytes, 16)? as usize;
    let latest_epoch = read_u32_le(bytes, 20)?;
    if latest_epoch == EPOCH_ACTIVE {
        return Err(BiTemporalCodecError::ReservedSentinelEpoch {
            dense_id: 0,
            epoch: latest_epoch,
        });
    }
    let base_half_life_epochs = read_u32_le(bytes, 24)?;
    let eta_q16 = read_u32_le(bytes, 28)?;
    let decay_config = DecayConfig::try_new(base_half_life_epochs, eta_q16).map_err(|_| {
        BiTemporalCodecError::InvalidDecayConfig {
            base_half_life_epochs,
            eta_q16,
        }
    })?;

    // Overflow-safe section offset validation prior to any `Vec::with_capacity`.
    let rows_bytes =
        num_rows
            .checked_mul(ROW_WIRE_BYTES)
            .ok_or(BiTemporalCodecError::LengthMismatch {
                expected: usize::MAX,
                actual: bytes.len(),
            })?;
    let offsets_count = num_receipts
        .checked_add(1)
        .ok_or(BiTemporalCodecError::InvalidCsrOffsets)?;
    let offsets_bytes = offsets_count
        .checked_mul(4)
        .ok_or(BiTemporalCodecError::InvalidCsrOffsets)?;
    let receipt_hdr_bytes = num_receipts
        .checked_mul(RECEIPT_FIXED_WIRE_BYTES)
        .ok_or(BiTemporalCodecError::InvalidCsrOffsets)?;

    let rows_start = HEADER_BYTES;
    let offsets_start =
        rows_start
            .checked_add(rows_bytes)
            .ok_or(BiTemporalCodecError::Truncated {
                needed: usize::MAX,
                actual: bytes.len(),
            })?;
    let receipt_hdr_start =
        offsets_start
            .checked_add(offsets_bytes)
            .ok_or(BiTemporalCodecError::Truncated {
                needed: usize::MAX,
                actual: bytes.len(),
            })?;
    let muc_flat_start = receipt_hdr_start.checked_add(receipt_hdr_bytes).ok_or(
        BiTemporalCodecError::Truncated {
            needed: usize::MAX,
            actual: bytes.len(),
        },
    )?;

    if muc_flat_start > payload_end {
        return Err(BiTemporalCodecError::Truncated {
            needed: wire_total_needed_with_crc(muc_flat_start),
            actual: bytes.len(),
        });
    }

    let mut rows = Vec::with_capacity(num_rows);
    let mut id_to_slot = HashMap::with_capacity(num_rows);

    for i in 0..num_rows {
        let base = rows_start + i * ROW_WIRE_BYTES;
        let dense_id = read_u32_le(bytes, base)?;
        if dense_id == NONE_DENSE_ID_RAW {
            return Err(BiTemporalCodecError::InvalidRowMetadata {
                dense_id,
                raw_meta: dense_id,
            });
        }
        if id_to_slot.contains_key(&dense_id) {
            return Err(BiTemporalCodecError::DuplicateDenseId { dense_id });
        }
        let ingested_epoch = read_u32_le(bytes, base + 4)?;
        let valid_from = read_u32_le(bytes, base + 8)?;
        let invalid_at = read_u32_le(bytes, base + 12)?;
        let sup_raw = read_u32_le(bytes, base + 16)?;
        let raw_meta = read_u32_le(bytes, base + 20)?;

        if ingested_epoch == EPOCH_ACTIVE || valid_from == EPOCH_ACTIVE {
            return Err(BiTemporalCodecError::ReservedSentinelEpoch {
                dense_id,
                epoch: EPOCH_ACTIVE,
            });
        }
        if valid_from > invalid_at {
            return Err(BiTemporalCodecError::InvertedValidityWindow {
                dense_id,
                valid_from,
                invalid_at,
            });
        }
        if ingested_epoch > latest_epoch {
            return Err(BiTemporalCodecError::EpochExceedsHeaderLatest {
                dense_id,
                epoch: ingested_epoch,
                latest_epoch,
            });
        }
        if invalid_at != EPOCH_ACTIVE
            && invalid_at > latest_epoch
            && (invalid_at != valid_from || sup_raw != NONE_DENSE_ID_RAW)
        {
            return Err(BiTemporalCodecError::EpochExceedsHeaderLatest {
                dense_id,
                epoch: invalid_at,
                latest_epoch,
            });
        }

        let superseded_by = if sup_raw == NONE_DENSE_ID_RAW {
            None
        } else {
            Some(sup_raw)
        };
        if invalid_at == EPOCH_ACTIVE {
            if let Some(sup_id) = superseded_by {
                return Err(BiTemporalCodecError::ActiveRowHasSuperseder {
                    dense_id,
                    superseded_by: sup_id,
                });
            }
        }

        let (survival_omega_q16, trust_tier, cues) = unpack_row_metadata(dense_id, raw_meta)?;
        let default_inv_tx = if invalid_at == EPOCH_ACTIVE {
            EPOCH_ACTIVE
        } else {
            invalid_at.max(ingested_epoch).min(latest_epoch)
        };

        id_to_slot.insert(dense_id, i);
        rows.push(BiTemporalEpochRow {
            dense_id,
            ingested_epoch,
            valid_from,
            invalid_at,
            invalidated_tx_epoch: default_inv_tx,
            superseded_by,
            survival_omega_q16,
            trust_tier,
            cues,
        });
    }

    // Parse and validate monotonic receipt CSR offsets
    let receipt_offsets = read_csr_offsets_checked(
        bytes,
        offsets_start,
        offsets_count,
        BiTemporalCodecError::InvalidCsrOffsets,
    )?;

    let total_muc_ids = receipt_offsets[num_receipts] as usize;
    let muc_bytes = total_muc_ids
        .checked_mul(4)
        .ok_or(BiTemporalCodecError::InvalidCsrOffsets)?;
    let after_muc_end =
        muc_flat_start
            .checked_add(muc_bytes)
            .ok_or(BiTemporalCodecError::LengthMismatch {
                expected: usize::MAX,
                actual: bytes.len(),
            })?;

    if version == BITEMPORAL_WIRE_VERSION_V1 && after_muc_end != payload_end {
        return Err(BiTemporalCodecError::LengthMismatch {
            expected: wire_total_needed_with_crc(after_muc_end),
            actual: bytes.len(),
        });
    }
    if after_muc_end > payload_end {
        return Err(BiTemporalCodecError::Truncated {
            needed: wire_total_needed_with_crc(after_muc_end),
            actual: bytes.len(),
        });
    }

    let mut receipts = Vec::with_capacity(num_receipts);
    for i in 0..num_receipts {
        let hbase = receipt_hdr_start + i * RECEIPT_FIXED_WIRE_BYTES;
        let victim_id = read_u32_le(bytes, hbase)?;
        let killer_id = read_u32_le(bytes, hbase + 4)?;
        let epoch = read_u32_le(bytes, hbase + 8)?;

        if epoch == EPOCH_ACTIVE
            || epoch > latest_epoch
            || victim_id == NONE_DENSE_ID_RAW
            || killer_id == NONE_DENSE_ID_RAW
            || !id_to_slot.contains_key(&victim_id)
        {
            return Err(BiTemporalCodecError::InvalidReceipt { receipt_index: i });
        }

        let m_start = receipt_offsets[i] as usize;
        let m_end = receipt_offsets[i + 1] as usize;
        if m_start == m_end {
            return Err(BiTemporalCodecError::InvalidReceipt { receipt_index: i });
        }
        let mut muc_fact_ids = Vec::with_capacity(m_end - m_start);
        for m_idx in m_start..m_end {
            let fid = read_u32_le(bytes, muc_flat_start + m_idx * 4)?;
            if fid == NONE_DENSE_ID_RAW {
                return Err(BiTemporalCodecError::InvalidReceipt { receipt_index: i });
            }
            muc_fact_ids.push(fid);
        }

        receipts.push(InvalidationReceipt {
            victim_id,
            killer_id,
            epoch,
            muc_fact_ids,
        });
    }

    if version == BITEMPORAL_WIRE_VERSION_V1 {
        let constraints = vec![FactConstraintBundle::default(); num_rows];
        return Ok(BiTemporalEpochTable {
            rows,
            id_to_slot,
            constraints,
            receipts,
            activation_skips: Vec::new(),
            latest_epoch,
            decay_config,
            victim_policy: VictimSelectionPolicy::OlderEpochFirst,
            read_only_v1: true,
        });
    }

    // Version 2: Decode VictimSelectionPolicy + Per-Row Constraint CSR
    let row_off_count = num_rows
        .checked_add(1)
        .ok_or(BiTemporalCodecError::InvalidConstraintSection)?;
    let single_row_off_bytes = row_off_count
        .checked_mul(4)
        .ok_or(BiTemporalCodecError::InvalidConstraintSection)?;
    let all_row_off_bytes = single_row_off_bytes
        .checked_mul(3)
        .ok_or(BiTemporalCodecError::InvalidConstraintSection)?;
    let v2_hdr_and_off_bytes = V2_EXT_HEADER_BYTES
        .checked_add(all_row_off_bytes)
        .ok_or(BiTemporalCodecError::InvalidConstraintSection)?;

    let v2_payloads_start =
        after_muc_end
            .checked_add(v2_hdr_and_off_bytes)
            .ok_or(BiTemporalCodecError::Truncated {
                needed: usize::MAX,
                actual: bytes.len(),
            })?;
    if v2_payloads_start > payload_end {
        return Err(BiTemporalCodecError::Truncated {
            needed: wire_total_needed_with_crc(v2_payloads_start),
            actual: bytes.len(),
        });
    }

    let policy_raw = bytes[after_muc_end];
    if bytes[after_muc_end + 1] != 0
        || bytes[after_muc_end + 2] != 0
        || bytes[after_muc_end + 3] != 0
    {
        return Err(BiTemporalCodecError::InvalidConstraintSection);
    }
    let victim_policy = VictimSelectionPolicy::from_wire_u8(policy_raw)
        .ok_or(BiTemporalCodecError::InvalidVictimPolicy(policy_raw))?;

    let atom_off_start = after_muc_end + V2_EXT_HEADER_BYTES;
    let diff_off_start = atom_off_start + single_row_off_bytes;
    let assert_off_start = diff_off_start + single_row_off_bytes;

    let atom_offsets = read_csr_offsets_checked(
        bytes,
        atom_off_start,
        row_off_count,
        BiTemporalCodecError::InvalidConstraintSection,
    )?;
    let diff_offsets = read_csr_offsets_checked(
        bytes,
        diff_off_start,
        row_off_count,
        BiTemporalCodecError::InvalidConstraintSection,
    )?;
    let assert_offsets = read_csr_offsets_checked(
        bytes,
        assert_off_start,
        row_off_count,
        BiTemporalCodecError::InvalidConstraintSection,
    )?;

    let total_atoms = atom_offsets[num_rows] as usize;
    let total_diffs = diff_offsets[num_rows] as usize;
    let total_assertions = assert_offsets[num_rows] as usize;

    let atoms_bytes = total_atoms
        .checked_mul(CONSTRAINT_ATOM_BYTES)
        .ok_or(BiTemporalCodecError::InvalidConstraintSection)?;
    let diffs_bytes = total_diffs
        .checked_mul(DIFF_WIRE_BYTES)
        .ok_or(BiTemporalCodecError::InvalidConstraintSection)?;
    let assertions_bytes = total_assertions
        .checked_mul(ASSERTION_WIRE_BYTES)
        .ok_or(BiTemporalCodecError::InvalidConstraintSection)?;

    let atoms_start = v2_payloads_start;
    let diffs_start =
        atoms_start
            .checked_add(atoms_bytes)
            .ok_or(BiTemporalCodecError::LengthMismatch {
                expected: usize::MAX,
                actual: bytes.len(),
            })?;
    let assertions_start =
        diffs_start
            .checked_add(diffs_bytes)
            .ok_or(BiTemporalCodecError::LengthMismatch {
                expected: usize::MAX,
                actual: bytes.len(),
            })?;
    let inv_tx_start = assertions_start.checked_add(assertions_bytes).ok_or(
        BiTemporalCodecError::LengthMismatch {
            expected: usize::MAX,
            actual: bytes.len(),
        },
    )?;
    let inv_tx_bytes = num_rows
        .checked_mul(4)
        .ok_or(BiTemporalCodecError::InvalidConstraintSection)?;
    let skips_count_offset =
        inv_tx_start
            .checked_add(inv_tx_bytes)
            .ok_or(BiTemporalCodecError::LengthMismatch {
                expected: usize::MAX,
                actual: bytes.len(),
            })?;
    let skips_start =
        skips_count_offset
            .checked_add(4)
            .ok_or(BiTemporalCodecError::LengthMismatch {
                expected: usize::MAX,
                actual: bytes.len(),
            })?;
    if skips_start > payload_end {
        return Err(BiTemporalCodecError::Truncated {
            needed: wire_total_needed_with_crc(skips_start),
            actual: bytes.len(),
        });
    }

    let num_skips = read_u32_le(bytes, skips_count_offset)? as usize;
    let skips_bytes =
        num_skips
            .checked_mul(SKIP_WIRE_BYTES)
            .ok_or(BiTemporalCodecError::LengthMismatch {
                expected: usize::MAX,
                actual: bytes.len(),
            })?;
    let expected_payload_end =
        skips_start
            .checked_add(skips_bytes)
            .ok_or(BiTemporalCodecError::LengthMismatch {
                expected: usize::MAX,
                actual: bytes.len(),
            })?;

    if expected_payload_end != payload_end {
        return Err(BiTemporalCodecError::LengthMismatch {
            expected: wire_total_needed_with_crc(expected_payload_end),
            actual: bytes.len(),
        });
    }

    for (i, row) in rows.iter_mut().enumerate() {
        let inv_tx = read_u32_le(bytes, inv_tx_start + i * 4)?;
        if row.invalid_at == EPOCH_ACTIVE {
            if inv_tx != EPOCH_ACTIVE {
                return Err(BiTemporalCodecError::InvalidConstraintSection);
            }
        } else {
            if inv_tx == EPOCH_ACTIVE {
                return Err(BiTemporalCodecError::InvalidConstraintSection);
            }
            if inv_tx > latest_epoch {
                return Err(BiTemporalCodecError::EpochExceedsHeaderLatest {
                    dense_id: row.dense_id,
                    epoch: inv_tx,
                    latest_epoch,
                });
            }
            if inv_tx < row.ingested_epoch {
                return Err(BiTemporalCodecError::InvalidConstraintSection);
            }
            if row.invalid_at > row.valid_from && inv_tx != row.invalid_at {
                return Err(BiTemporalCodecError::InvalidConstraintSection);
            }
            if row.invalid_at == row.valid_from && inv_tx > row.valid_from {
                return Err(BiTemporalCodecError::InvalidConstraintSection);
            }
        }
        row.invalidated_tx_epoch = inv_tx;
    }

    let mut activation_skips = Vec::with_capacity(num_skips);
    for s_idx in 0..num_skips {
        let base = skips_start + s_idx * SKIP_WIRE_BYTES;
        let dense_id = read_u32_le(bytes, base)?;
        let epoch = read_u32_le(bytes, base + 4)?;
        let reason_kind = read_u32_le(bytes, base + 8)?;
        let cc_lo = read_u32_le(bytes, base + 12)? as u64;
        let cc_hi = read_u32_le(bytes, base + 16)? as u64;
        let ma_lo = read_u32_le(bytes, base + 20)? as u64;
        let ma_hi = read_u32_le(bytes, base + 24)? as u64;
        let cc_u64 = cc_lo | (cc_hi << 32);
        let ma_u64 = ma_lo | (ma_hi << 32);

        if dense_id == NONE_DENSE_ID_RAW
            || epoch == EPOCH_ACTIVE
            || epoch > latest_epoch
            || reason_kind != 0
        {
            return Err(BiTemporalCodecError::InvalidConstraintSection);
        }
        let Some(&slot) = id_to_slot.get(&dense_id) else {
            return Err(BiTemporalCodecError::InvalidConstraintSection);
        };
        let r = &rows[slot];
        if r.valid_from != epoch
            || r.invalid_at != epoch
            || r.invalidated_tx_epoch != epoch
            || r.superseded_by.is_some()
        {
            return Err(BiTemporalCodecError::InvalidConstraintSection);
        }
        let Ok(constraint_count) = usize::try_from(cc_u64) else {
            return Err(BiTemporalCodecError::InvalidConstraintSection);
        };
        let Ok(max_allowed) = usize::try_from(ma_u64) else {
            return Err(BiTemporalCodecError::InvalidConstraintSection);
        };
        if max_allowed == 0 || constraint_count <= max_allowed {
            return Err(BiTemporalCodecError::InvalidConstraintSection);
        }
        activation_skips.push(ScheduledActivationSkip {
            dense_id,
            epoch,
            reason: ScheduledSkipReason::ComponentTooLarge {
                constraint_count,
                max_allowed,
            },
        });
    }

    let mut constraints = Vec::with_capacity(num_rows);
    for (i, row) in rows.iter().enumerate() {
        let a_start = atom_offsets[i] as usize;
        let a_end = atom_offsets[i + 1] as usize;
        let d_start = diff_offsets[i] as usize;
        let d_end = diff_offsets[i + 1] as usize;
        let s_start = assert_offsets[i] as usize;
        let s_end = assert_offsets[i + 1] as usize;

        let mut row_atoms = Vec::with_capacity(a_end - a_start);
        for a_idx in a_start..a_end {
            let off = atoms_start + a_idx * CONSTRAINT_ATOM_BYTES;
            let mut arr = [0u8; CONSTRAINT_ATOM_BYTES];
            arr.copy_from_slice(&bytes[off..off + CONSTRAINT_ATOM_BYTES]);
            let atom = TypedConstraintAtom::from_le_bytes(arr)
                .map_err(|_| BiTemporalCodecError::InvalidConstraintSection)?;
            if atom.dense_id != row.dense_id {
                return Err(BiTemporalCodecError::InvalidConstraintSection);
            }
            row_atoms.push(atom);
        }

        let mut row_diffs = Vec::with_capacity(d_end - d_start);
        for d_idx in d_start..d_end {
            let off = diffs_start + d_idx * DIFF_WIRE_BYTES;
            let mut arr = [0u8; DIFF_WIRE_BYTES];
            arr.copy_from_slice(&bytes[off..off + DIFF_WIRE_BYTES]);
            let dc = decode_diff_constraint_le(arr)?;
            if dc.dense_id != row.dense_id {
                return Err(BiTemporalCodecError::InvalidConstraintSection);
            }
            row_diffs.push(dc);
        }

        let mut row_assertions = Vec::with_capacity(s_end - s_start);
        for s_idx in s_start..s_end {
            let off = assertions_start + s_idx * ASSERTION_WIRE_BYTES;
            let mut arr = [0u8; ASSERTION_WIRE_BYTES];
            arr.copy_from_slice(&bytes[off..off + ASSERTION_WIRE_BYTES]);
            row_assertions.push(SymbolicAssertion::from_wire_bytes(arr)?);
        }

        constraints.push(FactConstraintBundle {
            atoms: row_atoms,
            diffs: row_diffs,
            assertions: row_assertions,
        });
    }

    Ok(BiTemporalEpochTable {
        rows,
        id_to_slot,
        constraints,
        receipts,
        activation_skips,
        latest_epoch,
        decay_config,
        victim_policy,
        read_only_v1: false,
    })
}

/// Convenience helper constructing a canonical difference-logic variable key compatible with
/// [`DifferenceConstraint`] and [`check_neighborhood_satisfiability`].
#[inline]
pub const fn epoch_var_key(subj_hash32: u32, prop_id: u16) -> u32 {
    difference_var_key(subj_hash32 & SAFE_HASH30_MASK, prop_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_and_window_boundaries() {
        assert_eq!(TAG_BITEMPORAL_EPOCH, 22);
        assert_eq!(EPOCH_ACTIVE, u32::MAX);
        assert_eq!(NO_FACT_SENTINEL, u32::MAX);
        assert_eq!(Q16_ONE, 65_536);

        let w = BiTemporalWindow::closed(3, 7).unwrap();
        assert!(!w.is_active_at(2));
        assert!(w.is_active_at(3));
        assert!(w.is_active_at(6));
        assert!(!w.is_active_at(7));
        assert!(!w.is_currently_active());

        assert!(BiTemporalWindow::closed(8, 7).is_err());

        let open = BiTemporalWindow::active_from(5);
        assert!(open.is_currently_active());
        assert!(!open.is_active_at(4));
        assert!(open.is_active_at(5));
        assert!(open.is_active_at(1_000_000));
        assert!(!open.is_active_at(EPOCH_ACTIVE));
    }

    #[test]
    fn wire_total_needed_with_crc_never_overflows_near_usize_max() {
        assert_eq!(wire_total_needed_with_crc(40), 44);
        assert_eq!(wire_total_needed_with_crc(usize::MAX - 4), usize::MAX);
        assert_eq!(wire_total_needed_with_crc(usize::MAX - 3), usize::MAX);
        assert_eq!(wire_total_needed_with_crc(usize::MAX - 1), usize::MAX);
        assert_eq!(wire_total_needed_with_crc(usize::MAX), usize::MAX);
    }

    #[test]
    fn pow2_neg_q16_is_strictly_monotone_and_exact_at_integer_half_lives() {
        assert_eq!(pow2_neg_q16(0), 65_536);
        assert_eq!(pow2_neg_q16(65_536), 32_768);
        assert_eq!(pow2_neg_q16(2 * 65_536), 16_384);
        assert_eq!(pow2_neg_q16(16 * 65_536), 1);
        assert_eq!(pow2_neg_q16(17 * 65_536), 0);
        assert_eq!(pow2_neg_q16(64 * 65_536), 0);

        let mut prev = pow2_neg_q16(0);
        for x in 1..=(3 * 65_536) {
            let cur = pow2_neg_q16(x);
            assert!(
                cur <= prev,
                "non-monotonic step at x={x}: cur={cur} > prev={prev}"
            );
            prev = cur;
        }
    }

    #[test]
    fn inertia_decay_extends_half_life_without_immortality() {
        let cfg = DecayConfig::default(); // H0 = 16, eta = 0.5 (32768)
        let low_sig = SurvivalSignals::new(6_554, OperationalCues::NONE, TrustTier::ColdArchive);
        let high_sig = SurvivalSignals::new(
            65_536,
            OperationalCues::CONSTRAINT | OperationalCues::STATE_OVERRIDE,
            TrustTier::L3,
        );

        let low_omega = compute_survival_omega_q16(&low_sig);
        let high_omega = compute_survival_omega_q16(&high_sig);
        assert!(high_omega > low_omega);
        assert_eq!(high_omega, 65_536);

        let hl_low = effective_half_life_q16(low_omega, cfg);
        let hl_high = effective_half_life_q16(high_omega, cfg);
        // High-scoring entry must persist ~1.5x-2.0x longer in half-life than low-scoring entry.
        let ratio_q16 = (hl_high << 16) / hl_low;
        assert!(
            (98_304..=131_072).contains(&ratio_q16),
            "expected half-life ratio in [1.5, 2.0], got ratio_q16={ratio_q16}"
        );

        // Even maximum-scoring entry strictly decays to 0 over sufficient epochs (not immortal).
        assert_eq!(evaluate_decayed_omega_q16(high_omega, 0, cfg), 65_536);
        assert_eq!(evaluate_decayed_omega_q16(high_omega, 32, cfg), 32_768);
        assert_eq!(evaluate_decayed_omega_q16(high_omega, 2_000, cfg), 0);
    }

    #[test]
    fn sigma_muc_non_destructive_invalidation_and_wire_roundtrip() {
        let mut table = BiTemporalEpochTable::new();
        let subj = 0x1020_3040;
        let prop_timeout = 7u16;

        // Epoch 1: timeout == 30s
        let out1 = table
            .ingest_fact(
                1,
                EpochFactInput::new(10)
                    .with_trust_tier(TrustTier::L1)
                    .with_cues(OperationalCues::CONSTRAINT)
                    .with_numeric_eq(subj, prop_timeout, UnitDimension::DurationSec, 30.0),
            )
            .unwrap();
        assert!(out1.receipts.is_empty());

        // Epoch 4: timeout == 10s (contradicts dense_id 10!)
        let out2 = table
            .ingest_fact(
                4,
                EpochFactInput::new(20)
                    .with_trust_tier(TrustTier::L2)
                    .with_cues(OperationalCues::CONSTRAINT | OperationalCues::STATE_OVERRIDE)
                    .with_numeric_eq(subj, prop_timeout, UnitDimension::DurationSec, 10.0),
            )
            .unwrap();

        assert_eq!(out2.receipts.len(), 1);
        assert_eq!(
            out2.receipts[0],
            InvalidationReceipt {
                victim_id: 10,
                killer_id: 20,
                epoch: 4,
                muc_fact_ids: vec![10, 20],
            }
        );

        // Non-destructive historical preservation + time-travel accuracy
        assert_eq!(table.len(), 2);
        assert!(table.is_active_at(10, 1));
        assert!(table.is_active_at(10, 3));
        assert!(!table.is_active_at(10, 4));
        assert!(table.is_active_at(20, 4));
        assert_eq!(table.row(10).unwrap().superseded_by, Some(20));

        // Full v2 wire codec roundtrip (rows + receipts + policy + constraints)
        let wire = table.encode_wire();
        let mut decoded = BiTemporalEpochTable::decode_wire(&wire).unwrap();
        assert_eq!(decoded, table);
        assert_eq!(decoded.latest_epoch(), 4);

        // Post-decode contradiction check: inserting timeout == 5s at epoch 6 invalidates #20!
        let out3 = decoded
            .ingest_fact(
                6,
                EpochFactInput::new(30).with_numeric_eq(
                    subj,
                    prop_timeout,
                    UnitDimension::DurationSec,
                    5.0,
                ),
            )
            .unwrap();
        assert_eq!(out3.receipts.len(), 1);
        assert_eq!(out3.receipts[0].victim_id, 20);
        assert_eq!(out3.receipts[0].killer_id, 30);
        assert!(!decoded.is_active_at(20, 6));
        assert!(decoded.is_active_at(30, 6));
    }
}
