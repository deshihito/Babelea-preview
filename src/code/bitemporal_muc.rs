//! Phase 20 SW2 (#156): Bi-Temporal Epoch CSR Management (`TAG_BITEMPORAL_EPOCH = 22`),
//! Bit-Exact Q16.16 Fixed-Point Survival & Inertia Decay, and Babelea Sigma
//! `unsat_engine` / `muc_trace`-Driven Non-Destructive Auto-Invalidation.
//!
//! ### Core Guarantees
//! 1. **Monotonic Interaction-Epoch Bi-Temporality**:
//!    - Every fact (`dense_id: u32`) carries 4-axis epoch metadata:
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
//!    - Integrates directly with [`check_neighborhood_satisfiability`] and
//!      [`extract_minimal_unsat_core`] over [`TypedConstraintAtom`]s,
//!      [`DifferenceConstraint`]s, and compiled key-value / polarity assertions.
//!    - On UNSAT at `e_new`, deterministically selects the victim from the minimal
//!      unsatisfiable core (MUC), sets `invalid_at = e_new` and
//!      `superseded_by = Some(killer_id)`, and appends an [`InvalidationReceipt`]
//!      without deleting historical records.
//! 4. **Self-Verifying `TAG_BITEMPORAL_EPOCH = 22` Wire Codec**:
//!    - Compact little-endian wire container protected by magic/version header,
//!      IEEE 802.3 CRC-32 trailer, overflow-safe length validation, and fail-closed
//!      `valid_from <= invalid_at` invariant checks.

use crate::code::constraint_atoms::{
    ConstraintOp, TypedConstraintAtom, UnitDimension, SAFE_HASH30_MASK, VALID_DAY_MAX,
    VALID_DAY_MIN,
};
use crate::code::muc_trace::{
    extract_minimal_unsat_core, extract_mucs_for_target, format_unsat_trace,
    select_relevant_neighborhood, MinimalUnsatCore,
};
use crate::code::unsat_engine::{
    check_neighborhood_satisfiability, difference_var_key, DifferenceConstraint, SatResult,
    MAX_NEIGHBORHOOD_ATOMS,
};
pub use crate::federated::epistemic_diff::TrustTier;
use crate::ingest::media_deflate::crc32;
use std::collections::{HashMap, HashSet};
use std::fmt;

/// `.bpack` section tag for the Bi-Temporal Epoch CSR ledger (`TAG_BITEMPORAL_EPOCH = 22`).
pub const TAG_BITEMPORAL_EPOCH: u32 = 22;

/// Sentinel `invalid_at` epoch indicating a fact is currently active (`[valid_from, +inf)`).
pub const EPOCH_ACTIVE: u32 = u32::MAX;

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

/// 4-byte wire magic for `TAG_BITEMPORAL_EPOCH = 22` sections.
pub const BITEMPORAL_MAGIC: [u8; 4] = *b"BTEP";

/// Wire format version for `TAG_BITEMPORAL_EPOCH = 22`.
pub const BITEMPORAL_WIRE_VERSION: u16 = 1;

const HEADER_BYTES: usize = 32;
const ROW_WIRE_BYTES: usize = 24;
const RECEIPT_FIXED_WIRE_BYTES: usize = 12;
const CRC_TRAILER_BYTES: usize = 4;
const NONE_DENSE_ID_RAW: u32 = u32::MAX;

/// Domain-separated subject masks for compiling symbolic key-value and polarity assertions
/// into exact `f32` integer [`TypedConstraintAtom`]s without colliding with numeric properties.
const KV_LO16_SUBJ_XOR: u32 = 0x3C6E_F372;
const KV_HI16_SUBJ_XOR: u32 = 0xA5A5_5A5A;
const POLARITY_SUBJ_XOR: u32 = 0x5A5A_A5A5;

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
    pub const fn try_new(base_half_life_epochs: u32, eta_q16: u32) -> Result<Self, BiTemporalError> {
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

/// High-level symbolic assertion compiled into exact `f32` [`TypedConstraintAtom`]s for
/// unified Babelea Sigma `unsat_engine` / `muc_trace` contradiction detection.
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
    fn append_compiled_atoms(self, dense_id: u32, out: &mut Vec<TypedConstraintAtom>) {
        match self {
            Self::KeyValue {
                subj_hash32,
                prop_id,
                value_hash32,
            } => {
                // Split 32-bit value hash into two exact 16-bit integer `f32` atoms so all 2^32
                // distinct hashes remain collision-free without IEEE-754 24-bit mantissa rounding.
                let lo16 = (value_hash32 & 0xFFFF) as f32;
                let hi16 = (value_hash32 >> 16) as f32;
                out.push(TypedConstraintAtom::new(
                    dense_id,
                    subj_hash32 ^ KV_LO16_SUBJ_XOR,
                    prop_id,
                    ConstraintOp::Eq,
                    UnitDimension::Dimensionless,
                    lo16,
                    lo16,
                    VALID_DAY_MIN,
                    VALID_DAY_MAX,
                ));
                out.push(TypedConstraintAtom::new(
                    dense_id,
                    subj_hash32 ^ KV_HI16_SUBJ_XOR,
                    prop_id,
                    ConstraintOp::Eq,
                    UnitDimension::Dimensionless,
                    hi16,
                    hi16,
                    VALID_DAY_MIN,
                    VALID_DAY_MAX,
                ));
            }
            Self::Polarity {
                subj_hash32,
                prop_id,
                positive,
            } => {
                let val = if positive { 1.0_f32 } else { 0.0_f32 };
                out.push(TypedConstraintAtom::new(
                    dense_id,
                    subj_hash32 ^ POLARITY_SUBJ_XOR,
                    prop_id,
                    ConstraintOp::Eq,
                    UnitDimension::Dimensionless,
                    val,
                    val,
                    VALID_DAY_MIN,
                    VALID_DAY_MAX,
                ));
            }
        }
    }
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

    /// Full 2D bi-temporal query: returns `true` iff this fact was already ingested by
    /// `observed_ingested_epoch`, had entered validity by `valid_epoch`, and had not yet been
    /// invalidated as of `min(valid_epoch + 1, observed_ingested_epoch)`.
    #[inline]
    pub const fn is_bitemporally_visible_at(
        &self,
        valid_epoch: u32,
        observed_ingested_epoch: u32,
    ) -> bool {
        if self.ingested_epoch > observed_ingested_epoch {
            return false;
        }
        if self.valid_from > valid_epoch {
            return false;
        }
        self.invalid_at > valid_epoch || self.invalid_at > observed_ingested_epoch
    }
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

/// Ledger mutation error for [`BiTemporalEpochTable`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BiTemporalError {
    DuplicateDenseId {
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
}

impl fmt::Display for BiTemporalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateDenseId { dense_id } => {
                write!(f, "duplicate dense_id {dense_id} in BiTemporalEpochTable")
            }
            Self::NonMonotonicEpoch {
                latest_epoch,
                attempted_epoch,
            } => write!(
                f,
                "non-monotonic epoch {attempted_epoch} < current latest_epoch {latest_epoch}"
            ),
            Self::ReservedSentinelEpoch { epoch } => {
                write!(
                    f,
                    "epoch {epoch} is reserved for EPOCH_ACTIVE sentinel (u32::MAX)"
                )
            }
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
        }
    }
}

impl std::error::Error for BiTemporalCodecError {}

#[derive(Clone, Debug, Default, PartialEq)]
struct FactConstraintBundle {
    atoms: Vec<TypedConstraintAtom>,
    diffs: Vec<DifferenceConstraint>,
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
    latest_epoch: u32,
    decay_config: DecayConfig,
    victim_policy: VictimSelectionPolicy,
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
            latest_epoch: 0,
            decay_config: DecayConfig::default(),
            victim_policy: VictimSelectionPolicy::OlderEpochFirst,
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
            latest_epoch: 0,
            decay_config: validated,
            victim_policy,
        })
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

    /// Ingest a single [`EpochFactInput`] at monotonic `epoch`, automatically detecting any
    /// contradictions against active facts via Babelea Sigma `unsat_engine` / `muc_trace` and
    /// transitioning victim facts non-destructively (`invalid_at = epoch`).
    pub fn ingest_fact(
        &mut self,
        epoch: u32,
        input: EpochFactInput,
    ) -> Result<EpochIngestOutcome, BiTemporalError> {
        if epoch == EPOCH_ACTIVE {
            return Err(BiTemporalError::ReservedSentinelEpoch { epoch });
        }
        if epoch < self.latest_epoch {
            return Err(BiTemporalError::NonMonotonicEpoch {
                latest_epoch: self.latest_epoch,
                attempted_epoch: epoch,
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

        let prev_epoch = self.latest_epoch;
        self.latest_epoch = epoch;

        // If advancing to `epoch` newly activated any previously future-scheduled facts
        // (`prev_epoch < r.valid_from <= epoch`), reconcile them in deterministic order first.
        if epoch > prev_epoch {
            self.reconcile_newly_activated_between(prev_epoch, epoch);
        }

        let omega_q16 = compute_survival_omega_q16(&input.signals);
        let mut own_atoms: Vec<TypedConstraintAtom> = input
            .atoms
            .into_iter()
            .map(|mut a| {
                a.dense_id = input.dense_id;
                a
            })
            .collect();
        for assertion in input.assertions {
            assertion.append_compiled_atoms(input.dense_id, &mut own_atoms);
        }
        let own_diffs: Vec<DifferenceConstraint> = input
            .diff_constraints
            .into_iter()
            .map(|mut d| {
                d.dense_id = input.dense_id;
                d
            })
            .collect();

        let slot = self.rows.len();
        self.rows.push(BiTemporalEpochRow {
            dense_id: input.dense_id,
            ingested_epoch: epoch,
            valid_from,
            invalid_at: EPOCH_ACTIVE,
            superseded_by: None,
            survival_omega_q16: omega_q16,
            trust_tier: input.signals.trust_tier,
            cues: input.signals.cues,
        });
        self.id_to_slot.insert(input.dense_id, slot);
        self.constraints.push(FactConstraintBundle {
            atoms: own_atoms,
            diffs: own_diffs,
        });

        let receipts = if valid_from <= epoch {
            self.resolve_muc_conflicts_for_anchor(input.dense_id, epoch)
        } else {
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
    /// sequence, returning per-fact [`EpochIngestOutcome`]s.
    pub fn ingest_epoch_batch(
        &mut self,
        epoch: u32,
        inputs: &[EpochFactInput],
    ) -> Result<Vec<EpochIngestOutcome>, BiTemporalError> {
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
        for item in inputs {
            if self.id_to_slot.contains_key(&item.dense_id) || !seen_in_batch.insert(item.dense_id)
            {
                return Err(BiTemporalError::DuplicateDenseId {
                    dense_id: item.dense_id,
                });
            }
            if item.valid_from == Some(EPOCH_ACTIVE) {
                return Err(BiTemporalError::ReservedSentinelEpoch {
                    epoch: EPOCH_ACTIVE,
                });
            }
        }

        let mut outcomes = Vec::with_capacity(inputs.len());
        for item in inputs {
            outcomes.push(self.ingest_fact(epoch, item.clone())?);
        }
        Ok(outcomes)
    }

    fn reconcile_newly_activated_between(&mut self, prev_epoch: u32, new_epoch: u32) {
        let mut newly_active: Vec<(u32, u32)> = self
            .rows
            .iter()
            .filter(|r| {
                r.invalid_at == EPOCH_ACTIVE
                    && r.valid_from > prev_epoch
                    && r.valid_from <= new_epoch
            })
            .map(|r| (r.valid_from, r.dense_id))
            .collect();
        newly_active.sort_unstable();
        for (act_epoch, id) in newly_active {
            if self.is_active_at(id, act_epoch) {
                let _ = self.resolve_muc_conflicts_for_anchor(id, act_epoch);
            }
        }
    }

    fn resolve_muc_conflicts_for_anchor(
        &mut self,
        anchor_id: u32,
        epoch: u32,
    ) -> Vec<InvalidationReceipt> {
        let Some(&anchor_slot) = self.id_to_slot.get(&anchor_id) else {
            return Vec::new();
        };
        let own_atoms = self.constraints[anchor_slot].atoms.clone();
        let own_diffs = self.constraints[anchor_slot].diffs.clone();
        if own_atoms.is_empty() && own_diffs.is_empty() {
            return Vec::new();
        }

        let mut emitted = Vec::new();

        // Step 1: Self-contradiction check on `anchor_id` alone (1-element MUC).
        if check_neighborhood_satisfiability(&own_atoms, &own_diffs).is_unsat() {
            self.rows[anchor_slot].invalid_at = epoch;
            self.rows[anchor_slot].superseded_by = Some(anchor_id);
            let receipt = InvalidationReceipt {
                victim_id: anchor_id,
                killer_id: anchor_id,
                epoch,
                muc_fact_ids: vec![anchor_id],
            };
            self.receipts.push(receipt.clone());
            emitted.push(receipt);
            return emitted;
        }

        // Step 2: Gather constraints from all other currently active facts at `epoch`.
        let mut other_atoms = Vec::new();
        let mut other_diffs = Vec::new();
        for (slot, row) in self.rows.iter().enumerate() {
            if row.dense_id != anchor_id && row.is_active_at(epoch) {
                other_atoms.extend_from_slice(&self.constraints[slot].atoms);
                other_diffs.extend_from_slice(&self.constraints[slot].diffs);
            }
        }
        if other_atoms.is_empty() && other_diffs.is_empty() {
            return emitted;
        }

        let (mut rel_atoms, mut rel_diffs, _) =
            select_relevant_neighborhood(&own_atoms, &own_diffs, &other_atoms, &other_diffs);

        // Step 3: Iteratively extract verified 1-minimal MUCs and invalidate 1 victim per MUC
        // until the active connected neighborhood is completely satisfiable.
        loop {
            if !self.rows[anchor_slot].is_active_at(epoch) {
                break;
            }
            rel_atoms.retain(|a| self.is_active_at(a.dense_id, epoch));
            rel_diffs.retain(|d| self.is_active_at(d.dense_id, epoch));
            if rel_atoms.is_empty() && rel_diffs.is_empty() {
                break;
            }

            let mut combined_atoms = Vec::with_capacity(own_atoms.len() + rel_atoms.len());
            combined_atoms.extend_from_slice(&own_atoms);
            combined_atoms.extend_from_slice(&rel_atoms);

            let mut combined_diffs = Vec::with_capacity(own_diffs.len() + rel_diffs.len());
            combined_diffs.extend_from_slice(&own_diffs);
            combined_diffs.extend_from_slice(&rel_diffs);

            let maybe_muc: Option<MinimalUnsatCore> = if combined_atoms.len()
                <= MAX_NEIGHBORHOOD_ATOMS
                && combined_diffs.len() <= MAX_NEIGHBORHOOD_ATOMS
            {
                if check_neighborhood_satisfiability(&combined_atoms, &combined_diffs).is_sat() {
                    None
                } else {
                    extract_minimal_unsat_core(&combined_atoms, &combined_diffs)
                }
            } else {
                extract_mucs_for_target(&combined_atoms, &combined_diffs, Some(anchor_id), 1)
                    .into_iter()
                    .next()
            };

            let Some(muc) = maybe_muc else {
                break;
            };

            let (victim_id, killer_id) = self.pick_muc_victim_and_killer(&muc.dense_ids, anchor_id);
            let Some(&victim_slot) = self.id_to_slot.get(&victim_id) else {
                break;
            };

            self.rows[victim_slot].invalid_at = epoch;
            self.rows[victim_slot].superseded_by = Some(killer_id);

            let receipt = InvalidationReceipt {
                victim_id,
                killer_id,
                epoch,
                muc_fact_ids: muc.dense_ids,
            };
            self.receipts.push(receipt.clone());
            emitted.push(receipt);

            if victim_id == anchor_id {
                break;
            }
        }

        emitted
    }

    fn pick_muc_victim_and_killer(&self, muc_ids: &[u32], anchor_id: u32) -> (u32, u32) {
        if muc_ids.len() <= 1 {
            let only = muc_ids.first().copied().unwrap_or(anchor_id);
            return (only, anchor_id);
        }

        match self.victim_policy {
            VictimSelectionPolicy::OlderEpochFirst => {
                let victim = muc_ids
                    .iter()
                    .copied()
                    .filter(|&id| id != anchor_id)
                    .min_by_key(|&id| {
                        let r = &self.rows[self.id_to_slot[&id]];
                        (
                            r.valid_from,
                            r.ingested_epoch,
                            r.trust_tier.rank(),
                            r.dense_id,
                        )
                    })
                    .unwrap_or(anchor_id);
                (victim, anchor_id)
            }
            VictimSelectionPolicy::LowerTrustFirst => {
                let victim = muc_ids
                    .iter()
                    .copied()
                    .filter(|&id| id != anchor_id)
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
                (victim, anchor_id)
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
                let killer = if victim == anchor_id {
                    muc_ids
                        .iter()
                        .copied()
                        .filter(|&id| id != anchor_id)
                        .max_by_key(|&id| {
                            let r = &self.rows[self.id_to_slot[&id]];
                            (
                                r.trust_tier.rank(),
                                r.valid_from,
                                r.ingested_epoch,
                                core::cmp::Reverse(r.dense_id),
                            )
                        })
                        .unwrap_or(anchor_id)
                } else {
                    anchor_id
                };
                (victim, killer)
            }
        }
    }

    /// Verify formal satisfiability across all facts active at `as_of_epoch` by partitioning
    /// constraints into connected neighborhoods and running [`check_neighborhood_satisfiability`].
    pub fn verify_active_satisfiability_at(&self, as_of_epoch: u32) -> SatResult {
        let mut all_atoms = Vec::new();
        let mut all_diffs = Vec::new();
        for (slot, row) in self.rows.iter().enumerate() {
            if row.is_active_at(as_of_epoch) {
                all_atoms.extend_from_slice(&self.constraints[slot].atoms);
                all_diffs.extend_from_slice(&self.constraints[slot].diffs);
            }
        }
        if all_atoms.is_empty() && all_diffs.is_empty() {
            return SatResult::Sat;
        }
        if all_atoms.len() <= MAX_NEIGHBORHOOD_ATOMS && all_diffs.len() <= MAX_NEIGHBORHOOD_ATOMS {
            return check_neighborhood_satisfiability(&all_atoms, &all_diffs);
        }

        // Partition > 256 constraints by connected component so large multi-domain ledgers are
        // audited completely without hitting the 256-element single-call micro-solver cap.
        let mut visited_atoms = vec![false; all_atoms.len()];
        let mut visited_diffs = vec![false; all_diffs.len()];

        for i in 0..all_atoms.len() {
            if visited_atoms[i] {
                continue;
            }
            let seed_a = [all_atoms[i]];
            let (mut comp_a, comp_d, _) =
                select_relevant_neighborhood(&seed_a, &[], &all_atoms, &all_diffs);
            for (idx, a) in all_atoms.iter().enumerate() {
                if comp_a.contains(a) {
                    visited_atoms[idx] = true;
                }
            }
            for (idx, d) in all_diffs.iter().enumerate() {
                if comp_d.contains(d) {
                    visited_diffs[idx] = true;
                }
            }
            if !comp_a.contains(&all_atoms[i]) {
                comp_a.push(all_atoms[i]);
            }
            let res = check_neighborhood_satisfiability(&comp_a, &comp_d);
            if res.is_unsat() {
                return res;
            }
        }

        for j in 0..all_diffs.len() {
            if visited_diffs[j] {
                continue;
            }
            let seed_d = [all_diffs[j]];
            let (comp_a, mut comp_d, _) =
                select_relevant_neighborhood(&[], &seed_d, &all_atoms, &all_diffs);
            for (idx, d) in all_diffs.iter().enumerate() {
                if comp_d.contains(d) {
                    visited_diffs[idx] = true;
                }
            }
            if !comp_d.contains(&all_diffs[j]) {
                comp_d.push(all_diffs[j]);
            }
            let res = check_neighborhood_satisfiability(&comp_a, &comp_d);
            if res.is_unsat() {
                return res;
            }
        }

        SatResult::Sat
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

    /// Encode this table into a self-verifying `TAG_BITEMPORAL_EPOCH = 22` binary wire payload.
    pub fn encode_wire(&self) -> Vec<u8> {
        encode_bitemporal_epoch_section(self)
    }

    /// Decode and validate a `TAG_BITEMPORAL_EPOCH = 22` binary wire payload with zero panics.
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

/// Encode a [`BiTemporalEpochTable`] into a compact `TAG_BITEMPORAL_EPOCH = 22` wire section.
///
/// ### Wire Layout (Little-Endian)
/// - `0..32`: Fixed Header (`magic = "BTEP"`, `version = 1`, `flags = 0`, `tag = 22`,
///   `num_rows`, `num_receipts`, `latest_epoch`, `base_half_life_epochs`, `eta_q16`)
/// - `rows`: `num_rows * 24` bytes (`dense_id`, `ingested_epoch`, `valid_from`, `invalid_at`,
///   `superseded_by_raw`, `packed_omega_tier_cues`)
/// - `receipt_csr_offsets`: `(num_receipts + 1) * 4` bytes of `u32` monotonic CSR offsets
/// - `receipt_headers`: `num_receipts * 12` bytes (`victim_id`, `killer_id`, `epoch`)
/// - `receipt_muc_ids`: `total_muc_ids * 4` bytes of flattened `u32` MUC witness IDs
/// - `trailer`: 4-byte IEEE 802.3 CRC-32 over all preceding bytes
pub fn encode_bitemporal_epoch_section(table: &BiTemporalEpochTable) -> Vec<u8> {
    let num_rows = table.rows.len();
    let num_receipts = table.receipts.len();
    let total_muc_ids: usize = table.receipts.iter().map(|r| r.muc_fact_ids.len()).sum();

    let total_bytes = HEADER_BYTES
        + num_rows * ROW_WIRE_BYTES
        + (num_receipts + 1) * 4
        + num_receipts * RECEIPT_FIXED_WIRE_BYTES
        + total_muc_ids * 4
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

    let checksum = crc32(&out);
    out.extend_from_slice(&checksum.to_le_bytes());
    debug_assert_eq!(out.len(), total_bytes);
    out
}

/// Decode and validate a `TAG_BITEMPORAL_EPOCH = 22` wire section with zero panics and
/// fail-closed integrity checking (magic, version, flags, tag, CRC-32, bounds, and
/// `valid_from <= invalid_at` invariants).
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
    if version != BITEMPORAL_WIRE_VERSION {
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
    let offsets_start = rows_start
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
    let muc_flat_start = receipt_hdr_start
        .checked_add(receipt_hdr_bytes)
        .ok_or(BiTemporalCodecError::Truncated {
            needed: usize::MAX,
            actual: bytes.len(),
        })?;

    if muc_flat_start > payload_end {
        return Err(BiTemporalCodecError::Truncated {
            needed: muc_flat_start + CRC_TRAILER_BYTES,
            actual: bytes.len(),
        });
    }

    let mut rows = Vec::with_capacity(num_rows);
    let mut id_to_slot = HashMap::with_capacity(num_rows);
    let mut constraints = Vec::with_capacity(num_rows);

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
        if invalid_at != EPOCH_ACTIVE && invalid_at > latest_epoch {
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

        id_to_slot.insert(dense_id, i);
        rows.push(BiTemporalEpochRow {
            dense_id,
            ingested_epoch,
            valid_from,
            invalid_at,
            superseded_by,
            survival_omega_q16,
            trust_tier,
            cues,
        });
        constraints.push(FactConstraintBundle::default());
    }

    // Parse and validate monotonic receipt CSR offsets
    let mut receipt_offsets = Vec::with_capacity(offsets_count);
    for i in 0..offsets_count {
        let off = read_u32_le(bytes, offsets_start + i * 4)?;
        receipt_offsets.push(off);
    }
    if receipt_offsets[0] != 0 {
        return Err(BiTemporalCodecError::InvalidCsrOffsets);
    }
    for pair in receipt_offsets.windows(2) {
        if pair[0] > pair[1] {
            return Err(BiTemporalCodecError::InvalidCsrOffsets);
        }
    }

    let total_muc_ids = receipt_offsets[num_receipts] as usize;
    let muc_bytes = total_muc_ids
        .checked_mul(4)
        .ok_or(BiTemporalCodecError::InvalidCsrOffsets)?;
    let expected_payload_end =
        muc_flat_start
            .checked_add(muc_bytes)
            .ok_or(BiTemporalCodecError::LengthMismatch {
                expected: usize::MAX,
                actual: bytes.len(),
            })?;

    if expected_payload_end != payload_end {
        return Err(BiTemporalCodecError::LengthMismatch {
            expected: expected_payload_end + CRC_TRAILER_BYTES,
            actual: bytes.len(),
        });
    }

    let mut receipts = Vec::with_capacity(num_receipts);
    for i in 0..num_receipts {
        let hbase = receipt_hdr_start + i * RECEIPT_FIXED_WIRE_BYTES;
        let victim_id = read_u32_le(bytes, hbase)?;
        let killer_id = read_u32_le(bytes, hbase + 4)?;
        let epoch = read_u32_le(bytes, hbase + 8)?;

        if epoch == EPOCH_ACTIVE || epoch > latest_epoch || !id_to_slot.contains_key(&victim_id) {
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
            muc_fact_ids.push(fid);
        }

        receipts.push(InvalidationReceipt {
            victim_id,
            killer_id,
            epoch,
            muc_fact_ids,
        });
    }

    Ok(BiTemporalEpochTable {
        rows,
        id_to_slot,
        constraints,
        receipts,
        latest_epoch,
        decay_config,
        victim_policy: VictimSelectionPolicy::OlderEpochFirst,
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

        // Wire codec roundtrip
        let wire = table.encode_wire();
        let decoded = BiTemporalEpochTable::decode_wire(&wire).unwrap();
        assert_eq!(decoded.rows(), table.rows());
        assert_eq!(decoded.receipts(), table.receipts());
        assert_eq!(decoded.latest_epoch(), 4);
    }
}
