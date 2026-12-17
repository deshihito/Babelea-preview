//! Data-oblivious Pure Rust 3-bit `PolarQuant` + 1-bit `QJL` (`Quantized Johnson-Lindenstrauss`)
//! ultra-compressed in-memory vector & subspace index and `TAG_POLAR_QJL_INDEX = 23` wire codec
//! (Phase 20, Issue #157).
//!
//! Implements a zero-external-dependency, codebook-free, block-scale-free vector quantization
//! and asymmetric inner-product index inspired by Google TurboQuant (`PolarQuant` + `QJL`):
//! 1. **Deterministic Structured Orthogonal Rotation (`O(D log D)`)**:
//!    Pads arbitrary input dimension `d` (`1..=4096`) to power-of-two `D = max(2, d.next_power_of_two())`.
//!    For low dimensions (`D <= 32`, including `d = 1, 2`), interleaves 4 rounds of [`SplitMix64`]-seeded
//!    Rademacher sign flips, uniform even & cyclic-odd 2D Givens planar rotations, and Fast Walsh-Hadamard
//!    Transforms (`FWHT`) to guarantee continuous spherical isotropy on `S^{D-1}` (preventing discrete
//!    signed-permutation collapse). For high dimensions (`D >= 64`), applies 2-round flat-incoherent
//!    Rademacher + FWHT (`(1 / D) * D_3 * H_D * D_2 * H_D * D_1`) to maximally flatten heavy outlier
//!    spikes (`18x..45x`) with zero `O(D^2)` projection matrix storage.
//! 2. **Recursive Polar Coordinate Angle Quantization (`PolarQuant`)**:
//!    Stores **one** vector L2 norm (`f32`, 4 bytes total per vector — zero per-block FP16 scale
//!    constants), quantizes `D / 2` leaf angles on `[-pi, pi)` into uniform circular bins and
//!    `D / 2 - 1` internal positive-quadrant radius-pair angles on `[0, pi/2]` into level-specific
//!    spherical Lloyd-Max centroids (`p_l(phi) ~ sin^(2^(l-1) - 1)(2 * phi)`), supporting both
//!    `angle_bits = 2` (exact `3.0 bits/dim` total with 1-bit QJL, `> 10x` compression vs FP32 at
//!    `d >= 256`) and `angle_bits = 3` (`4.0 bits/dim` total with 1-bit QJL, `> 7.3x` compression
//!    vs FP32).
//! 3. **1-bit QJL Unbiased Residual Estimator (`popcnt` bit-plane engine)**:
//!    Projects the first-stage reconstruction residual `r = u - u_hat` through an independent
//!    [`SplitMix64`]-seeded structured orthogonal rotation `S(r)`, packs its 1-bit signs into `u64`
//!    words, and evaluates the matched unbiased asymmetric residual inner-product correction
//!    (exact finite-`D` Wallis spherical `1 / (D * E[|z_0|])` for `D <= 32`, Gaussian-CLT
//!    `sqrt(pi / (2D))` for `D >= 64`) via `u64::count_ones` (`popcnt`) over 8-bit query bit-planes.
//! 4. **Self-Verifying Binary Wire Codec ([`TAG_POLAR_QJL_INDEX`] `= 23`)**:
//!    Little-endian header, IEEE 802.3 CRC-32 trailer, overflow-checked fail-closed reader, and
//!    deterministic tie-broken Top-K search (`(doc_id, score)`).

use crate::ingest::media_deflate::crc32;
use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI, TAU};
use std::fmt;

/// `.bpack` v0.6.0 section tag for the compressed `PolarQuant + 1-bit QJL` vector index.
pub const TAG_POLAR_QJL_INDEX: u32 = 23;

/// Minimum supported original vector dimension (`d >= 1`).
pub const MIN_POLAR_QJL_DIM: usize = 1;

/// Maximum supported original vector dimension (`d <= 4096`).
pub const MAX_POLAR_QJL_DIM: usize = 4096;

/// Default deterministic [`SplitMix64`] master seed (`"POLARQJL"` in ASCII big-endian).
pub const DEFAULT_POLAR_QJL_SEED: u64 = 0x504F_4C41_5251_4A4C;

const POLAR_QJL_MAGIC: [u8; 4] = *b"BPQJ";
const POLAR_QJL_VERSION: u32 = 1;
const HEADER_BYTES: usize = 40;
const TRAILER_CRC32_BYTES: usize = 4;

const FLAG_QJL_ENABLED: u8 = 0x01;
const FLAG_HAS_CUSTOM_IDS: u8 = 0x02;
const VALID_FLAGS_MASK: u8 = FLAG_QJL_ENABLED | FLAG_HAS_CUSTOM_IDS;

const PRIMARY_ROTATION_DOMAIN: u64 = 0x9E37_79B9_7F4A_7C15;
const QJL_ROTATION_DOMAIN: u64 = 0xD1B5_4A32_D192_ED03;

/// Number of interleaved `(Rademacher -> Givens_even -> Givens_odd -> FWHT)` rounds.
/// Four rounds yield exact power-of-two `1 / D` normalization per pair of rounds and continuous
/// spherical isotropy across every supported padded dimension `D in {2, 4, ..., 4096}`.
const ROTATION_ROUNDS: usize = 4;

/// Stack scratch threshold (in `f64` elements) for zero-allocation rotation execution.
const STACK_ROTATION_DIM: usize = 512;

/// Fixed-point Q2.14 scale (`16384.0`) encoding `||r||_2 / ||x||_2` in `[0.0, 4.0)`.
const RESIDUAL_RATIO_Q14_SCALE: f32 = 16384.0;

// ============================================================================
// Precomputed Data-Oblivious Spherical Lloyd-Max Tables (Levels 1..=12)
// ============================================================================

const LEAF_COS_SIN_2BIT: [(f32, f32); 4] = [
    (-FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
    (FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
    (FRAC_1_SQRT_2, FRAC_1_SQRT_2),
    (-FRAC_1_SQRT_2, FRAC_1_SQRT_2),
];

#[allow(clippy::excessive_precision)]
const LEAF_COS_SIN_3BIT: [(f32, f32); 8] = [
    (-0.92387953, -0.38268343),
    (-0.38268343, -0.92387953),
    (0.38268343, -0.92387953),
    (0.92387953, -0.38268343),
    (0.92387953, 0.38268343),
    (0.38268343, 0.92387953),
    (-0.38268343, 0.92387953),
    (-0.92387953, 0.38268343),
];

#[allow(clippy::approx_constant, clippy::excessive_precision)]
const QUADRANT_THRESHOLDS_2BIT: [[f32; 3]; 11] = [
    [0.47200500, 0.78538654, 1.09877471], // level 2 (dof = 2)
    [0.55046645, 0.78538663, 1.02031270], // level 3 (dof = 4)
    [0.61514954, 0.78538667, 0.95562931], // level 4 (dof = 8)
    [0.66376572, 0.78538669, 0.90701300], // level 5 (dof = 16)
    [0.69900163, 0.78539816, 0.87179470], // level 6 (dof = 32)
    [0.72417965, 0.78539816, 0.84661668], // level 7 (dof = 64)
    [0.74205605, 0.78538670, 0.82872256], // level 8 (dof = 128)
    [0.75474646, 0.78539816, 0.81604987], // level 9 (dof = 256)
    [0.76371788, 0.78539816, 0.80707845], // level 10 (dof = 512)
    [0.77006531, 0.78539816, 0.80073101], // level 11 (dof = 1024)
    [0.77455720, 0.78539816, 0.79623913], // level 12 (dof = 2048)
];

#[allow(clippy::approx_constant, clippy::excessive_precision)]
const QUADRANT_COS_SIN_2BIT: [[(f32, f32); 4]; 11] = [
    [
        (0.95234376, 0.30502682),
        (0.80563876, 0.59240712),
        (0.59242584, 0.80562499),
        (0.30503634, 0.95234071),
    ],
    [
        (0.91042463, 0.41367498),
        (0.78105305, 0.62446468),
        (0.62448270, 0.78103864),
        (0.41368527, 0.91041996),
    ],
    [
        (0.86564557, 0.50065731),
        (0.76100132, 0.64875033),
        (0.64876783, 0.76098640),
        (0.50066765, 0.86563959),
    ],
    [
        (0.82614283, 0.56346075),
        (0.74586585, 0.66609619),
        (0.66611331, 0.74585056),
        (0.56347088, 0.82613593),
    ],
    [
        (0.79452552, 0.60723077),
        (0.73479446, 0.67828983),
        (0.67828983, 0.73479446),
        (0.60723077, 0.79452552),
    ],
    [
        (0.77045722, 0.63749171),
        (0.72681640, 0.68683180),
        (0.68683180, 0.72681640),
        (0.63749171, 0.77045722),
    ],
    [
        (0.75264447, 0.65842714),
        (0.72111566, 0.69281470),
        (0.69283123, 0.72109978),
        (0.65843656, 0.75263623),
    ],
    [
        (0.73965625, 0.67298487),
        (0.71703575, 0.69703640),
        (0.69703640, 0.71703575),
        (0.67298487, 0.73965625),
    ],
    [
        (0.73029758, 0.68312916),
        (0.71414327, 0.69999956),
        (0.69999956, 0.71414327),
        (0.68312916, 0.73029758),
    ],
    [
        (0.72359124, 0.69022874),
        (0.71209018, 0.70208801),
        (0.70208801, 0.71209018),
        (0.69022874, 0.72359124),
    ],
    [
        (0.71880367, 0.69521312),
        (0.71063355, 0.70356234),
        (0.70356234, 0.71063355),
        (0.69521312, 0.71880367),
    ],
];

#[allow(clippy::approx_constant, clippy::excessive_precision)]
const QUADRANT_THRESHOLDS_3BIT: [[f32; 7]; 11] = [
    [
        0.28430859, 0.46419672, 0.62777809, 0.78538642, 0.94300239, 1.10659550, 1.28648774,
    ],
    [
        0.39046613, 0.53970568, 0.66645282, 0.78539816, 0.90434350, 1.03109064, 1.18033019,
    ],
    [
        0.49080552, 0.60528608, 0.69885931, 0.78538273, 0.87190960, 0.96549070, 1.07997681,
    ],
    [
        0.57186013, 0.65600596, 0.72347210, 0.78538276, 0.84729347, 0.91475991, 0.99890780,
    ],
    [
        0.63264684, 0.69325381, 0.74139238, 0.78539816, 0.82940394, 0.87754251, 0.93814949,
    ],
    [
        0.67678968, 0.72003170, 0.75421231, 0.78539816, 0.81658402, 0.85076462, 0.89400664,
    ],
    [
        0.70839340, 0.73909942, 0.76331098, 0.78538278, 0.80745793, 0.83167732, 0.86238857,
    ],
    [
        0.73089952, 0.75265879, 0.76979330, 0.78539816, 0.80100303, 0.81813754, 0.83989681,
    ],
    [
        0.74683312, 0.76224083, 0.77436427, 0.78539816, 0.79643206, 0.80855550, 0.82396320,
    ],
    [
        0.75814117, 0.76903839, 0.77760350, 0.78539816, 0.79319283, 0.80175794, 0.81265516,
    ],
    [
        0.76612252, 0.77383368, 0.77989272, 0.78539816, 0.79090360, 0.79696264, 0.80467381,
    ],
];

#[allow(clippy::approx_constant, clippy::excessive_precision)]
const QUADRANT_COS_SIN_3BIT: [[(f32, f32); 8]; 11] = [
    [
        (0.98227946, 0.18742214),
        (0.92863494, 0.37099482),
        (0.85340488, 0.52124860),
        (0.76015623, 0.64974033),
        (0.64975819, 0.76014097),
        (0.52125561, 0.85340060),
        (0.37099482, 0.92863494),
        (0.18742214, 0.98227946),
    ],
    [
        (0.95304608, 0.30282531),
        (0.89007962, 0.45580508),
        (0.82185610, 0.56969514),
        (0.74732398, 0.66445983),
        (0.66445983, 0.74732398),
        (0.56969514, 0.82185610),
        (0.45580508, 0.89007962),
        (0.30282531, 0.95304608),
    ],
    [
        (0.91067502, 0.41312347),
        (0.84951565, 0.52756341),
        (0.79314395, 0.60903422),
        (0.73652609, 0.67640914),
        (0.67643187, 0.73650521),
        (0.60905323, 0.79312935),
        (0.52757627, 0.84950767),
        (0.41313518, 0.91066971),
    ],
    [
        (0.86600845, 0.50002937),
        (0.81382757, 0.58110644),
        (0.77001967, 0.63802014),
        (0.72825793, 0.68530313),
        (0.68532558, 0.72823681),
        (0.63804377, 0.77000009),
        (0.58113104, 0.81381000),
        (0.50005236, 0.86599517),
    ],
    [
        (0.82661255, 0.56277144),
        (0.78533520, 0.61907077),
        (0.75249852, 0.65859394),
        (0.72218794, 0.69169688),
        (0.69169688, 0.72218794),
        (0.65859394, 0.75249852),
        (0.61907077, 0.78533520),
        (0.56277144, 0.82661255),
    ],
    [
        (0.79498300, 0.60663171),
        (0.76370551, 0.64556479),
        (0.73961323, 0.67303214),
        (0.71782448, 0.69622411),
        (0.69622411, 0.71782448),
        (0.67303214, 0.73961323),
        (0.64556479, 0.76370551),
        (0.60663171, 0.79498300),
    ],
    [
        (0.77084082, 0.63702781),
        (0.74773601, 0.66399613),
        (0.73029109, 0.68313609),
        (0.71471933, 0.69941138),
        (0.69943337, 0.71469781),
        (0.68315367, 0.73027465),
        (0.66400743, 0.74772598),
        (0.63703831, 0.77083215),
    ],
    [
        (0.75291971, 0.65811239),
        (0.73611074, 0.67686112),
        (0.72357580, 0.69024493),
        (0.71248773, 0.70168457),
        (0.70168457, 0.71248773),
        (0.69024493, 0.72357580),
        (0.67686112, 0.73611074),
        (0.65811239, 0.75291971),
    ],
    [
        (0.73987269, 0.67274691),
        (0.72775668, 0.68583542),
        (0.71879374, 0.69522339),
        (0.71091502, 0.70327792),
        (0.70327792, 0.71091502),
        (0.69522339, 0.71879374),
        (0.68583542, 0.72775668),
        (0.67274691, 0.73987269),
    ],
    [
        (0.73044023, 0.68297662),
        (0.72176154, 0.69214180),
        (0.71538284, 0.69873270),
        (0.70979968, 0.70440359),
        (0.70440359, 0.70979968),
        (0.69873270, 0.71538284),
        (0.69214180, 0.72176154),
        (0.68297662, 0.73044023),
    ],
    [
        (0.72369304, 0.69012200),
        (0.71750163, 0.69655683),
        (0.71296411, 0.70120053),
        (0.70900823, 0.70520021),
        (0.70520021, 0.70900823),
        (0.70120053, 0.71296411),
        (0.69655683, 0.71750163),
        (0.69012200, 0.72369304),
    ],
];

// ============================================================================
// Configuration & Error Types
// ============================================================================

/// Configuration for [`PolarQjlIndex`] quantization and deterministic orthogonal projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolarQjlConfig {
    /// Bits per polar angle (`2` or `3`):
    /// - `2`: `2 * (D - 1)` polar bits + `D` QJL bits = `3.0 bits/dim` (`> 10x` compression at `d >= 256`).
    /// - `3`: `3 * (D - 1)` polar bits + `D` QJL bits = `4.0 bits/dim` (`> 7.3x` compression vs FP32).
    pub angle_bits: u8,
    /// Enables the 1-bit `QJL` unbiased residual inner-product estimator (`true` by default).
    pub qjl_enabled: bool,
    /// Master seed for [`SplitMix64`] Rademacher sign flips and Givens angles in both `PolarQuant` and `QJL` rotations.
    pub seed: u64,
}

impl Default for PolarQjlConfig {
    fn default() -> Self {
        Self::polar3_qjl1()
    }
}

impl PolarQjlConfig {
    /// Default 3-bit `PolarQuant` angle quantization + 1-bit `QJL` residual estimator (`> 7.3x` vs FP32).
    #[inline]
    #[must_use]
    pub const fn polar3_qjl1() -> Self {
        Self {
            angle_bits: 3,
            qjl_enabled: true,
            seed: DEFAULT_POLAR_QJL_SEED,
        }
    }

    /// Ultra-compact 3.0-bit/dim total mode (`2`-bit `PolarQuant` angles + `1`-bit `QJL`, `> 10x` vs FP32 at `d >= 256`).
    #[inline]
    #[must_use]
    pub const fn turbo_3bit() -> Self {
        Self {
            angle_bits: 2,
            qjl_enabled: true,
            seed: DEFAULT_POLAR_QJL_SEED,
        }
    }

    /// Sets `angle_bits` (`2` or `3`).
    #[inline]
    #[must_use]
    pub const fn with_angle_bits(mut self, angle_bits: u8) -> Self {
        self.angle_bits = angle_bits;
        self
    }

    /// Enables or disables the 1-bit `QJL` residual estimator.
    #[inline]
    #[must_use]
    pub const fn with_qjl(mut self, enabled: bool) -> Self {
        self.qjl_enabled = enabled;
        self
    }

    /// Overrides the [`SplitMix64`] master seed.
    #[inline]
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Errors produced during [`PolarQjlIndex`] construction, querying, or [`TAG_POLAR_QJL_INDEX`] wire decoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PolarQjlError {
    InvalidDimension(usize),
    DimensionMismatch { expected: usize, actual: usize },
    IdCountMismatch { ids: usize, vectors: usize },
    InvalidAngleBits(u8),
    NonFiniteValue,
    DocIdOverflow,
    IndexOutOfBounds { index: usize, len: usize },
    InvalidMagic,
    UnsupportedVersion(u32),
    UnexpectedTag(u32),
    InvalidFlags(u8),
    InvalidHeader(&'static str),
    TruncatedInput,
    LengthMismatch { expected: usize, actual: usize },
    ChecksumMismatch { expected: u32, actual: u32 },
    CorruptPayload(&'static str),
}

impl fmt::Display for PolarQjlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimension(d) => write!(
                f,
                "invalid PolarQJL dimension {d} (expected {MIN_POLAR_QJL_DIM}..={MAX_POLAR_QJL_DIM})"
            ),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "vector dimension mismatch: expected {expected}, got {actual}")
            }
            Self::IdCountMismatch { ids, vectors } => {
                write!(f, "doc_id count {ids} does not match vector count {vectors}")
            }
            Self::InvalidAngleBits(b) => {
                write!(f, "invalid PolarQuant angle_bits {b} (expected 2 or 3)")
            }
            Self::NonFiniteValue => write!(f, "vector contains NaN, infinite, or overflowing float"),
            Self::DocIdOverflow => write!(f, "auto-assigned document ID overflowed u32::MAX"),
            Self::IndexOutOfBounds { index, len } => {
                write!(f, "vector index {index} out of bounds for len {len}")
            }
            Self::InvalidMagic => write!(f, "invalid PolarQJL wire magic (expected BPQJ)"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported PolarQJL wire version {v}"),
            Self::UnexpectedTag(t) => write!(
                f,
                "unexpected section tag {t} (expected {TAG_POLAR_QJL_INDEX})"
            ),
            Self::InvalidFlags(fl) => write!(f, "unsupported PolarQJL header flags {fl:#04x}"),
            Self::InvalidHeader(msg) => write!(f, "invalid PolarQJL wire header: {msg}"),
            Self::TruncatedInput => write!(f, "truncated PolarQJL binary payload"),
            Self::LengthMismatch { expected, actual } => write!(
                f,
                "PolarQJL payload byte length mismatch: expected {expected}, got {actual}"
            ),
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                "PolarQJL CRC-32 mismatch: expected {expected:#010x}, got {actual:#010x}"
            ),
            Self::CorruptPayload(msg) => write!(f, "corrupt PolarQJL payload: {msg}"),
        }
    }
}

impl std::error::Error for PolarQjlError {}

// ============================================================================
// SplitMix64, CRC-32, and Continuous Structured Givens + FWHT Orthogonal Rotation
// ============================================================================

/// Computes IEEE 802.3 CRC-32 over `data` via [`crate::ingest::media_deflate::crc32`].
#[inline]
#[must_use]
pub fn crc32_ieee(data: &[u8]) -> u32 {
    crc32(data)
}

/// Deterministic `SplitMix64` pseudo-random generator used for Rademacher sign masks and Givens angles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new [`SplitMix64`] stream initialized with `seed`.
    #[inline]
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances the state and returns the next 64-bit pseudo-random word.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Maps original dimension `dim` (`1..=4096`) to its padded power-of-two rotation dimension `D` (`2..=4096`).
#[inline]
pub const fn padded_power_of_two_dim(dim: usize) -> Result<usize, PolarQjlError> {
    if dim < MIN_POLAR_QJL_DIM || dim > MAX_POLAR_QJL_DIM {
        return Err(PolarQjlError::InvalidDimension(dim));
    }
    let base = if dim < 2 { 2 } else { dim };
    Ok(base.next_power_of_two())
}

/// In-place unnormalized Fast Walsh-Hadamard Transform (`H_D`) in `O(D log D)` additions/subtractions.
///
/// `buf.len()` must be a power of two (`>= 1`).
pub fn fwht_inplace(buf: &mut [f32]) {
    let d = buf.len();
    debug_assert!(d.is_power_of_two());
    let mut h = 1usize;
    while h < d {
        let step = h << 1;
        let mut base = 0usize;
        while base < d {
            for j in 0..h {
                let a = buf[base + j];
                let b = buf[base + h + j];
                buf[base + j] = a + b;
                buf[base + h + j] = a - b;
            }
            base += step;
        }
        h = step;
    }
}

#[inline]
fn fwht_inplace_f64(buf: &mut [f64]) {
    let d = buf.len();
    debug_assert!(d.is_power_of_two());
    let mut h = 1usize;
    while h < d {
        let step = h << 1;
        let mut base = 0usize;
        while base < d {
            for j in 0..h {
                let a = buf[base + j];
                let b = buf[base + h + j];
                buf[base + j] = a + b;
                buf[base + h + j] = a - b;
            }
            base += step;
        }
        h = step;
    }
}

/// Bit-canonicalized `(cos(theta), sin(theta))` planar rotation coefficients in `f64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GivensPair {
    cos_bits: u64,
    sin_bits: u64,
}

impl GivensPair {
    #[inline]
    fn from_rng(rng: &mut SplitMix64) -> Self {
        let unit = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let theta = unit * std::f64::consts::TAU;
        let (s, c) = theta.sin_cos();
        let c_norm = if c == 0.0 { 0.0 } else { c };
        let s_norm = if s == 0.0 { 0.0 } else { s };
        Self {
            cos_bits: c_norm.to_bits(),
            sin_bits: s_norm.to_bits(),
        }
    }

    #[inline]
    fn cos_sin(self) -> (f64, f64) {
        (f64::from_bits(self.cos_bits), f64::from_bits(self.sin_bits))
    }
}

/// Continuous-isotropic structured orthogonal rotation (`U^T U = I_D`, `O(D log D)` execution).
///
/// - For `D <= 32` (`d = 1..=32`): applies 4 rounds of interleaved Rademacher sign flips, uniform
///   2D Givens planar rotations (even pairs `(2k, 2k+1)` and cyclic odd pairs `(2k+1, 2k+2 mod D)`),
///   and `FWHT`, achieving genuine continuous spherical uniformity on `S^{D-1}` (eliminating the
///   discrete signed-permutation collapse of pure Rademacher+FWHT at `d = 1, 2`).
/// - For `D >= 64` (`d = 33..=4096`): applies flat-incoherent 2-round Rademacher + `FWHT`
///   (`(1 / D) * D_3 * H_D * D_2 * H_D * D_1`) to crush heavy coordinate-aligned outlier spikes
///   with zero Givens memory overhead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructuredOrthogonalRotation {
    orig_dim: usize,
    padded_dim: usize,
    full_spherical: bool,
    signs: [Vec<u64>; ROTATION_ROUNDS + 1],
    givens_even: [Vec<GivensPair>; ROTATION_ROUNDS],
    givens_odd: [Vec<GivensPair>; ROTATION_ROUNDS],
}

impl StructuredOrthogonalRotation {
    /// Constructs the primary `PolarQuant` structured orthogonal rotation for `orig_dim` (`1..=4096`).
    pub fn new(orig_dim: usize, seed: u64) -> Result<Self, PolarQjlError> {
        let padded_dim = padded_power_of_two_dim(orig_dim)?;
        Self::build_with_mode(orig_dim, padded_dim, seed, padded_dim <= 32)
    }

    /// Constructs a spherical-isotropic orthogonal projection for 1-bit `QJL`.
    pub fn new_spherical_qjl(orig_dim: usize, seed: u64) -> Result<Self, PolarQjlError> {
        let padded_dim = padded_power_of_two_dim(orig_dim)?;
        Self::build_with_mode(orig_dim, padded_dim, seed, padded_dim <= 32)
    }

    fn build_with_mode(
        orig_dim: usize,
        padded_dim: usize,
        seed: u64,
        full_spherical: bool,
    ) -> Result<Self, PolarQjlError> {
        let words = padded_dim.div_ceil(64);
        let half = padded_dim / 2;
        let mut rng = SplitMix64::new(seed);

        let sign_rounds = if full_spherical { ROTATION_ROUNDS + 1 } else { 3 };
        let signs: [Vec<u64>; ROTATION_ROUNDS + 1] = std::array::from_fn(|r| {
            if r >= sign_rounds {
                Vec::new()
            } else {
                let mut v = Vec::with_capacity(words);
                for _ in 0..words {
                    v.push(rng.next_u64());
                }
                v
            }
        });
        let givens_even: [Vec<GivensPair>; ROTATION_ROUNDS] = std::array::from_fn(|_| {
            if !full_spherical {
                Vec::new()
            } else {
                let mut v = Vec::with_capacity(half);
                for _ in 0..half {
                    v.push(GivensPair::from_rng(&mut rng));
                }
                v
            }
        });
        let givens_odd: [Vec<GivensPair>; ROTATION_ROUNDS] = std::array::from_fn(|_| {
            if !full_spherical || padded_dim < 4 {
                Vec::new()
            } else {
                let mut v = Vec::with_capacity(half);
                for _ in 0..half {
                    v.push(GivensPair::from_rng(&mut rng));
                }
                v
            }
        });

        Ok(Self {
            orig_dim,
            padded_dim,
            full_spherical,
            signs,
            givens_even,
            givens_odd,
        })
    }

    /// Original unpadded dimension `d`.
    #[inline]
    #[must_use]
    pub const fn orig_dim(&self) -> usize {
        self.orig_dim
    }

    /// Power-of-two rotation dimension `D`.
    #[inline]
    #[must_use]
    pub const fn padded_dim(&self) -> usize {
        self.padded_dim
    }

    /// Zero-pads `input` (`len == orig_dim` or `len == padded_dim`) into `out` (`len == padded_dim`)
    /// and applies the structured orthogonal transform `U`.
    pub fn forward(&self, input: &[f32], out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.padded_dim);
        debug_assert!(input.len() == self.orig_dim || input.len() == self.padded_dim);

        let copy_len = input.len().min(self.padded_dim);
        if !self.full_spherical && input[..copy_len].iter().all(|x| x.abs() <= 1.0e30) {
            out[..copy_len].copy_from_slice(&input[..copy_len]);
            if copy_len < self.padded_dim {
                out[copy_len..].fill(0.0);
            }
            apply_rademacher_signs_f32(out, &self.signs[0]);
            fwht_inplace(out);
            apply_rademacher_signs_f32(out, &self.signs[1]);
            fwht_inplace(out);
            let inv_d = 1.0 / (self.padded_dim as f32);
            apply_rademacher_signs_and_scale_f32(out, &self.signs[2], inv_d);
            return;
        }

        let mut stack_buf = [0.0f64; STACK_ROTATION_DIM];
        let mut heap_buf = Vec::new();
        let work: &mut [f64] = if self.padded_dim <= STACK_ROTATION_DIM {
            &mut stack_buf[..self.padded_dim]
        } else {
            heap_buf.resize(self.padded_dim, 0.0);
            &mut heap_buf
        };

        let copy_len = input.len().min(self.padded_dim);
        for (dst, &src) in work[..copy_len].iter_mut().zip(input[..copy_len].iter()) {
            *dst = f64::from(src);
        }
        if copy_len < self.padded_dim {
            work[copy_len..].fill(0.0);
        }

        let inv_d = 1.0 / (self.padded_dim as f64);
        if self.full_spherical {
            for round in 0..ROTATION_ROUNDS {
                apply_rademacher_signs_f64(work, &self.signs[round]);
                apply_givens_even_f64(work, &self.givens_even[round], false);
                if self.padded_dim >= 4 {
                    apply_givens_odd_cyclic_f64(work, &self.givens_odd[round], false);
                }
                fwht_inplace_f64(work);
                if round == 1 || round == 3 {
                    for v in work.iter_mut() {
                        *v *= inv_d;
                    }
                }
            }
            apply_rademacher_signs_f64(work, &self.signs[ROTATION_ROUNDS]);
        } else {
            apply_rademacher_signs_f64(work, &self.signs[0]);
            fwht_inplace_f64(work);
            apply_rademacher_signs_f64(work, &self.signs[1]);
            fwht_inplace_f64(work);
            apply_rademacher_signs_f64(work, &self.signs[2]);
            for v in work.iter_mut() {
                *v *= inv_d;
            }
        }

        for (dst, &src) in out.iter_mut().zip(work.iter()) {
            let val = src as f32;
            *dst = if val == 0.0 { 0.0 } else { val };
        }
    }

    /// Applies the exact transpose/inverse `U^T` and copies the leading `orig_dim` coordinates into `out_orig`.
    pub fn inverse_to_orig(&self, rotated: &[f32], scratch: &mut [f32], out_orig: &mut [f32]) {
        debug_assert_eq!(rotated.len(), self.padded_dim);
        debug_assert_eq!(scratch.len(), self.padded_dim);
        debug_assert_eq!(out_orig.len(), self.orig_dim);

        let mut stack_buf = [0.0f64; STACK_ROTATION_DIM];
        let mut heap_buf = Vec::new();
        let work: &mut [f64] = if self.padded_dim <= STACK_ROTATION_DIM {
            &mut stack_buf[..self.padded_dim]
        } else {
            heap_buf.resize(self.padded_dim, 0.0);
            &mut heap_buf
        };

        for (dst, &src) in work.iter_mut().zip(rotated.iter()) {
            *dst = f64::from(src);
        }

        let inv_d = 1.0 / (self.padded_dim as f64);
        if self.full_spherical {
            apply_rademacher_signs_f64(work, &self.signs[ROTATION_ROUNDS]);
            for round in (0..ROTATION_ROUNDS).rev() {
                if round == 1 || round == 3 {
                    for v in work.iter_mut() {
                        *v *= inv_d;
                    }
                }
                fwht_inplace_f64(work);
                if self.padded_dim >= 4 {
                    apply_givens_odd_cyclic_f64(work, &self.givens_odd[round], true);
                }
                apply_givens_even_f64(work, &self.givens_even[round], true);
                apply_rademacher_signs_f64(work, &self.signs[round]);
            }
        } else {
            apply_rademacher_signs_f64(work, &self.signs[2]);
            fwht_inplace_f64(work);
            apply_rademacher_signs_f64(work, &self.signs[1]);
            fwht_inplace_f64(work);
            apply_rademacher_signs_f64(work, &self.signs[0]);
            for v in work.iter_mut() {
                *v *= inv_d;
            }
        }

        for (dst, &src) in scratch.iter_mut().zip(work.iter()) {
            let val = src as f32;
            *dst = if val == 0.0 { 0.0 } else { val };
        }
        out_orig.copy_from_slice(&scratch[..self.orig_dim]);
    }
}

#[inline]
fn apply_rademacher_signs_f32(buf: &mut [f32], mask_words: &[u64]) {
    for (w_idx, chunk) in buf.chunks_mut(64).enumerate() {
        let word = mask_words[w_idx];
        for (bit, val) in chunk.iter_mut().enumerate() {
            let sign_flip = (((word >> bit) & 1) ^ 1) << 31;
            *val = f32::from_bits(val.to_bits() ^ (sign_flip as u32));
        }
    }
}

#[inline]
fn apply_rademacher_signs_and_scale_f32(buf: &mut [f32], mask_words: &[u64], scale: f32) {
    for (w_idx, chunk) in buf.chunks_mut(64).enumerate() {
        let word = mask_words[w_idx];
        for (bit, val) in chunk.iter_mut().enumerate() {
            let sign_flip = (((word >> bit) & 1) ^ 1) << 31;
            let signed = f32::from_bits(val.to_bits() ^ (sign_flip as u32));
            *val = signed * scale;
        }
    }
}

#[inline]
fn apply_rademacher_signs_f64(buf: &mut [f64], mask_words: &[u64]) {
    for (w_idx, chunk) in buf.chunks_mut(64).enumerate() {
        let word = mask_words[w_idx];
        for (bit, val) in chunk.iter_mut().enumerate() {
            let sign_flip = (((word >> bit) & 1) ^ 1) << 63;
            *val = f64::from_bits(val.to_bits() ^ sign_flip);
        }
    }
}

#[inline]
fn apply_givens_even_f64(buf: &mut [f64], pairs: &[GivensPair], transpose: bool) {
    for (k, &gp) in pairs.iter().enumerate() {
        let (c, s) = gp.cos_sin();
        let a = 2 * k;
        let b = a + 1;
        let xa = buf[a];
        let xb = buf[b];
        if transpose {
            buf[a] = xa * c + xb * s;
            buf[b] = -xa * s + xb * c;
        } else {
            buf[a] = xa * c - xb * s;
            buf[b] = xa * s + xb * c;
        }
    }
}

#[inline]
fn apply_givens_odd_cyclic_f64(buf: &mut [f64], pairs: &[GivensPair], transpose: bool) {
    let d = buf.len();
    let last_k = pairs.len() - 1;
    for (k, &gp) in pairs[..last_k].iter().enumerate() {
        let (c, s) = gp.cos_sin();
        let a = 2 * k + 1;
        let b = a + 1;
        let xa = buf[a];
        let xb = buf[b];
        if transpose {
            buf[a] = xa * c + xb * s;
            buf[b] = -xa * s + xb * c;
        } else {
            buf[a] = xa * c - xb * s;
            buf[b] = xa * s + xb * c;
        }
    }
    let (c, s) = pairs[last_k].cos_sin();
    let a = d - 1;
    let xa = buf[a];
    let xb = buf[0];
    if transpose {
        buf[a] = xa * c + xb * s;
        buf[0] = -xa * s + xb * c;
    } else {
        buf[a] = xa * c - xb * s;
        buf[0] = xa * s + xb * c;
    }
}

/// Exact unbiased 1-bit QJL scaling factor `1 / (D * E[|z_0|])` for `z ~ Uniform(S^{D-1})`.
///
/// Uses the exact Wallis recurrence `c(2) = pi / 4` and `c(2k + 2) = c(2k) * (2k + 1) / (2k + 2)`
/// for even `D = 2m`, eliminating finite-`D` spherical bias across `D = 2, 4, 8, ..., 4096`.
#[inline]
#[must_use]
fn qjl_spherical_scale(padded_dim: usize) -> f32 {
    debug_assert!(padded_dim >= 2 && padded_dim.is_power_of_two());
    if padded_dim <= 32 {
        let half = padded_dim / 2;
        let mut c = std::f64::consts::FRAC_PI_4;
        for k in 1..half {
            let kf = k as f64;
            c *= (2.0 * kf + 1.0) / (2.0 * kf + 2.0);
        }
        c as f32
    } else {
        (std::f64::consts::FRAC_PI_2 / (padded_dim as f64)).sqrt() as f32
    }
}

// ============================================================================
// Pre-Rotated Query State & 8-Bit-Plane `popcnt` QJL Engine
// ============================================================================

/// Precomputed query state for amortized `O(D)` PolarQuant + `O(D / 64)` `popcnt` QJL scanning.
#[derive(Clone, Debug)]
pub struct PreparedPolarQjlQuery {
    q_rot: Vec<f32>,
    q_s: Vec<f32>,
    q_sign_words: Vec<u64>,
    qjl_planes: [Vec<u64>; 8],
    qjl_plane_ones_weighted: i64,
    qjl_max_abs: f32,
    is_zero: bool,
}

impl PreparedPolarQjlQuery {
    /// Rotated query `q_rot = U(q)` in `R^D`.
    #[inline]
    #[must_use]
    pub fn rotated_query(&self) -> &[f32] {
        &self.q_rot
    }

    /// Second-stage QJL-projected query `S(q_rot)` in `R^D`.
    #[inline]
    #[must_use]
    pub fn qjl_projected_query(&self) -> &[f32] {
        &self.q_s
    }
}

// ============================================================================
// PolarQjlIndex (`TAG_POLAR_QJL_INDEX = 23`)
// ============================================================================

/// Data-oblivious 3-bit `PolarQuant` + 1-bit `QJL` ultra-compressed in-memory vector index.
#[derive(Clone, Debug)]
pub struct PolarQjlIndex {
    orig_dim: usize,
    padded_dim: usize,
    tree_levels: u32,
    angle_bits: u8,
    qjl_enabled: bool,
    seed: u64,
    qjl_scale: f32,
    polar_words_per_vec: usize,
    qjl_words_per_vec: usize,
    primary_rot: StructuredOrthogonalRotation,
    qjl_rot: StructuredOrthogonalRotation,
    custom_ids: Option<Vec<u32>>,
    next_auto_id: Option<u32>,
    norms: Vec<f32>,
    residual_ratios_q14: Vec<u16>,
    polar_words: Vec<u64>,
    qjl_words: Vec<u64>,
}

impl PartialEq for PolarQjlIndex {
    fn eq(&self, other: &Self) -> bool {
        self.orig_dim == other.orig_dim
            && self.padded_dim == other.padded_dim
            && self.angle_bits == other.angle_bits
            && self.qjl_enabled == other.qjl_enabled
            && self.seed == other.seed
            && self.custom_ids == other.custom_ids
            && self.norms.len() == other.norms.len()
            && self
                .norms
                .iter()
                .zip(other.norms.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && self.residual_ratios_q14 == other.residual_ratios_q14
            && self.polar_words == other.polar_words
            && self.qjl_words == other.qjl_words
    }
}

impl PolarQjlIndex {
    /// Creates an empty [`PolarQjlIndex`] for vectors of dimension `dim` (`1..=4096`).
    pub fn new(dim: usize, config: PolarQjlConfig) -> Result<Self, PolarQjlError> {
        let padded_dim = padded_power_of_two_dim(dim)?;
        if config.angle_bits != 2 && config.angle_bits != 3 {
            return Err(PolarQjlError::InvalidAngleBits(config.angle_bits));
        }
        let tree_levels = padded_dim.trailing_zeros();
        let polar_bits = (config.angle_bits as usize) * (padded_dim - 1);
        let polar_words_per_vec = polar_bits.div_ceil(64);
        let qjl_words_per_vec = if config.qjl_enabled {
            padded_dim.div_ceil(64)
        } else {
            0
        };
        let qjl_scale = qjl_spherical_scale(padded_dim);
        let primary_rot =
            StructuredOrthogonalRotation::new(dim, config.seed ^ PRIMARY_ROTATION_DOMAIN)?;
        let qjl_rot = StructuredOrthogonalRotation::new_spherical_qjl(
            padded_dim,
            config.seed ^ QJL_ROTATION_DOMAIN,
        )?;
        Ok(Self {
            orig_dim: dim,
            padded_dim,
            tree_levels,
            angle_bits: config.angle_bits,
            qjl_enabled: config.qjl_enabled,
            seed: config.seed,
            qjl_scale,
            polar_words_per_vec,
            qjl_words_per_vec,
            primary_rot,
            qjl_rot,
            custom_ids: None,
            next_auto_id: Some(0),
            norms: Vec::new(),
            residual_ratios_q14: Vec::new(),
            polar_words: Vec::new(),
            qjl_words: Vec::new(),
        })
    }

    /// Builds a [`PolarQjlIndex`] with sequential `0..N` document IDs from `vectors`.
    pub fn build<V: AsRef<[f32]>>(
        dim: usize,
        vectors: &[V],
        config: PolarQjlConfig,
    ) -> Result<Self, PolarQjlError> {
        if u32::try_from(vectors.len()).is_err() {
            return Err(PolarQjlError::DocIdOverflow);
        }
        let mut idx = Self::new(dim, config)?;
        idx.try_reserve(vectors.len())?;
        let mut unit_buf = vec![0.0f32; idx.orig_dim];
        let mut u_buf = vec![0.0f32; idx.padded_dim];
        let mut tree_buf = vec![0.0f32; idx.padded_dim];
        let mut bins_buf = vec![0u8; idx.padded_dim];
        let mut u_hat_buf = vec![0.0f32; idx.padded_dim];
        let mut sr_buf = vec![0.0f32; idx.padded_dim];

        for v in vectors {
            idx.encode_and_append(
                v.as_ref(),
                &mut unit_buf,
                &mut u_buf,
                &mut tree_buf,
                &mut bins_buf,
                &mut u_hat_buf,
                &mut sr_buf,
            )?;
        }
        idx.next_auto_id = compute_next_auto_id(idx.norms.len(), None);
        Ok(idx)
    }

    /// Builds a [`PolarQjlIndex`] with explicit external `u32` IDs aligned 1-to-1 with `vectors`.
    ///
    /// Explicit external IDs may include `u32::MAX` (and caller-managed duplicate IDs if desired);
    /// if `u32::MAX` is present, any subsequent auto-numbered [`Self::insert`] will fail closed
    /// with [`PolarQjlError::DocIdOverflow`] rather than generating a colliding `u32::MAX` ID.
    pub fn build_with_ids<V: AsRef<[f32]>>(
        dim: usize,
        ids: &[u32],
        vectors: &[V],
        config: PolarQjlConfig,
    ) -> Result<Self, PolarQjlError> {
        if ids.len() != vectors.len() {
            return Err(PolarQjlError::IdCountMismatch {
                ids: ids.len(),
                vectors: vectors.len(),
            });
        }
        let mut idx = Self::build(dim, vectors, config)?;
        let is_identity = ids
            .iter()
            .enumerate()
            .all(|(i, &id)| u32::try_from(i).ok() == Some(id));
        if !is_identity {
            idx.custom_ids = Some(ids.to_vec());
        }
        idx.next_auto_id = compute_next_auto_id(idx.norms.len(), idx.custom_ids.as_deref());
        Ok(idx)
    }

    fn try_reserve(&mut self, additional: usize) -> Result<(), PolarQjlError> {
        let polar_add = additional
            .checked_mul(self.polar_words_per_vec)
            .ok_or(PolarQjlError::InvalidHeader("polar word allocation overflow"))?;
        let qjl_add = additional
            .checked_mul(self.qjl_words_per_vec)
            .ok_or(PolarQjlError::InvalidHeader("qjl word allocation overflow"))?;
        self.norms.reserve(additional);
        if self.qjl_enabled {
            self.residual_ratios_q14.reserve(additional);
            self.qjl_words.reserve(qjl_add);
        }
        self.polar_words.reserve(polar_add);
        Ok(())
    }

    /// Appends a single vector with the next sequential `u32` ID (`max_doc_id + 1`, or `0` when empty)
    /// and returns that ID.
    ///
    /// Fails closed with [`PolarQjlError::DocIdOverflow`] without mutating the index if `u32::MAX`
    /// has already been assigned or the index has reached `u32::MAX` rows.
    pub fn insert(&mut self, vector: &[f32]) -> Result<u32, PolarQjlError> {
        if self.norms.len() >= u32::MAX as usize {
            return Err(PolarQjlError::DocIdOverflow);
        }
        let assigned_id = self.next_auto_id.ok_or(PolarQjlError::DocIdOverflow)?;
        self.insert_with_id(assigned_id, vector)?;
        Ok(assigned_id)
    }

    /// Appends a single vector associated with explicit external `doc_id`.
    ///
    /// Caller-supplied explicit `doc_id`s (including `u32::MAX`) are recorded verbatim; if `doc_id == u32::MAX`,
    /// subsequent auto-numbered [`Self::insert`] calls will fail closed with [`PolarQjlError::DocIdOverflow`].
    pub fn insert_with_id(&mut self, doc_id: u32, vector: &[f32]) -> Result<(), PolarQjlError> {
        let cur_len = self.norms.len();
        if cur_len >= u32::MAX as usize {
            return Err(PolarQjlError::DocIdOverflow);
        }
        let cur_len_u32 = u32::try_from(cur_len).map_err(|_| PolarQjlError::DocIdOverflow)?;

        let mut unit_buf = vec![0.0f32; self.orig_dim];
        let mut u_buf = vec![0.0f32; self.padded_dim];
        let mut tree_buf = vec![0.0f32; self.padded_dim];
        let mut bins_buf = vec![0u8; self.padded_dim];
        let mut u_hat_buf = vec![0.0f32; self.padded_dim];
        let mut sr_buf = vec![0.0f32; self.padded_dim];
        self.encode_and_append(
            vector,
            &mut unit_buf,
            &mut u_buf,
            &mut tree_buf,
            &mut bins_buf,
            &mut u_hat_buf,
            &mut sr_buf,
        )?;
        match self.custom_ids {
            Some(ref mut ids) => ids.push(doc_id),
            None => {
                if cur_len_u32 != doc_id {
                    let mut ids: Vec<u32> = (0..cur_len_u32).collect();
                    ids.push(doc_id);
                    self.custom_ids = Some(ids);
                }
            }
        }
        self.next_auto_id = match (self.next_auto_id, doc_id.checked_add(1)) {
            (Some(cur), Some(cand)) => Some(cur.max(cand)),
            _ => None,
        };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_and_append(
        &mut self,
        vector: &[f32],
        unit_buf: &mut [f32],
        u_buf: &mut [f32],
        tree_buf: &mut [f32],
        bins_buf: &mut [u8],
        u_hat_buf: &mut [f32],
        sr_buf: &mut [f32],
    ) -> Result<(), PolarQjlError> {
        if vector.len() != self.orig_dim {
            return Err(PolarQjlError::DimensionMismatch {
                expected: self.orig_dim,
                actual: vector.len(),
            });
        }
        let mut sq_sum = 0.0f64;
        for &x in vector {
            if !x.is_finite() {
                return Err(PolarQjlError::NonFiniteValue);
            }
            let xf = f64::from(x);
            sq_sum += xf * xf;
        }
        let true_norm_f64 = sq_sum.sqrt();
        if !true_norm_f64.is_finite() || true_norm_f64 > f64::from(f32::MAX) {
            return Err(PolarQjlError::NonFiniteValue);
        }
        let norm_f32 = true_norm_f64 as f32;

        if norm_f32 == 0.0 {
            self.norms.push(0.0);
            if self.qjl_enabled {
                self.residual_ratios_q14.push(0);
                self.qjl_words
                    .resize(self.qjl_words.len() + self.qjl_words_per_vec, 0);
            }
            self.polar_words
                .resize(self.polar_words.len() + self.polar_words_per_vec, 0);
            return Ok(());
        }

        // Only pre-rescale in f64 when `norm_f32` is in the subnormal/underflow regime (`< 1e-20`)
        // or extreme upper regime (`> 1e18`); `primary_rot.forward` runs internally in `f64`, so
        // normal-magnitude vectors avoid an extra `f32` pre-rounding step before rotation.
        let rot_scale = if !(1.0e-20..=1.0e18).contains(&norm_f32) {
            let inv_norm = 1.0 / true_norm_f64;
            for (dst, &src) in unit_buf.iter_mut().zip(vector.iter()) {
                *dst = (f64::from(src) * inv_norm) as f32;
            }
            self.primary_rot.forward(unit_buf, u_buf);
            1.0f32
        } else {
            self.primary_rot.forward(vector, u_buf);
            norm_f32
        };

        // 2. Bottom-up recursive polar tree quantization in 1-based heap layout `1..D`.
        let half = self.padded_dim / 2;
        for k in 0..half {
            let x = u_buf[2 * k];
            let y = u_buf[2 * k + 1];
            let r = (f64::from(x) * f64::from(x) + f64::from(y) * f64::from(y)).sqrt() as f32;
            tree_buf[half + k] = r;
            let theta = y.atan2(x); // [-pi, pi]
            bins_buf[half + k] = quantize_leaf_angle(theta, self.angle_bits);
        }
        for node in (1..half).rev() {
            let rx = tree_buf[2 * node];
            let ry = tree_buf[2 * node + 1];
            let r = (f64::from(rx) * f64::from(rx) + f64::from(ry) * f64::from(ry)).sqrt() as f32;
            tree_buf[node] = r;
            let phi = ry.atan2(rx).clamp(0.0, FRAC_PI_2);
            let lvl = self.tree_levels - (node as u32).ilog2();
            bins_buf[node] = quantize_quadrant_angle(phi, lvl, self.angle_bits);
        }

        // Pack `D - 1` polar angle bins (`bins_buf[1..D]`) sequentially into `polar_words_per_vec` u64s.
        let polar_start = self.polar_words.len();
        self.polar_words
            .resize(polar_start + self.polar_words_per_vec, 0);
        pack_angle_bins(
            &bins_buf[1..self.padded_dim],
            self.angle_bits,
            &mut self.polar_words[polar_start..polar_start + self.polar_words_per_vec],
        );
        self.norms.push(norm_f32);

        // 3. 1-bit QJL residual sign projection on `r = u - u_hat`.
        if self.qjl_enabled {
            decode_polar_rotated(
                rot_scale,
                &self.polar_words[polar_start..polar_start + self.polar_words_per_vec],
                self.padded_dim,
                self.tree_levels,
                self.angle_bits,
                tree_buf,
                u_hat_buf,
            );
            let mut r_sq_sum = 0.0f64;
            for j in 0..self.padded_dim {
                let diff = u_buf[j] - u_hat_buf[j];
                u_hat_buf[j] = diff; // reuse `u_hat_buf` to hold `r`
                let df = f64::from(diff);
                r_sq_sum += df * df;
            }
            let r_ratio = r_sq_sum.sqrt() / f64::from(rot_scale);
            let ratio_f = r_ratio * f64::from(RESIDUAL_RATIO_Q14_SCALE);
            let ratio_q14 = ratio_f.round().clamp(0.0, f64::from(u16::MAX)) as u16;
            self.residual_ratios_q14.push(ratio_q14);

            self.qjl_rot.forward(u_hat_buf, sr_buf);
            let qjl_start = self.qjl_words.len();
            self.qjl_words.resize(qjl_start + self.qjl_words_per_vec, 0);
            pack_sign_bits(
                sr_buf,
                &mut self.qjl_words[qjl_start..qjl_start + self.qjl_words_per_vec],
            );
        }
        Ok(())
    }

    /// Number of indexed vectors.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.norms.len()
    }

    /// Returns `true` if no vectors have been indexed.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.norms.is_empty()
    }

    /// Original unpadded vector dimension `d`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.orig_dim
    }

    /// Padded power-of-two rotation dimension `D`.
    #[inline]
    #[must_use]
    pub const fn padded_dim(&self) -> usize {
        self.padded_dim
    }

    /// Configured bits per polar angle (`2` or `3`).
    #[inline]
    #[must_use]
    pub const fn angle_bits(&self) -> u8 {
        self.angle_bits
    }

    /// Returns `true` if the 1-bit `QJL` residual estimator is enabled.
    #[inline]
    #[must_use]
    pub const fn qjl_enabled(&self) -> bool {
        self.qjl_enabled
    }

    /// Master [`SplitMix64`] rotation seed.
    #[inline]
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the `u32` document ID at `index`.
    #[inline]
    #[must_use]
    pub fn doc_id(&self, index: usize) -> Option<u32> {
        if index >= self.norms.len() {
            return None;
        }
        match self.custom_ids {
            Some(ref ids) => ids.get(index).copied(),
            None => u32::try_from(index).ok(),
        }
    }

    /// Returns the stored L2 norm (`f32`) of the vector at `index`.
    #[inline]
    #[must_use]
    pub fn vector_norm(&self, index: usize) -> Option<f32> {
        self.norms.get(index).copied()
    }

    /// Returns the decoded residual L2 norm `||r||_2` at `index` (`0.0` when QJL is disabled).
    #[inline]
    #[must_use]
    pub fn residual_norm(&self, index: usize) -> Option<f32> {
        let norm = *self.norms.get(index)?;
        if !self.qjl_enabled {
            return Some(0.0);
        }
        let q14 = *self.residual_ratios_q14.get(index)?;
        Some(norm * (f32::from(q14) / RESIDUAL_RATIO_Q14_SCALE))
    }

    /// Compressed byte footprint per vector (excluding optional custom sparse ID table).
    #[inline]
    #[must_use]
    pub const fn bytes_per_vector(&self) -> usize {
        let norm_bytes = 4;
        let ratio_bytes = if self.qjl_enabled { 2 } else { 0 };
        let polar_bytes = self.polar_words_per_vec * 8;
        let qjl_bytes = self.qjl_words_per_vec * 8;
        norm_bytes + ratio_bytes + polar_bytes + qjl_bytes
    }

    /// Total in-memory compressed SoA vector storage bytes across all `N` indexed vectors.
    #[inline]
    #[must_use]
    pub fn compressed_vector_bytes(&self) -> usize {
        let id_bytes = self
            .custom_ids
            .as_ref()
            .map_or(0usize, |v| v.len().saturating_mul(4));
        self.norms
            .len()
            .saturating_mul(self.bytes_per_vector())
            .saturating_add(id_bytes)
    }

    /// Equivalent raw `f32` storage footprint (`N * d * 4` bytes).
    #[inline]
    #[must_use]
    pub fn raw_fp32_bytes(&self) -> usize {
        self.norms
            .len()
            .saturating_mul(self.orig_dim)
            .saturating_mul(4)
    }

    /// Memory compression ratio relative to raw `f32` vectors (`raw_fp32_bytes / compressed_vector_bytes`).
    #[inline]
    #[must_use]
    pub fn compression_ratio_vs_fp32(&self) -> f64 {
        let n = self.norms.len() as f64;
        if n == 0.0 {
            return 0.0;
        }
        let id_bytes = self.custom_ids.as_ref().map_or(0.0, |v| (v.len() as f64) * 4.0);
        let comp = n * (self.bytes_per_vector() as f64) + id_bytes;
        if comp == 0.0 {
            return 0.0;
        }
        let raw = n * (self.orig_dim as f64) * 4.0;
        raw / comp
    }

    /// Reconstructs the first-stage `PolarQuant` approximation back in the original `d`-dim space.
    #[must_use]
    pub fn reconstruct_vector(&self, index: usize) -> Option<Vec<f32>> {
        let norm = *self.norms.get(index)?;
        if norm == 0.0 {
            return Some(vec![0.0; self.orig_dim]);
        }
        let mut tree_buf = vec![0.0f32; self.padded_dim];
        let mut u_hat = vec![0.0f32; self.padded_dim];
        let mut scratch = vec![0.0f32; self.padded_dim];
        let mut out = vec![0.0f32; self.orig_dim];
        let p_off = index * self.polar_words_per_vec;
        decode_polar_rotated(
            norm,
            &self.polar_words[p_off..p_off + self.polar_words_per_vec],
            self.padded_dim,
            self.tree_levels,
            self.angle_bits,
            &mut tree_buf,
            &mut u_hat,
        );
        self.primary_rot
            .inverse_to_orig(&u_hat, &mut scratch, &mut out);
        Some(out)
    }

    /// Pre-rotates `query` and builds 256-level 8-bit-plane `u64` masks for `popcnt` QJL residual scoring.
    pub fn prepare_query(&self, query: &[f32]) -> Result<PreparedPolarQjlQuery, PolarQjlError> {
        if query.len() != self.orig_dim {
            return Err(PolarQjlError::DimensionMismatch {
                expected: self.orig_dim,
                actual: query.len(),
            });
        }
        let mut sq_sum = 0.0f64;
        for &x in query {
            if !x.is_finite() {
                return Err(PolarQjlError::NonFiniteValue);
            }
            let xf = f64::from(x);
            sq_sum += xf * xf;
        }
        let q_norm_f64 = sq_sum.sqrt();
        if !q_norm_f64.is_finite() || q_norm_f64 > f64::from(f32::MAX) {
            return Err(PolarQjlError::NonFiniteValue);
        }

        let words = self.padded_dim.div_ceil(64);
        let mut q_rot = vec![0.0f32; self.padded_dim];
        let mut q_s = vec![0.0f32; self.padded_dim];
        let mut q_sign_words = vec![0u64; words];
        let mut qjl_planes: [Vec<u64>; 8] = std::array::from_fn(|_| vec![0u64; words]);
        let mut qjl_plane_ones_weighted = 0i64;
        let mut max_abs = 0.0f32;

        if q_norm_f64 == 0.0 {
            if self.qjl_enabled {
                pack_sign_bits(&q_s, &mut q_sign_words);
            }
            return Ok(PreparedPolarQjlQuery {
                q_rot,
                q_s,
                q_sign_words,
                qjl_planes,
                qjl_plane_ones_weighted,
                qjl_max_abs: 0.0,
                is_zero: true,
            });
        }

        self.primary_rot.forward(query, &mut q_rot);

        if self.qjl_enabled {
            self.qjl_rot.forward(&q_rot, &mut q_s);
            pack_sign_bits(&q_s, &mut q_sign_words);
            for &v in &q_s {
                let av = v.abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            if max_abs > 0.0 {
                let max_f64 = f64::from(max_abs);
                let inv_span = 255.0 / (2.0 * max_f64);
                for (j, &v) in q_s.iter().enumerate() {
                    let q_u8 = ((f64::from(v) + max_f64) * inv_span)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    qjl_plane_ones_weighted += i64::from(q_u8);
                    if q_u8 != 0 {
                        let w_idx = j >> 6;
                        let bit = 1u64 << (j & 63);
                        for (p, plane) in qjl_planes.iter_mut().enumerate() {
                            if ((q_u8 >> p) & 1) != 0 {
                                plane[w_idx] |= bit;
                            }
                        }
                    }
                }
            }
        }

        Ok(PreparedPolarQjlQuery {
            q_rot,
            q_s,
            q_sign_words,
            qjl_planes,
            qjl_plane_ones_weighted,
            qjl_max_abs: max_abs,
            is_zero: false,
        })
    }

    /// Computes the symmetric 1-bit QJL Hamming agreement count (`0..=D`) using `u64::count_ones`.
    #[must_use]
    pub fn qjl_hamming_matches_popcnt(
        &self,
        prepared: &PreparedPolarQjlQuery,
        index: usize,
    ) -> Option<u32> {
        if !self.qjl_enabled || index >= self.norms.len() {
            return None;
        }
        let q_off = index * self.qjl_words_per_vec;
        let r_words = &self.qjl_words[q_off..q_off + self.qjl_words_per_vec];
        let mut matches = 0u32;
        let tail_mask = valid_tail_mask(self.padded_dim);
        for (w_idx, (&qw, &rw)) in prepared
            .q_sign_words
            .iter()
            .zip(r_words.iter())
            .enumerate()
        {
            let mut xnor = !(qw ^ rw);
            if w_idx + 1 == self.qjl_words_per_vec {
                xnor &= tail_mask;
            }
            matches += xnor.count_ones();
        }
        Some(matches)
    }

    /// Estimates `<query, x_index>` using `PolarQuant` + 1-bit `QJL` (`popcnt` bit-plane estimator).
    pub fn estimate_inner_product(
        &self,
        query: &[f32],
        index: usize,
    ) -> Result<f32, PolarQjlError> {
        if index >= self.norms.len() {
            return Err(PolarQjlError::IndexOutOfBounds {
                index,
                len: self.norms.len(),
            });
        }
        let prepared = self.prepare_query(query)?;
        let mut tree_buf = vec![0.0f32; self.padded_dim];
        Ok(self.score_candidate_prepared(&prepared, index, self.qjl_scale, true, &mut tree_buf))
    }

    /// Estimates `<query, x_index>` using only the first-stage `PolarQuant` reconstruction (without QJL).
    pub fn estimate_polar_only_inner_product(
        &self,
        query: &[f32],
        index: usize,
    ) -> Result<f32, PolarQjlError> {
        if index >= self.norms.len() {
            return Err(PolarQjlError::IndexOutOfBounds {
                index,
                len: self.norms.len(),
            });
        }
        let prepared = self.prepare_query(query)?;
        let mut tree_buf = vec![0.0f32; self.padded_dim];
        Ok(self.score_candidate_prepared(&prepared, index, 0.0, false, &mut tree_buf))
    }

    /// Estimates `<query, x_index>` using exact `f32` `S(q_rot)` coordinates against 1-bit `sign(S(r))`.
    pub fn estimate_inner_product_exact_qjl(
        &self,
        query: &[f32],
        index: usize,
    ) -> Result<f32, PolarQjlError> {
        if index >= self.norms.len() {
            return Err(PolarQjlError::IndexOutOfBounds {
                index,
                len: self.norms.len(),
            });
        }
        let prepared = self.prepare_query(query)?;
        if prepared.is_zero {
            return Ok(0.0);
        }
        let norm = self.norms[index];
        if norm == 0.0 {
            return Ok(0.0);
        }
        let mut tree_buf = vec![0.0f32; self.padded_dim];
        let p_off = index * self.polar_words_per_vec;
        let polar_dot = fused_polar_dot(
            norm,
            &self.polar_words[p_off..p_off + self.polar_words_per_vec],
            &prepared.q_rot,
            self.padded_dim,
            self.tree_levels,
            self.angle_bits,
            &mut tree_buf,
        );
        if !self.qjl_enabled {
            return Ok(polar_dot);
        }
        let r_q14 = self.residual_ratios_q14[index];
        if r_q14 == 0 {
            return Ok(polar_dot);
        }
        let r_norm = f64::from(norm) * (f64::from(r_q14) / f64::from(RESIDUAL_RATIO_Q14_SCALE));
        let q_off = index * self.qjl_words_per_vec;
        let r_words = &self.qjl_words[q_off..q_off + self.qjl_words_per_vec];
        let mut sign_dot = 0.0f64;
        for (j, &qs) in prepared.q_s.iter().enumerate() {
            let bit = (r_words[j >> 6] >> (j & 63)) & 1;
            let qsf = f64::from(qs);
            sign_dot += if bit != 0 { qsf } else { -qsf };
        }
        Ok((f64::from(polar_dot) + f64::from(self.qjl_scale) * r_norm * sign_dot) as f32)
    }

    #[inline]
    fn score_candidate_prepared(
        &self,
        prepared: &PreparedPolarQjlQuery,
        index: usize,
        qjl_scale: f32,
        use_qjl: bool,
        tree_buf: &mut [f32],
    ) -> f32 {
        if prepared.is_zero {
            return 0.0;
        }
        let norm = self.norms[index];
        if norm == 0.0 {
            return 0.0;
        }
        let p_off = index * self.polar_words_per_vec;
        let polar_dot = fused_polar_dot(
            norm,
            &self.polar_words[p_off..p_off + self.polar_words_per_vec],
            &prepared.q_rot,
            self.padded_dim,
            self.tree_levels,
            self.angle_bits,
            tree_buf,
        );
        if !use_qjl || !self.qjl_enabled || prepared.qjl_max_abs == 0.0 {
            return polar_dot;
        }
        let r_q14 = self.residual_ratios_q14[index];
        if r_q14 == 0 {
            return polar_dot;
        }
        let r_norm = f64::from(norm) * (f64::from(r_q14) / f64::from(RESIDUAL_RATIO_Q14_SCALE));
        let q_off = index * self.qjl_words_per_vec;
        let r_words = &self.qjl_words[q_off..q_off + self.qjl_words_per_vec];
        let sign_dot = qjl_popcnt_bitplane_dot(
            &prepared.qjl_planes,
            prepared.qjl_plane_ones_weighted,
            prepared.qjl_max_abs,
            r_words,
            self.padded_dim,
        );
        (f64::from(polar_dot) + f64::from(qjl_scale) * r_norm * sign_dot) as f32
    }

    /// Searches the top `k` highest-inner-product vectors for `query`, returning deterministic
    /// `(doc_id, estimated_score)` pairs sorted by score descending, then `doc_id` ascending.
    #[must_use]
    pub fn search_top_k(&self, query: &[f32], k: usize) -> Vec<(u32, f32)> {
        self.try_search_top_k_internal(query, k, true)
            .unwrap_or_default()
    }

    /// Fallible counterpart to [`Self::search_top_k`] validating query dimension and finiteness.
    pub fn try_search_top_k(
        &self,
        query: &[f32],
        k: usize,
    ) -> Result<Vec<(u32, f32)>, PolarQjlError> {
        self.try_search_top_k_internal(query, k, true)
    }

    /// Searches Top-K using only the first-stage `PolarQuant` scores (ignoring QJL residual bits).
    #[must_use]
    pub fn search_top_k_polar_only(&self, query: &[f32], k: usize) -> Vec<(u32, f32)> {
        self.try_search_top_k_internal(query, k, false)
            .unwrap_or_default()
    }

    fn try_search_top_k_internal(
        &self,
        query: &[f32],
        k: usize,
        use_qjl: bool,
    ) -> Result<Vec<(u32, f32)>, PolarQjlError> {
        let prepared = self.prepare_query(query)?;
        let n = self.norms.len();
        if k == 0 || n == 0 {
            return Ok(Vec::new());
        }
        let mut tree_buf = vec![0.0f32; self.padded_dim];
        let qjl_scale = self.qjl_scale;
        let mut scored: Vec<(u32, f32)> = Vec::with_capacity(n);
        for i in 0..n {
            let s = self.score_candidate_prepared(&prepared, i, qjl_scale, use_qjl, &mut tree_buf);
            let id = match self.custom_ids {
                Some(ref ids) => ids[i],
                None => i as u32,
            };
            scored.push((id, s));
        }
        let take = k.min(scored.len());
        if take < scored.len() {
            scored.select_nth_unstable_by(take - 1, cmp_hit_desc);
            scored.truncate(take);
        }
        scored.sort_unstable_by(cmp_hit_desc);
        Ok(scored)
    }

    // ========================================================================
    // Binary Wire Codec (`TAG_POLAR_QJL_INDEX = 23`)
    // ========================================================================

    /// Serializes this index into a deterministic [`TAG_POLAR_QJL_INDEX`] (`23`) binary section
    /// protected by an IEEE 802.3 CRC-32 checksum trailer.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let n = self.norms.len();
        let n_u32 = u32::try_from(n).expect("PolarQjlIndex row count exceeds u32::MAX");
        let mut flags = 0u8;
        if self.qjl_enabled {
            flags |= FLAG_QJL_ENABLED;
        }
        if self.custom_ids.is_some() {
            flags |= FLAG_HAS_CUSTOM_IDS;
        }
        let layout = compute_wire_layout_sizes(
            n,
            self.polar_words_per_vec,
            self.qjl_words_per_vec,
            self.qjl_enabled,
            self.custom_ids.is_some(),
            usize::MAX,
        )
        .expect("serialized PolarQjlIndex byte length fits in usize");

        let mut buf = Vec::with_capacity(layout.expected_len);
        buf.extend_from_slice(&POLAR_QJL_MAGIC);
        buf.extend_from_slice(&POLAR_QJL_VERSION.to_le_bytes());
        buf.extend_from_slice(&TAG_POLAR_QJL_INDEX.to_le_bytes());
        buf.extend_from_slice(&n_u32.to_le_bytes());
        buf.extend_from_slice(&(self.orig_dim as u16).to_le_bytes());
        buf.extend_from_slice(&(self.padded_dim as u16).to_le_bytes());
        buf.push(self.angle_bits);
        buf.push(flags);
        buf.extend_from_slice(&0u16.to_le_bytes()); // reserved
        buf.extend_from_slice(&self.seed.to_le_bytes());
        buf.extend_from_slice(&(self.polar_words_per_vec as u32).to_le_bytes());
        buf.extend_from_slice(&(self.qjl_words_per_vec as u32).to_le_bytes());
        debug_assert_eq!(buf.len(), HEADER_BYTES);

        if let Some(ref ids) = self.custom_ids {
            for &id in ids {
                buf.extend_from_slice(&id.to_le_bytes());
            }
        }
        for &norm in &self.norms {
            buf.extend_from_slice(&norm.to_le_bytes());
        }
        if self.qjl_enabled {
            for &q14 in &self.residual_ratios_q14 {
                buf.extend_from_slice(&q14.to_le_bytes());
            }
        }
        for &w in &self.polar_words {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        if self.qjl_enabled {
            for &w in &self.qjl_words {
                buf.extend_from_slice(&w.to_le_bytes());
            }
        }

        let checksum = crc32_ieee(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        debug_assert_eq!(buf.len(), layout.expected_len);
        buf
    }

    /// Deserializes and validates a [`TAG_POLAR_QJL_INDEX`] (`23`) binary payload, failing closed
    /// without panicking or over-allocating on truncated, corrupt, or tampered inputs.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PolarQjlError> {
        if bytes.len() < HEADER_BYTES + TRAILER_CRC32_BYTES {
            return Err(PolarQjlError::TruncatedInput);
        }
        if bytes[0..4] != POLAR_QJL_MAGIC {
            return Err(PolarQjlError::InvalidMagic);
        }
        let version = read_u32_le(bytes, 4);
        if version != POLAR_QJL_VERSION {
            return Err(PolarQjlError::UnsupportedVersion(version));
        }
        let tag = read_u32_le(bytes, 8);
        if tag != TAG_POLAR_QJL_INDEX {
            return Err(PolarQjlError::UnexpectedTag(tag));
        }

        let crc_offset = bytes.len() - TRAILER_CRC32_BYTES;
        let stored_crc = read_u32_le(bytes, crc_offset);

        let num_vectors = usize::try_from(read_u32_le(bytes, 12))
            .map_err(|_| PolarQjlError::InvalidHeader("num_vectors exceeds platform usize"))?;
        let orig_dim = read_u16_le(bytes, 16) as usize;
        let padded_dim = read_u16_le(bytes, 18) as usize;
        let angle_bits = bytes[20];
        let flags = bytes[21];
        let reserved = read_u16_le(bytes, 22);
        let seed = read_u64_le(bytes, 24);
        let wire_polar_words = usize::try_from(read_u32_le(bytes, 32))
            .map_err(|_| PolarQjlError::InvalidHeader("polar_words_per_vec exceeds usize"))?;
        let wire_qjl_words = usize::try_from(read_u32_le(bytes, 36))
            .map_err(|_| PolarQjlError::InvalidHeader("qjl_words_per_vec exceeds usize"))?;

        let expected_padded = padded_power_of_two_dim(orig_dim)?;
        if padded_dim != expected_padded {
            return Err(PolarQjlError::InvalidHeader(
                "padded_dim does not match padded_power_of_two_dim(orig_dim)",
            ));
        }
        if angle_bits != 2 && angle_bits != 3 {
            return Err(PolarQjlError::InvalidAngleBits(angle_bits));
        }
        if (flags & !VALID_FLAGS_MASK) != 0 {
            return Err(PolarQjlError::InvalidFlags(flags));
        }
        if reserved != 0 {
            return Err(PolarQjlError::InvalidHeader("non-zero reserved header field"));
        }

        let qjl_enabled = (flags & FLAG_QJL_ENABLED) != 0;
        let has_custom_ids = (flags & FLAG_HAS_CUSTOM_IDS) != 0;

        let expected_polar_words = ((angle_bits as usize) * (padded_dim - 1)).div_ceil(64);
        let expected_qjl_words = if qjl_enabled {
            padded_dim.div_ceil(64)
        } else {
            0
        };
        if wire_polar_words != expected_polar_words {
            return Err(PolarQjlError::InvalidHeader(
                "polar_words_per_vec mismatch for dimension and angle_bits",
            ));
        }
        if wire_qjl_words != expected_qjl_words {
            return Err(PolarQjlError::InvalidHeader(
                "qjl_words_per_vec mismatch for dimension and flags",
            ));
        }

        let layout = compute_wire_layout_sizes(
            num_vectors,
            expected_polar_words,
            expected_qjl_words,
            qjl_enabled,
            has_custom_ids,
            usize::MAX,
        )?;

        if bytes.len() < layout.expected_len {
            return Err(PolarQjlError::TruncatedInput);
        }
        if bytes.len() != layout.expected_len {
            return Err(PolarQjlError::LengthMismatch {
                expected: layout.expected_len,
                actual: bytes.len(),
            });
        }

        let actual_crc = crc32_ieee(&bytes[..crc_offset]);
        if actual_crc != stored_crc {
            return Err(PolarQjlError::ChecksumMismatch {
                expected: stored_crc,
                actual: actual_crc,
            });
        }

        let mut pos = HEADER_BYTES;
        let custom_ids = if has_custom_ids {
            let mut ids = Vec::with_capacity(num_vectors);
            for _ in 0..num_vectors {
                ids.push(read_u32_le(bytes, pos));
                pos += 4;
            }
            Some(ids)
        } else {
            None
        };

        let mut norms = Vec::with_capacity(num_vectors);
        for _ in 0..num_vectors {
            let norm = f32::from_bits(read_u32_le(bytes, pos));
            pos += 4;
            if !norm.is_finite() || norm.is_sign_negative() {
                return Err(PolarQjlError::CorruptPayload(
                    "non-finite or negative vector norm",
                ));
            }
            norms.push(norm);
        }

        let mut residual_ratios_q14 = Vec::with_capacity(if qjl_enabled { num_vectors } else { 0 });
        if qjl_enabled {
            for _ in 0..num_vectors {
                residual_ratios_q14.push(read_u16_le(bytes, pos));
                pos += 2;
            }
        }

        let polar_total_bits = (angle_bits as usize) * (padded_dim - 1);
        let polar_tail_mask = valid_tail_mask(polar_total_bits);
        let mut polar_words = Vec::with_capacity(layout.total_polar_words);
        for &norm in &norms {
            for w_idx in 0..expected_polar_words {
                let w = read_u64_le(bytes, pos);
                pos += 8;
                if w_idx + 1 == expected_polar_words && (w & !polar_tail_mask) != 0 {
                    return Err(PolarQjlError::CorruptPayload(
                        "non-zero padding bits in polar angle word",
                    ));
                }
                if norm == 0.0 && w != 0 {
                    return Err(PolarQjlError::CorruptPayload(
                        "zero-norm vector carries non-zero polar bits",
                    ));
                }
                polar_words.push(w);
            }
        }

        let qjl_tail_mask = valid_tail_mask(padded_dim);
        let mut qjl_words = Vec::with_capacity(layout.total_qjl_words);
        if qjl_enabled {
            for v_idx in 0..num_vectors {
                if norms[v_idx] == 0.0 && residual_ratios_q14[v_idx] != 0 {
                    return Err(PolarQjlError::CorruptPayload(
                        "zero-norm vector carries non-zero residual ratio",
                    ));
                }
                for w_idx in 0..expected_qjl_words {
                    let w = read_u64_le(bytes, pos);
                    pos += 8;
                    if w_idx + 1 == expected_qjl_words && (w & !qjl_tail_mask) != 0 {
                        return Err(PolarQjlError::CorruptPayload(
                            "non-zero padding bits in QJL sign word",
                        ));
                    }
                    if norms[v_idx] == 0.0 && w != 0 {
                        return Err(PolarQjlError::CorruptPayload(
                            "zero-norm vector carries non-zero QJL sign bits",
                        ));
                    }
                    qjl_words.push(w);
                }
            }
        }
        debug_assert_eq!(pos, crc_offset);

        let cfg = PolarQjlConfig {
            angle_bits,
            qjl_enabled,
            seed,
        };
        let mut idx = Self::new(orig_dim, cfg)?;
        idx.next_auto_id = compute_next_auto_id(norms.len(), custom_ids.as_deref());
        idx.custom_ids = custom_ids;
        idx.norms = norms;
        idx.residual_ratios_q14 = residual_ratios_q14;
        idx.polar_words = polar_words;
        idx.qjl_words = qjl_words;
        Ok(idx)
    }
}

// ============================================================================
// Internal Quantization, Layout Overflow Guards, Bit-Packing, and `popcnt` Helpers
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WireLayoutSizes {
    total_polar_words: usize,
    total_qjl_words: usize,
    expected_len: usize,
}

#[inline]
fn checked_mul_bounded(a: usize, b: usize, max_usize: usize) -> Option<usize> {
    a.checked_mul(b).filter(|&v| v <= max_usize)
}

#[inline]
fn checked_add_bounded(a: usize, b: usize, max_usize: usize) -> Option<usize> {
    a.checked_add(b).filter(|&v| v <= max_usize)
}

fn compute_wire_layout_sizes(
    num_vectors: usize,
    expected_polar_words: usize,
    expected_qjl_words: usize,
    qjl_enabled: bool,
    has_custom_ids: bool,
    max_usize: usize,
) -> Result<WireLayoutSizes, PolarQjlError> {
    if num_vectors > max_usize {
        return Err(PolarQjlError::InvalidHeader("num_vectors exceeds target usize"));
    }
    let id_bytes = if has_custom_ids {
        checked_mul_bounded(num_vectors, 4, max_usize)
            .ok_or(PolarQjlError::InvalidHeader("id table size overflow"))?
    } else {
        0
    };
    let norm_bytes = checked_mul_bounded(num_vectors, 4, max_usize)
        .ok_or(PolarQjlError::InvalidHeader("norm table size overflow"))?;
    let ratio_bytes = if qjl_enabled {
        checked_mul_bounded(num_vectors, 2, max_usize)
            .ok_or(PolarQjlError::InvalidHeader("residual ratio size overflow"))?
    } else {
        0
    };
    let total_polar_words = checked_mul_bounded(num_vectors, expected_polar_words, max_usize)
        .ok_or(PolarQjlError::InvalidHeader("polar word count overflow"))?;
    let polar_bytes = checked_mul_bounded(total_polar_words, 8, max_usize)
        .ok_or(PolarQjlError::InvalidHeader("polar byte size overflow"))?;
    let total_qjl_words = checked_mul_bounded(num_vectors, expected_qjl_words, max_usize)
        .ok_or(PolarQjlError::InvalidHeader("qjl word count overflow"))?;
    let qjl_bytes = checked_mul_bounded(total_qjl_words, 8, max_usize)
        .ok_or(PolarQjlError::InvalidHeader("qjl byte size overflow"))?;

    let expected_len = checked_add_bounded(HEADER_BYTES, id_bytes, max_usize)
        .and_then(|v| checked_add_bounded(v, norm_bytes, max_usize))
        .and_then(|v| checked_add_bounded(v, ratio_bytes, max_usize))
        .and_then(|v| checked_add_bounded(v, polar_bytes, max_usize))
        .and_then(|v| checked_add_bounded(v, qjl_bytes, max_usize))
        .and_then(|v| checked_add_bounded(v, TRAILER_CRC32_BYTES, max_usize))
        .ok_or(PolarQjlError::InvalidHeader("total payload length overflow"))?;

    Ok(WireLayoutSizes {
        total_polar_words,
        total_qjl_words,
        expected_len,
    })
}

#[inline]
fn compute_next_auto_id(num_vectors: usize, custom_ids: Option<&[u32]>) -> Option<u32> {
    match custom_ids {
        Some(ids) => match ids.iter().copied().max() {
            Some(max_id) => max_id.checked_add(1),
            None => Some(0),
        },
        None => u32::try_from(num_vectors).ok(),
    }
}

#[inline]
fn cmp_hit_desc(a: &(u32, f32), b: &(u32, f32)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

#[inline]
fn valid_tail_mask(total_bits: usize) -> u64 {
    let rem = total_bits & 63;
    if rem == 0 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    }
}

#[inline]
fn quantize_leaf_angle(theta: f32, angle_bits: u8) -> u8 {
    let n_bins = 1usize << angle_bits;
    let shifted = (theta + PI).clamp(0.0, TAU);
    let scaled = (shifted / TAU) * (n_bins as f32);
    let bin = (scaled.floor() as usize).min(n_bins - 1);
    bin as u8
}

#[inline]
fn quantize_quadrant_angle(phi: f32, level: u32, angle_bits: u8) -> u8 {
    let tbl_idx = (level.saturating_sub(2) as usize).min(10);
    if angle_bits == 2 {
        let th = &QUADRANT_THRESHOLDS_2BIT[tbl_idx];
        u8::from(phi >= th[0]) + u8::from(phi >= th[1]) + u8::from(phi >= th[2])
    } else {
        let th = &QUADRANT_THRESHOLDS_3BIT[tbl_idx];
        let mut bin = 0u8;
        for &t in th {
            if phi >= t {
                bin += 1;
            } else {
                break;
            }
        }
        bin
    }
}

#[inline]
fn quadrant_cos_sin(level: u32, bin: usize, angle_bits: u8) -> (f32, f32) {
    let tbl_idx = (level.saturating_sub(2) as usize).min(10);
    if angle_bits == 2 {
        QUADRANT_COS_SIN_2BIT[tbl_idx][bin & 3]
    } else {
        QUADRANT_COS_SIN_3BIT[tbl_idx][bin & 7]
    }
}

#[inline]
fn leaf_cos_sin(bin: usize, angle_bits: u8) -> (f32, f32) {
    if angle_bits == 2 {
        LEAF_COS_SIN_2BIT[bin & 3]
    } else {
        LEAF_COS_SIN_3BIT[bin & 7]
    }
}

#[inline]
fn pack_angle_bins(bins: &[u8], angle_bits: u8, out_words: &mut [u64]) {
    out_words.fill(0);
    let step = angle_bits as usize;
    let mask = (1u64 << step) - 1;
    let mut bit_pos = 0usize;
    for &b in bins {
        let val = u64::from(b) & mask;
        let w_idx = bit_pos >> 6;
        let shift = bit_pos & 63;
        out_words[w_idx] |= val << shift;
        if shift + step > 64 {
            out_words[w_idx + 1] |= val >> (64 - shift);
        }
        bit_pos += step;
    }
}

#[inline]
fn unpack_angle_bin(words: &[u64], bit_pos: usize, step: usize, mask: u64) -> usize {
    let w_idx = bit_pos >> 6;
    let shift = bit_pos & 63;
    let mut val = (words[w_idx] >> shift) & mask;
    if shift + step > 64 {
        val |= (words[w_idx + 1] << (64 - shift)) & mask;
    }
    val as usize
}

#[inline]
fn pack_sign_bits(values: &[f32], out_words: &mut [u64]) {
    out_words.fill(0);
    for (j, &v) in values.iter().enumerate() {
        if v >= 0.0 {
            out_words[j >> 6] |= 1u64 << (j & 63);
        }
    }
}

fn decode_polar_rotated(
    norm: f32,
    polar_words: &[u64],
    padded_dim: usize,
    tree_levels: u32,
    angle_bits: u8,
    tree_buf: &mut [f32],
    out_u_hat: &mut [f32],
) {
    let half = padded_dim / 2;
    let step = angle_bits as usize;
    let mask = (1u64 << step) - 1;
    let mut bit_pos = 0usize;

    tree_buf[1] = norm;
    for node in 1..half {
        let bin = unpack_angle_bin(polar_words, bit_pos, step, mask);
        bit_pos += step;
        let lvl = tree_levels - (node as u32).ilog2();
        let (c, s) = quadrant_cos_sin(lvl, bin, angle_bits);
        let r = tree_buf[node];
        tree_buf[2 * node] = r * c;
        tree_buf[2 * node + 1] = r * s;
    }
    for k in 0..half {
        let bin = unpack_angle_bin(polar_words, bit_pos, step, mask);
        bit_pos += step;
        let (c, s) = leaf_cos_sin(bin, angle_bits);
        let r = tree_buf[half + k];
        out_u_hat[2 * k] = r * c;
        out_u_hat[2 * k + 1] = r * s;
    }
}

#[inline]
fn fused_polar_dot(
    norm: f32,
    polar_words: &[u64],
    q_rot: &[f32],
    padded_dim: usize,
    tree_levels: u32,
    angle_bits: u8,
    tree_buf: &mut [f32],
) -> f32 {
    let half = padded_dim / 2;
    let step = angle_bits as usize;
    let mask = (1u64 << step) - 1;
    let mut bit_pos = 0usize;

    tree_buf[1] = norm;
    for node in 1..half {
        let bin = unpack_angle_bin(polar_words, bit_pos, step, mask);
        bit_pos += step;
        let lvl = tree_levels - (node as u32).ilog2();
        let (c, s) = quadrant_cos_sin(lvl, bin, angle_bits);
        let r = tree_buf[node];
        tree_buf[2 * node] = r * c;
        tree_buf[2 * node + 1] = r * s;
    }
    let mut dot = 0.0f64;
    for k in 0..half {
        let bin = unpack_angle_bin(polar_words, bit_pos, step, mask);
        bit_pos += step;
        let (c, s) = leaf_cos_sin(bin, angle_bits);
        let r = f64::from(tree_buf[half + k]);
        let pair_dot = f64::from(c) * f64::from(q_rot[2 * k])
            + f64::from(s) * f64::from(q_rot[2 * k + 1]);
        dot += r * pair_dot;
    }
    dot as f32
}

/// Evaluates `sum_{j=0}^{D-1} q_S[j] * sign(S(r)[j])` via 256-level 8-bit query bit-planes and `u64::count_ones` (`popcnt`).
#[inline]
fn qjl_popcnt_bitplane_dot(
    q_planes: &[Vec<u64>; 8],
    plane_ones_weighted: i64,
    max_abs: f32,
    r_words: &[u64],
    padded_dim: usize,
) -> f64 {
    let mut and_weighted = 0i64;
    for (p, plane) in q_planes.iter().enumerate() {
        let mut pop = 0u32;
        for (&pw, &rw) in plane.iter().zip(r_words.iter()) {
            pop += (pw & rw).count_ones();
        }
        and_weighted += i64::from(pop) << p;
    }
    let mut r_ones = 0u32;
    for &rw in r_words {
        r_ones += rw.count_ones();
    }
    let max_abs_f64 = f64::from(max_abs);
    let q_step = (2.0 * max_abs_f64) / 255.0;
    let pos_neg_offset = (2 * i64::from(r_ones)) - (padded_dim as i64);
    q_step * ((2 * and_weighted - plane_ones_weighted) as f64)
        - max_abs_f64 * (pos_neg_offset as f64)
}

#[inline]
fn read_u16_le(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline]
fn read_u64_le(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orthogonal_rotation_preserves_norm_and_inner_product() {
        for dim in [1, 2, 3, 17, 64, 128, 300, 512, 1024] {
            let rot = StructuredOrthogonalRotation::new(dim, 0xCAFE_BABE_1234_5678).unwrap();
            let a: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.37 + 0.5).sin() * 4.0).collect();
            let b: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.91 + 0.2).cos() * 2.5).collect();
            let exact_dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();

            let mut ua = vec![0.0f32; rot.padded_dim()];
            let mut ub = vec![0.0f32; rot.padded_dim()];
            rot.forward(&a, &mut ua);
            rot.forward(&b, &mut ub);
            let rot_dot: f32 = ua.iter().zip(ub.iter()).map(|(x, y)| x * y).sum();
            assert!(
                (exact_dot - rot_dot).abs() <= 1e-4 * (1.0 + exact_dot.abs()),
                "dim={dim}: exact_dot={exact_dot} vs rot_dot={rot_dot}"
            );

            let mut scratch = vec![0.0f32; rot.padded_dim()];
            let mut inv_a = vec![0.0f32; dim];
            rot.inverse_to_orig(&ua, &mut scratch, &mut inv_a);
            for (orig, rec) in a.iter().zip(inv_a.iter()) {
                assert!((orig - rec).abs() <= 1e-4, "orig={orig} rec={rec}");
            }
        }
    }

    #[test]
    fn popcnt_bitplane_matches_exact_qjl_dot() {
        for dim in [1usize, 2, 19, 256] {
            let vecs: Vec<Vec<f32>> = (0..16)
                .map(|i| {
                    (0..dim)
                        .map(|j| {
                            (((i * 31 + j * 17 + 5) as f32) * 0.13).sin() * (1.0 + (j % 5) as f32)
                        })
                        .collect()
                })
                .collect();
            let idx = PolarQjlIndex::build(dim, &vecs, PolarQjlConfig::turbo_3bit()).unwrap();
            let query: Vec<f32> = (0..dim).map(|j| ((j as f32) * 0.29).cos() * 2.0).collect();
            for i in 0..vecs.len() {
                let pop_est = idx.estimate_inner_product(&query, i).unwrap();
                let exact_qjl = idx.estimate_inner_product_exact_qjl(&query, i).unwrap();
                let q_norm = query.iter().map(|x| x * x).sum::<f32>().sqrt();
                let x_norm = idx.vector_norm(i).unwrap();
                let tol = 5e-3 * q_norm * x_norm;
                assert!(
                    (pop_est - exact_qjl).abs() <= tol,
                    "dim={dim} row {i}: pop_est={pop_est} vs exact_qjl={exact_qjl} (tol={tol})"
                );
            }
        }
    }

    #[test]
    fn wire_layout_32bit_usize_overflow_checks_reject_adversarial_counts() {
        let u32_max = u32::MAX as usize;
        // 1. `num_vectors * 4` overflows 32-bit `usize`
        assert!(matches!(
            compute_wire_layout_sizes((u32_max / 4) + 1, 1, 1, true, false, u32_max),
            Err(PolarQjlError::InvalidHeader("norm table size overflow"))
        ));
        // 2. `id_bytes` overflows 32-bit `usize` when custom IDs enabled
        assert!(matches!(
            compute_wire_layout_sizes((u32_max / 4) + 1, 1, 1, false, true, u32_max),
            Err(PolarQjlError::InvalidHeader("id table size overflow"))
        ));
        // 3. `polar_bytes` (`num_vectors * polar_words * 8`) overflows 32-bit `usize`
        assert!(matches!(
            compute_wire_layout_sizes(u32_max / 16, 4, 1, false, false, u32_max),
            Err(PolarQjlError::InvalidHeader("polar byte size overflow"))
        ));
        // 4. `qjl_bytes` overflows 32-bit `usize`
        assert!(matches!(
            compute_wire_layout_sizes(u32_max / 16, 1, 4, true, false, u32_max),
            Err(PolarQjlError::InvalidHeader("qjl byte size overflow"))
        ));
        // 5. Total payload sum overflows 32-bit `usize` even when each section individually fits
        assert!(matches!(
            compute_wire_layout_sizes(u32_max / 14, 1, 1, true, true, u32_max),
            Err(PolarQjlError::InvalidHeader("total payload length overflow"))
        ));
    }
}
