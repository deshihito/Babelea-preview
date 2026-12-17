//! Core data types: the atomic fact as stored in token space.

/// Token identifier in the paired tokenizer's vocabulary.
/// The pack delimiter is declared per tokenizer binding
/// (`tokenizer::Tokenizer::delimiter`), not fixed here.
pub type TokenId = u32;

/// Days since the Unix epoch. All dates are stored resolved to absolute
/// days at write time; relative dates never enter the store.
pub type Day = i64;

/// Stable fact identifier, derived from the fact's token block content.
pub type FactId = u64;

/// A fact stored as one independently tokenized block.
///
/// The block is tokenized on its own at ingest, so its token sequence is
/// invariant: it never changes with position or neighbouring facts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenBlock {
    pub tokens: Vec<TokenId>,
}

impl TokenBlock {
    pub fn len(&self) -> usize {
        self.tokens.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// Kind of a fact, used for typed-term weighting at retrieval time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FactKind {
    Assertion,
    Event,
    Preference,
    Instruction,
}

/// Kind of an entity mention, used for typed-term weighting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EntityKind {
    Person,
    Place,
    Date,
    Number,
    Organization,
    Other,
}

/// A typed entity mention inside a fact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entity {
    /// Surface form as it appeared at the ingest boundary.
    pub surface: String,
    pub kind: EntityKind,
    /// Token ids of the surface form in the paired tokenizer, plus
    /// the token ids of any alias forms registered for this entity
    /// at write time (see `ingest::RawFact::aliases`).
    pub token_ids: Vec<TokenId>,
    /// Token sequences of the alias forms registered for this
    /// entity, one sequence per alias text. Kept as sequences (not
    /// folded into the surface token bag) so anchor matching can
    /// require a whole-alias match: the bag makes フランス
    /// contiguous inside Paris's descriptive alias フランスの首都,
    /// which tied every Paris fact with the France-capital gold
    /// fact at one score (SPEC §11.7).
    pub alias_token_seqs: Vec<Vec<TokenId>>,
}

/// Kind of a typed relation edge (SPEC §9.2). The first adopted
/// type is `LocatedIn` (part-of): the relation located-in
/// propagation (§9.5) composes through. `BornIn`, `DiedIn`, and
/// `HeadquarteredIn` are the place-valued relations whose object
/// a located-in edge can lift to an ancestor place ("born in
/// Ulm" + "Ulm located in Germany" ⇒ "born in Germany").
/// `CitizenOf`, `Capital`, `CreatedBy`, and `CountryOfOrigin`
/// are the non-place relations of the closed composition set
/// (§9.6): citizen-of ∘ capital, country-of-origin ∘ capital,
/// created-by ∘ born-in. They are typed so derivation can find
/// them; composition conclusions are terminal (they carry no
/// relation edge and never compose further).
///
/// Cycle 18 (§12.18) adds the emergence algebra kinds:
/// `SubclassOf`, `PartOf`, `DependsOn`, `Requires`, `Before`,
/// and `Comparative` are transitive; `SubclassOf` also inherits
/// `Requires`/`DependsOn` attributes from its superclass;
/// `Requires`/`DependsOn` composed with `Unavailable` mints a
/// terminal cannot-be-satisfied conclusion; `UniversalIsA`
/// ("Every A is a B") is transitive and composes with `NoIsA`
/// ("No B is a C") into `NoIsA`. These frames do not occur in
/// the batch-3 production statements (counted, §12.18), so the
/// algebra is inert there by construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RelationKind {
    LocatedIn,
    BornIn,
    DiedIn,
    HeadquarteredIn,
    CitizenOf,
    Capital,
    CreatedBy,
    CountryOfOrigin,
    SubclassOf,
    PartOf,
    DependsOn,
    Requires,
    Before,
    Comparative,
    Unavailable,
    UniversalIsA,
    NoIsA,
}

impl RelationKind {
    /// The statement frame this relation is rendered with — the
    /// closed template set derivation types and renders by. The
    /// production library's conversion templates (SPEC §11.2) use
    /// exactly these frames; a general fact stating one of them
    /// ("Alice was born in Kyoto.") is typed the same way. Two
    /// kinds are stated inverted in the production templates —
    /// "The capital of France is Paris." asserts
    /// `Capital { France, Paris }`, "The country of origin of
    /// pizza is Italy." asserts `CountryOfOrigin { pizza, Italy }`
    /// — so ingest types those by their prefix form, not by this
    /// frame; the frame here is only the subject–object rendering
    /// and is never used to parse or render those two kinds.
    pub fn frame(self) -> &'static str {
        match self {
            RelationKind::LocatedIn => " is located in ",
            RelationKind::BornIn => " was born in ",
            RelationKind::DiedIn => " died in ",
            RelationKind::HeadquarteredIn => " is headquartered in ",
            RelationKind::CitizenOf => " is a citizen of ",
            RelationKind::Capital => " has capital ",
            RelationKind::CreatedBy => " was created by ",
            RelationKind::CountryOfOrigin => " has country of origin ",
            RelationKind::SubclassOf => " is a subclass of ",
            RelationKind::PartOf => " is part of ",
            RelationKind::DependsOn => " depends on ",
            RelationKind::Requires => " requires ",
            RelationKind::Before => " happened before ",
            // Comparative, Unavailable, UniversalIsA, and NoIsA
            // are typed by their own forms in ingest (the
            // comparative adjective rides in RelationEdge::label)
            // and rendered by derive::render_edge; these frames
            // are never used to parse or render them.
            RelationKind::Comparative => " than ",
            RelationKind::Unavailable => " is unavailable",
            RelationKind::UniversalIsA => " is a ",
            RelationKind::NoIsA => " is a ",
        }
    }

    /// Whether this relation composes with itself (cycle 18,
    /// §12.18): `A <kind> B` + `B <kind> C` ⇒ `A <kind> C`.
    /// Comparative additionally requires the same adjective
    /// (`RelationEdge::label`); located-in transitivity already
    /// runs through place-valued propagation (§9.5) and is not
    /// repeated here.
    pub fn is_transitive(self) -> bool {
        matches!(
            self,
            RelationKind::SubclassOf
                | RelationKind::PartOf
                | RelationKind::DependsOn
                | RelationKind::Requires
                | RelationKind::Before
                | RelationKind::Comparative
                | RelationKind::UniversalIsA
        )
    }

    /// Whether same-kind facts with different objects coexist
    /// instead of superseding each other: containment and the
    /// cycle-18 algebra relations are multi-valued (a module
    /// depends on many modules; a class has several
    /// superclasses). The §9.6 composition kinds and
    /// `Unavailable` keep ordinary supersession.
    pub fn is_multi_valued(self) -> bool {
        self.is_place_valued()
            || matches!(
                self,
                RelationKind::SubclassOf
                    | RelationKind::PartOf
                    | RelationKind::DependsOn
                    | RelationKind::Requires
                    | RelationKind::Before
                    | RelationKind::Comparative
                    | RelationKind::UniversalIsA
                    | RelationKind::NoIsA
            )
    }

    /// Whether this relation's object is a place a located-in
    /// edge can lift (§9.5). Place-valued relations are
    /// multi-valued containment assertions for supersession
    /// purposes; the composition kinds are not — a capital
    /// succession must still supersede the old capital (§9.6).
    pub fn is_place_valued(self) -> bool {
        matches!(
            self,
            RelationKind::LocatedIn
                | RelationKind::BornIn
                | RelationKind::DiedIn
                | RelationKind::HeadquarteredIn
        )
    }

    /// Wikidata property ids this relation corresponds to, for
    /// cross-checking against registered predicate ids when the
    /// ingest boundary supplied them.
    pub fn property_ids(self) -> &'static [&'static str] {
        match self {
            // P17 (country) and P131 (located in the administrative
            // territorial entity) render with the same frame and
            // are both part-of edges for derivation.
            RelationKind::LocatedIn => &["P17", "P131"],
            RelationKind::BornIn => &["P19"],
            RelationKind::DiedIn => &["P20"],
            RelationKind::HeadquarteredIn => &["P159"],
            RelationKind::CitizenOf => &["P27"],
            RelationKind::Capital => &["P36"],
            RelationKind::CreatedBy => &["P170"],
            RelationKind::CountryOfOrigin => &["P495"],
            RelationKind::SubclassOf => &["P279"],
            RelationKind::PartOf => &["P361"],
            // No registered property mapping: statements carrying
            // predicate ids never type as these kinds, so a
            // production statement whose value happens to contain
            // the frame words cannot enter the algebra.
            RelationKind::DependsOn
            | RelationKind::Requires
            | RelationKind::Before
            | RelationKind::Comparative
            | RelationKind::Unavailable
            | RelationKind::UniversalIsA
            | RelationKind::NoIsA => &[],
        }
    }

    /// Wire `rel_kind: u8` code in the `ProseRelation` namespace (`0..=31`).
    #[inline]
    pub const fn as_u8(self) -> u8 {
        match self {
            RelationKind::LocatedIn => 0,
            RelationKind::BornIn => 1,
            RelationKind::DiedIn => 2,
            RelationKind::HeadquarteredIn => 3,
            RelationKind::CitizenOf => 4,
            RelationKind::Capital => 5,
            RelationKind::CreatedBy => 6,
            RelationKind::CountryOfOrigin => 7,
            RelationKind::SubclassOf => 8,
            RelationKind::PartOf => 9,
            RelationKind::DependsOn => 10,
            RelationKind::Requires => 11,
            RelationKind::Before => 12,
            RelationKind::Comparative => 13,
            RelationKind::Unavailable => 14,
            RelationKind::UniversalIsA => 15,
            RelationKind::NoIsA => 16,
        }
    }

    /// Decode a wire `rel_kind: u8` code in the `ProseRelation` namespace (`0..=31`).
    #[inline]
    pub const fn from_u8(code: u8) -> Option<Self> {
        match code {
            0 => Some(RelationKind::LocatedIn),
            1 => Some(RelationKind::BornIn),
            2 => Some(RelationKind::DiedIn),
            3 => Some(RelationKind::HeadquarteredIn),
            4 => Some(RelationKind::CitizenOf),
            5 => Some(RelationKind::Capital),
            6 => Some(RelationKind::CreatedBy),
            7 => Some(RelationKind::CountryOfOrigin),
            8 => Some(RelationKind::SubclassOf),
            9 => Some(RelationKind::PartOf),
            10 => Some(RelationKind::DependsOn),
            11 => Some(RelationKind::Requires),
            12 => Some(RelationKind::Before),
            13 => Some(RelationKind::Comparative),
            14 => Some(RelationKind::Unavailable),
            15 => Some(RelationKind::UniversalIsA),
            16 => Some(RelationKind::NoIsA),
            _ => None,
        }
    }
}

/// Wire namespace partition for `CompactRelationEdge::rel_kind: u8` (Phase 15, #117).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EdgeNamespace {
    /// `0..=31`: Prose reasoning relations ([`RelationKind`]).
    Prose,
    /// `32..=95`: Code AST dependency relations ([`CodeEdgeKind`]).
    Code,
    /// `96..=159`: Epistemic & proof provenance relations ([`EpistemicProofEdgeKind`]).
    Epistemic,
    /// `160..=255`: Reserved for future namespaces.
    Reserved,
}

impl EdgeNamespace {
    /// Classify a raw wire `rel_kind: u8` into its namespace.
    #[inline]
    pub const fn from_rel_kind(code: u8) -> Self {
        match code {
            0..=31 => EdgeNamespace::Prose,
            32..=95 => EdgeNamespace::Code,
            96..=159 => EdgeNamespace::Epistemic,
            _ => EdgeNamespace::Reserved,
        }
    }
}

/// Code AST dependency edge kinds occupying wire namespace `32..=95` (Phase 15, #117/#118).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CodeEdgeKind {
    Calls = 32,
    Implements = 33,
    HasField = 34,
    HasVariant = 35,
    Imports = 36,
    TestCovers = 37,
    TypeRef = 38,
}

impl CodeEdgeKind {
    /// Wire `rel_kind: u8` code in `32..=95`.
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Decode a wire `rel_kind: u8` code in the `CodeEdgeKind` namespace (`32..=95`).
    #[inline]
    pub const fn from_u8(code: u8) -> Option<Self> {
        match code {
            32 => Some(CodeEdgeKind::Calls),
            33 => Some(CodeEdgeKind::Implements),
            34 => Some(CodeEdgeKind::HasField),
            35 => Some(CodeEdgeKind::HasVariant),
            36 => Some(CodeEdgeKind::Imports),
            37 => Some(CodeEdgeKind::TestCovers),
            38 => Some(CodeEdgeKind::TypeRef),
            _ => None,
        }
    }
}

/// Epistemic and proof provenance edge kinds occupying wire namespace `96..=159` (Phase 15, #117/#120).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum EpistemicProofEdgeKind {
    RequiresPremise = 96,
    Cites = 97,
    Contradicts = 98,
    Taints = 99,
    Supersedes = 100,
}

impl EpistemicProofEdgeKind {
    /// Wire `rel_kind: u8` code in `96..=159`.
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Decode a wire `rel_kind: u8` code in the `EpistemicProofEdgeKind` namespace (`96..=159`).
    #[inline]
    pub const fn from_u8(code: u8) -> Option<Self> {
        match code {
            96 => Some(EpistemicProofEdgeKind::RequiresPremise),
            97 => Some(EpistemicProofEdgeKind::Cites),
            98 => Some(EpistemicProofEdgeKind::Contradicts),
            99 => Some(EpistemicProofEdgeKind::Taints),
            100 => Some(EpistemicProofEdgeKind::Supersedes),
            _ => None,
        }
    }
}

/// Unified 3-namespace typed edge kind backed by a single `rel_kind: u8` wire byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TypedEdgeKind {
    Prose(RelationKind),
    Code(CodeEdgeKind),
    Epistemic(EpistemicProofEdgeKind),
}

impl TypedEdgeKind {
    /// Wire `rel_kind: u8` representation.
    #[inline]
    pub const fn as_u8(self) -> u8 {
        match self {
            TypedEdgeKind::Prose(k) => k.as_u8(),
            TypedEdgeKind::Code(k) => k.as_u8(),
            TypedEdgeKind::Epistemic(k) => k.as_u8(),
        }
    }

    /// Decode a wire `rel_kind: u8` into a typed edge kind across all 3 namespaces.
    #[inline]
    pub const fn from_u8(code: u8) -> Option<Self> {
        if let Some(p) = RelationKind::from_u8(code) {
            Some(TypedEdgeKind::Prose(p))
        } else if let Some(c) = CodeEdgeKind::from_u8(code) {
            Some(TypedEdgeKind::Code(c))
        } else if let Some(e) = EpistemicProofEdgeKind::from_u8(code) {
            Some(TypedEdgeKind::Epistemic(e))
        } else {
            None
        }
    }

    /// Namespace of this typed edge kind.
    #[inline]
    pub const fn namespace(self) -> EdgeNamespace {
        match self {
            TypedEdgeKind::Prose(_) => EdgeNamespace::Prose,
            TypedEdgeKind::Code(_) => EdgeNamespace::Code,
            TypedEdgeKind::Epistemic(_) => EdgeNamespace::Epistemic,
        }
    }
}

/// `CompactRelationEdge::edge_flags` bit: edge originates from a test function or test module.
pub const EDGE_FLAG_IS_TEST_ORIGIN: u16 = 1 << 0;
/// `CompactRelationEdge::edge_flags` bit: edge represents a direct call site.
pub const EDGE_FLAG_IS_DIRECT_CALL: u16 = 1 << 1;
/// `CompactRelationEdge::edge_flags` bit: edge represents a trait / interface implementation.
pub const EDGE_FLAG_IS_TRAIT_IMPL: u16 = 1 << 2;
/// `CompactRelationEdge::edge_flags` bit: edge is eligible for or derived from transitive traversal.
pub const EDGE_FLAG_TRANSITIVE: u16 = 1 << 3;
/// `CompactRelationEdge::edge_flags` bit: edge is guarded by a conditional/negation scope (`SpanScopeRecord`).
pub const EDGE_FLAG_GUARDED: u16 = 1 << 4;
/// `CompactRelationEdge::edge_flags` bit: edge was resolved deterministically against a verified symbol table.
pub const EDGE_FLAG_VERIFIED: u16 = 1 << 5;
/// Bitmask for optional 4-bit quantized edge weight stored in bits `12..=15` (`0` = default/legacy).
pub const EDGE_FLAG_WEIGHT_MASK: u16 = 0xF000;
/// Bit shift for the 4-bit quantized edge weight in `edge_flags`.
pub const EDGE_FLAG_WEIGHT_SHIFT: u16 = 12;

/// Extract the 4-bit quantized weight (`0..=15`) encoded in `edge_flags` (`0` for legacy v1/v2 edges).
#[inline]
pub const fn edge_weight_quantized(edge_flags: u16) -> u8 {
    ((edge_flags & EDGE_FLAG_WEIGHT_MASK) >> EDGE_FLAG_WEIGHT_SHIFT) as u8
}

/// Attach a 4-bit quantized weight (`0..=15`) into `edge_flags` while preserving attribute bits.
#[inline]
pub const fn with_edge_weight(edge_flags: u16, weight4: u8) -> u16 {
    (edge_flags & !EDGE_FLAG_WEIGHT_MASK) | (((weight4 & 0x0F) as u16) << EDGE_FLAG_WEIGHT_SHIFT)
}

/// A 3-namespace typed multigraph edge emitted directly from AST or epistemic extractors (Phase 15, #117).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypedRelationEdge {
    pub kind: TypedEdgeKind,
    pub subject: String,
    pub object: String,
    pub label: Option<String>,
    pub edge_flags: u16,
}

impl TypedRelationEdge {
    /// Lift a legacy prose [`RelationEdge`] into a [`TypedRelationEdge`] with `edge_flags = 0`.
    pub fn from_prose(edge: &RelationEdge) -> Self {
        Self {
            kind: TypedEdgeKind::Prose(edge.kind),
            subject: edge.subject.clone(),
            object: edge.object.clone(),
            label: edge.label.clone(),
            edge_flags: 0,
        }
    }

    /// Construct a code-namespace edge (`CodeEdgeKind`, `32..=95`).
    pub fn code(
        kind: CodeEdgeKind,
        subject: impl Into<String>,
        object: impl Into<String>,
        edge_flags: u16,
    ) -> Self {
        Self {
            kind: TypedEdgeKind::Code(kind),
            subject: subject.into(),
            object: object.into(),
            label: None,
            edge_flags,
        }
    }

    /// Construct an epistemic/proof-namespace edge (`EpistemicProofEdgeKind`, `96..=159`).
    pub fn epistemic(
        kind: EpistemicProofEdgeKind,
        subject: impl Into<String>,
        object: impl Into<String>,
        edge_flags: u16,
    ) -> Self {
        Self {
            kind: TypedEdgeKind::Epistemic(kind),
            subject: subject.into(),
            object: object.into(),
            label: None,
            edge_flags,
        }
    }
}

/// Traversal direction filter for [`EdgeFilterMask`] (Phase 15, #119).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EdgeDirectionFilter {
    /// Follow only forward edges (`direction == 0`, `src -> dst`).
    Forward,
    /// Follow only reverse edges (`direction == 1`, `dst -> src`).
    Reverse,
    /// Follow both forward and reverse edges.
    Both,
}

/// Zero-allocation read-time selective closure filter over `TAG_RELATION_CSR` (Phase 15, #119).
///
/// Uses a 192-bit (`[u64; 3]`) allowed-kind bitmask covering all three `rel_kind`
/// namespaces (`0..=31` Prose, `32..=95` Code, `96..=159` Epistemic), direction filter,
/// hop cap, `edge_flags` include/exclude masks, and hub-degree decay
/// `1.0 / (2.0 + deg as f32).log2()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EdgeFilterMask {
    /// Union bitmask over `rel_kind: u8` (`0..192`) allowed in at least one direction.
    pub allowed_kinds: [u64; 3],
    /// Per-kind bitmask over `rel_kind: u8` (`0..192`) allowed in forward direction (`direction == 0`).
    pub forward_kinds: [u64; 3],
    /// Per-kind bitmask over `rel_kind: u8` (`0..192`) allowed in reverse direction (`direction == 1`).
    pub reverse_kinds: [u64; 3],
    /// Default allowed edge direction (`Forward`, `Reverse`, `Both`) for builder methods.
    pub direction: EdgeDirectionFilter,
    /// Maximum hop depth for selective closure traversal.
    pub max_hops: u8,
    /// Any edge with `(edge_flags & excluded_flags) != 0` is skipped.
    pub excluded_flags: u16,
    /// Any edge without `(edge_flags & required_flags) == required_flags` is skipped.
    pub required_flags: u16,
    /// Whether hub degree decay `1.0 / (2.0 + deg as f32).log2()` is applied to traversal scores.
    pub hub_degree_decay: bool,
}

impl Default for EdgeFilterMask {
    fn default() -> Self {
        Self::allow_all(2)
    }
}

impl EdgeFilterMask {
    /// Permissive mask allowing all edge kinds and both directions up to `max_hops`.
    #[inline]
    pub const fn allow_all(max_hops: u8) -> Self {
        Self {
            allowed_kinds: [u64::MAX; 3],
            forward_kinds: [u64::MAX; 3],
            reverse_kinds: [u64::MAX; 3],
            direction: EdgeDirectionFilter::Both,
            max_hops,
            excluded_flags: 0,
            required_flags: 0,
            hub_degree_decay: true,
        }
    }

    /// Empty mask permitting no edge kinds until enabled via builder methods.
    #[inline]
    pub const fn empty(direction: EdgeDirectionFilter, max_hops: u8) -> Self {
        Self {
            allowed_kinds: [0; 3],
            forward_kinds: [0; 3],
            reverse_kinds: [0; 3],
            direction,
            max_hops,
            excluded_flags: 0,
            required_flags: 0,
            hub_degree_decay: true,
        }
    }

    /// Enable a raw `rel_kind: u8` (`0..192`) in a specific traversal direction.
    #[inline]
    pub const fn with_kind_code_in_direction(
        mut self,
        rel_kind: u8,
        dir: EdgeDirectionFilter,
    ) -> Self {
        let idx = (rel_kind / 64) as usize;
        if idx < 3 {
            let bit = 1u64 << (rel_kind % 64);
            self.allowed_kinds[idx] |= bit;
            match dir {
                EdgeDirectionFilter::Forward => {
                    self.forward_kinds[idx] |= bit;
                }
                EdgeDirectionFilter::Reverse => {
                    self.reverse_kinds[idx] |= bit;
                }
                EdgeDirectionFilter::Both => {
                    self.forward_kinds[idx] |= bit;
                    self.reverse_kinds[idx] |= bit;
                }
            }
            let has_fwd = (self.forward_kinds[0] | self.forward_kinds[1] | self.forward_kinds[2]) != 0;
            let has_rev = (self.reverse_kinds[0] | self.reverse_kinds[1] | self.reverse_kinds[2]) != 0;
            if has_fwd && has_rev {
                self.direction = EdgeDirectionFilter::Both;
            }
        }
        self
    }

    /// Enable a raw `rel_kind: u8` (`0..192`) in the mask's default direction.
    #[inline]
    pub const fn with_kind_code(self, rel_kind: u8) -> Self {
        let dir = self.direction;
        self.with_kind_code_in_direction(rel_kind, dir)
    }

    /// Disable a raw `rel_kind: u8` (`0..192`) in all directions.
    #[inline]
    pub const fn without_kind_code(mut self, rel_kind: u8) -> Self {
        let idx = (rel_kind / 64) as usize;
        if idx < 3 {
            let bit = 1u64 << (rel_kind % 64);
            self.allowed_kinds[idx] &= !bit;
            self.forward_kinds[idx] &= !bit;
            self.reverse_kinds[idx] &= !bit;
        }
        self
    }

    /// Enable a prose [`RelationKind`] in the mask's default direction.
    #[inline]
    pub const fn with_prose(self, kind: RelationKind) -> Self {
        self.with_kind_code(kind.as_u8())
    }

    /// Enable a prose [`RelationKind`] in an explicit traversal direction.
    #[inline]
    pub const fn with_prose_in_direction(
        self,
        kind: RelationKind,
        dir: EdgeDirectionFilter,
    ) -> Self {
        self.with_kind_code_in_direction(kind.as_u8(), dir)
    }

    /// Enable a code [`CodeEdgeKind`] in the mask's default direction.
    #[inline]
    pub const fn with_code(self, kind: CodeEdgeKind) -> Self {
        self.with_kind_code(kind.as_u8())
    }

    /// Enable a code [`CodeEdgeKind`] in an explicit traversal direction.
    #[inline]
    pub const fn with_code_in_direction(
        self,
        kind: CodeEdgeKind,
        dir: EdgeDirectionFilter,
    ) -> Self {
        self.with_kind_code_in_direction(kind.as_u8(), dir)
    }

    /// Enable an epistemic/proof [`EpistemicProofEdgeKind`] in the mask's default direction.
    #[inline]
    pub const fn with_epistemic(self, kind: EpistemicProofEdgeKind) -> Self {
        self.with_kind_code(kind.as_u8())
    }

    /// Enable an epistemic/proof [`EpistemicProofEdgeKind`] in an explicit traversal direction.
    #[inline]
    pub const fn with_epistemic_in_direction(
        self,
        kind: EpistemicProofEdgeKind,
        dir: EdgeDirectionFilter,
    ) -> Self {
        self.with_kind_code_in_direction(kind.as_u8(), dir)
    }

    /// Set the traversal direction filter uniformly for all currently enabled kinds.
    #[inline]
    pub const fn with_direction(mut self, direction: EdgeDirectionFilter) -> Self {
        self.direction = direction;
        match direction {
            EdgeDirectionFilter::Forward => {
                self.forward_kinds = self.allowed_kinds;
                self.reverse_kinds = [0; 3];
            }
            EdgeDirectionFilter::Reverse => {
                self.forward_kinds = [0; 3];
                self.reverse_kinds = self.allowed_kinds;
            }
            EdgeDirectionFilter::Both => {
                self.forward_kinds = self.allowed_kinds;
                self.reverse_kinds = self.allowed_kinds;
            }
        }
        self
    }

    /// Set the maximum hop count.
    #[inline]
    pub const fn with_max_hops(mut self, max_hops: u8) -> Self {
        self.max_hops = max_hops;
        self
    }

    /// Exclude edges having any bit in `flags` set.
    #[inline]
    pub const fn excluding_flags(mut self, flags: u16) -> Self {
        self.excluded_flags |= flags;
        self
    }

    /// Require edges to have all bits in `flags` set.
    #[inline]
    pub const fn requiring_flags(mut self, flags: u16) -> Self {
        self.required_flags |= flags;
        self
    }

    /// Toggle hub degree decay (`1.0 / (2.0 + deg as f32).log2()`).
    #[inline]
    pub const fn with_hub_degree_decay(mut self, enabled: bool) -> Self {
        self.hub_degree_decay = enabled;
        self
    }

    /// Preset for production code localization: allows `Calls | HasField | TypeRef | Implements`,
    /// excludes `TestCovers` and `EDGE_FLAG_IS_TEST_ORIGIN`, 2-hop traversal with hub degree decay.
    #[inline]
    pub const fn code_localization() -> Self {
        Self::empty(EdgeDirectionFilter::Both, 2)
            .with_code(CodeEdgeKind::Calls)
            .with_code(CodeEdgeKind::HasField)
            .with_code(CodeEdgeKind::TypeRef)
            .with_code(CodeEdgeKind::Implements)
            .excluding_flags(EDGE_FLAG_IS_TEST_ORIGIN)
            .with_hub_degree_decay(true)
    }

    /// Preset for test-impact analysis: traverses reverse `TestCovers` edges to find tests
    /// covering a modified production symbol.
    #[inline]
    pub const fn test_impact() -> Self {
        Self::empty(EdgeDirectionFilter::Reverse, 2)
            .with_code(CodeEdgeKind::TestCovers)
            .with_hub_degree_decay(true)
    }

    /// Preset for premise closure / proof-dependency tracing: traverses reverse `RequiresPremise` edges.
    #[inline]
    pub const fn premise_closure() -> Self {
        Self::empty(EdgeDirectionFilter::Reverse, 3)
            .with_epistemic(EpistemicProofEdgeKind::RequiresPremise)
            .with_hub_degree_decay(true)
    }

    /// Preset for epistemic taint propagation: reverse `RequiresPremise | DependsOn`
    /// combined with forward `Taints`.
    #[inline]
    pub const fn taint_closure() -> Self {
        Self::empty(EdgeDirectionFilter::Both, 3)
            .with_epistemic_in_direction(
                EpistemicProofEdgeKind::RequiresPremise,
                EdgeDirectionFilter::Reverse,
            )
            .with_prose_in_direction(RelationKind::DependsOn, EdgeDirectionFilter::Reverse)
            .with_epistemic_in_direction(
                EpistemicProofEdgeKind::Taints,
                EdgeDirectionFilter::Forward,
            )
            .with_hub_degree_decay(true)
    }

    /// Returns `true` iff `rel_kind` is enabled in `allowed_kinds`.
    #[inline]
    pub const fn allows_kind(&self, rel_kind: u8) -> bool {
        let idx = (rel_kind / 64) as usize;
        if idx >= 3 {
            return false;
        }
        (self.allowed_kinds[idx] & (1u64 << (rel_kind % 64))) != 0
    }

    /// Returns `true` iff `direction` (`0` = forward, `1` = reverse) matches `self.direction`.
    #[inline]
    pub const fn allows_direction(&self, direction: u8) -> bool {
        match self.direction {
            EdgeDirectionFilter::Forward => direction == 0,
            EdgeDirectionFilter::Reverse => direction == 1,
            EdgeDirectionFilter::Both => direction <= 1,
        }
    }

    /// Returns `true` iff `edge_flags` satisfies both `excluded_flags` and `required_flags`.
    #[inline]
    pub const fn allows_flags(&self, edge_flags: u16) -> bool {
        (edge_flags & self.excluded_flags) == 0
            && (edge_flags & self.required_flags) == self.required_flags
    }

    /// Returns `true` iff `rel_kind` is enabled for the given raw CSR `direction`
    /// (`0` = forward, `1` = reverse).
    #[inline]
    pub const fn allows_kind_in_direction(&self, rel_kind: u8, direction: u8) -> bool {
        let idx = (rel_kind / 64) as usize;
        if idx >= 3 {
            return false;
        }
        let bit = 1u64 << (rel_kind % 64);
        match direction {
            0 => (self.forward_kinds[idx] & bit) != 0,
            1 => (self.reverse_kinds[idx] & bit) != 0,
            _ => false,
        }
    }

    /// Combined zero-allocation predicate for raw CSR edge fields.
    #[inline]
    pub const fn matches_raw(&self, rel_kind: u8, direction: u8, edge_flags: u16) -> bool {
        self.allows_kind_in_direction(rel_kind, direction) && self.allows_flags(edge_flags)
    }

    /// Hub degree decay multiplier `1.0 / (2.0 + deg as f32).log2()` in `(0.0, 1.0]`.
    #[inline]
    pub fn hub_decay_factor(degree: usize) -> f32 {
        1.0 / (2.0 + degree as f32).log2()
    }

    /// Compute the effective decay multiplier for a node of degree `degree`
    /// (`1.0` when `hub_degree_decay` is disabled).
    #[inline]
    pub fn decay_for_degree(&self, degree: usize) -> f32 {
        if self.hub_degree_decay {
            Self::hub_decay_factor(degree)
        } else {
            1.0
        }
    }
}

/// A typed relation edge carried by a fact (SPEC §9.2): the fact
/// asserts `subject <kind> object`, with both surfaces as they
/// appear in the statement. Present only when ingest could type
/// the statement deterministically (closed frame set, see
/// [`RelationKind::frame`]); most facts carry none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelationEdge {
    pub kind: RelationKind,
    pub subject: String,
    pub object: String,
    /// Relation qualifier the kind alone does not carry: the
    /// comparative adjective for `Comparative` ("taller"),
    /// `None` for every other kind. Transitive composition of
    /// comparatives requires equal labels — taller-than does
    /// not compose with heavier-than.
    pub label: Option<String>,
}

/// Reference back to the verbatim source a fact was atomized from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceRef {
    /// Source pack identifier (a batch id, not reader-facing text).
    pub pack: String,
    /// Byte span (start, end) of the source text this fact came from.
    pub span: (usize, usize),
    /// Human title of the source the fact was atomized from (cycle
    /// 17, SPEC §12.17): the paragraph/article title on prose
    /// ingest, registered at write time via
    /// `ingest::ingest_with_title`. `None` on typed surfaces
    /// (production statements, coding spec facts), whose source
    /// pack names are batch ids. When present, pack serialization
    /// prefixes the fact with `"<title>: "` and charges those
    /// tokens to the budget by default
    /// (`PackConfig::serialize_fact_titles`): a prose sentence
    /// often does not name the entity it is about ("The series is
    /// primarily sponsored by …"), and the reader measured
    /// +0.040 EM from seeing the title at equal pack, still
    /// winning with the title charged to the budget (cycle 16).
    /// The title is also registered as an alias surface at ingest,
    /// so retrieval sees it whether or not it is serialized.
    pub title: Option<String>,
}

/// One atomic fact in the store.
#[derive(Clone, Debug)]
pub struct Fact {
    pub id: FactId,
    pub block: TokenBlock,
    pub entities: Vec<Entity>,
    pub kind: FactKind,
    /// Validity interval of the claim (valid time), resolved at write time.
    pub valid_from: Option<Day>,
    pub valid_to: Option<Day>,
    /// Whether the validity interval was stated by the source itself
    /// (an explicit validity clause at ingest; see
    /// `ingest::parse_validity_clause`), as opposed to a lone
    /// statement date or an end set later by supersession. Two
    /// explicit-interval facts whose intervals do not overlap never
    /// supersede each other (both are true, at different times), and
    /// patch removal never strips an explicit interval end.
    pub validity_explicit: bool,
    /// When the fact entered the store (record time).
    pub recorded_at: Day,
    /// Supersession links. A fact with `superseded_by` set is never packed.
    pub supersedes: Option<FactId>,
    pub superseded_by: Option<FactId>,
    /// Subject key for automatic supersession (draft rule, see
    /// `ingest`): the surface of the fact's first entity in text order,
    /// or the statement's first whitespace-delimited token when the
    /// fact has no entities.
    pub subject: Option<String>,
    /// Predicate signature for automatic supersession (see `ingest`):
    /// the statement's frame words — everything except entity and
    /// date spans — lowercased and punctuation-trimmed. Supersession
    /// only fires between facts whose signatures match, so a birth
    /// fact can never be superseded by a death fact. `None` when the
    /// statement has no frame words (entities and dates only); such
    /// facts share the empty signature and keep the pre-signature
    /// behaviour among themselves.
    pub predicate: Option<String>,
    pub source: SourceRef,
    /// Index surface in token space: the block's own tokens plus synonyms
    /// and paraphrase tokens added at write time.
    pub surface_tokens: Vec<TokenId>,
    /// The subset of `surface_tokens` added as case-folded word
    /// forms at write time (cycle 16, SPEC §12.16; see
    /// `retrieve::folded_word_tokens`). Kept separately so the
    /// relevance gate can exclude them: folded forms are a
    /// ranking normalisation, not evidence the query is about
    /// the fact — counting them as shared content tokens let
    /// unrelated queries through the gate on a single folded
    /// word. Empty when surface folding is off.
    pub folded_tokens: Vec<TokenId>,
    /// Write-time predicate-surface registrations, in token space:
    /// token sequences of the relation words this fact was asserted
    /// through (for the production library, the Japanese labels of
    /// its Wikidata property — 首都, 公用語, 生まれ). Registered at
    /// ingest from alias pairs keyed by property id; empty when no
    /// predicate structure was registered. The relevance gate uses
    /// them as the relation-side evidence for CJK queries (SPEC
    /// §11.7): sharing an entity name alone is not evidence the
    /// query asks about a stored relation. Sequences shorter than
    /// two characters are not registered (a lone 国 or 都 is a
    /// fragment, not a relation word).
    pub predicate_token_seqs: Vec<Vec<TokenId>>,
    /// Structured identifiers of the relation(s) this fact was
    /// asserted through, as registered at ingest (for the
    /// production library, Wikidata property ids — `P36` capital,
    /// `P37` official language). Empty when no predicate structure
    /// was registered. Kept beside [`Fact::predicate_token_seqs`]
    /// because the two answer different gate questions: the token
    /// sequences say whether the query names the relation in words
    /// （首都）, the ids say whether the relation's *answer type*
    /// matches the query's interrogative （どこ asks for a place,
    /// いつ for a date) when the query names no relation word at
    /// all (SPEC §11.7, cycle 4). Unlike the token sequences, an
    /// id is registered even when its label is a single character
    /// （国 for `P17`): the id is structure, not a word fragment.
    pub predicate_ids: Vec<String>,
    /// Typed relation edge this fact asserts, when ingest could
    /// type it (SPEC §9.2; see [`RelationEdge`]). Derivation
    /// (§9.3) composes located-in edges through place-valued
    /// relations; untyped facts never participate.
    pub relation: Option<RelationEdge>,
    /// Additional prose relation edges emitted by this fact (Phase 15, #117).
    /// Keeps [`Fact::relation`] backward-compatible while lifting the 1-edge-per-fact cap.
    pub extra_relations: Vec<RelationEdge>,
    /// Typed 3-namespace multigraph edges (`Prose` / `Code` / `Epistemic`) with `edge_flags`
    /// emitted directly by AST or epistemic extractors (Phase 15, #117/#118).
    pub typed_edges: Vec<TypedRelationEdge>,
    /// Provenance of a derived fact (SPEC §9.3): alternative
    /// premise sets this fact was materialized from at write time
    /// — one inner list per derivation path, each holding the
    /// premise fact ids of that path. Empty for directly ingested
    /// facts. A derived fact never outlives its premises: when
    /// every path has a premise superseded or removed with its
    /// patch, the derived fact is retracted in the same operation
    /// (see `derive`); a path with a dead premise is pruned while
    /// another path still stands.
    pub derived_from: Vec<Vec<FactId>>,
    /// Distinct hashes of the fact's ASCII words (statement,
    /// source title, and alias texts; lowercased, split on
    /// non-alphanumeric), registered at write time for the
    /// word-level candidate channel (cycle 17, SPEC §12.17).
    /// Word identity is what BPE token matching loses on case
    /// and boundary forms; the channel is prose-regime gated, so
    /// typed surfaces never rank by it. Non-ASCII words are not
    /// hashed: CJK matching is already calibrated in token
    /// space. See `word_hashes`.
    pub word_hashes: Vec<u64>,
    /// Derivation depth: 0 for directly ingested facts, else one
    /// more than the deepest premise of the first derivation path.
    /// Closure is bounded by a fixed depth cap (see `derive`).
    pub derivation_depth: u8,
}

impl Fact {
    /// Cost of this fact against a token budget, in exact tokens.
    pub fn token_len(&self) -> usize {
        self.block.len()
    }

    /// Iterate over all prose [`RelationEdge`]s carried by this fact
    /// ([`Fact::relation`] followed by [`Fact::extra_relations`]).
    pub fn all_relations(&self) -> impl Iterator<Item = &RelationEdge> {
        self.relation.iter().chain(self.extra_relations.iter())
    }

    /// Collect all 3-namespace [`TypedRelationEdge`]s emitted by this fact,
    /// combining legacy prose relations (`relation` + `extra_relations`) with `typed_edges`.
    pub fn all_typed_edges(&self) -> Vec<TypedRelationEdge> {
        let mut out = Vec::with_capacity(
            usize::from(self.relation.is_some())
                + self.extra_relations.len()
                + self.typed_edges.len(),
        );
        for rel in self.all_relations() {
            out.push(TypedRelationEdge::from_prose(rel));
        }
        out.extend(self.typed_edges.iter().cloned());
        out
    }
}

/// FNV-1a hash, used for content-derived ids and the naive test tokenizer.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Distinct hashes of the ASCII words in `text` (lowercased,
/// split on non-alphanumeric, so identifiers split at `_`):
/// the word-channel identity of a fact or query (cycle 17).
/// FNV-1a over the lowercase word bytes; collisions only merge
/// two words' document frequencies, they cannot mint evidence
/// the query did not name beyond a hash clash.
pub fn word_hashes(text: &str) -> Vec<u64> {
    let mut out: Vec<u64> = Vec::new();
    for word in text.split(|c: char| !c.is_alphanumeric()) {
        if word.is_empty() || !word.is_ascii() {
            continue;
        }
        let h = fnv1a(word.to_lowercase().as_bytes());
        if !out.contains(&h) {
            out.push(h);
        }
    }
    out
}

/// Derive a fact id from its token block.
pub fn fact_id_for(block: &TokenBlock) -> FactId {
    let mut bytes = Vec::with_capacity(block.tokens.len() * 4);
    for t in &block.tokens {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    fnv1a(&bytes)
}

/// Derive a fact id scoped to its source pack and optional article title,
/// preventing identical statements from distinct packs or titled articles
/// from colliding and overwriting each other in the store.
pub fn fact_id_for_source(
    block: &TokenBlock,
    source_pack: &str,
    title: Option<&str>,
) -> FactId {
    let mut bytes = Vec::with_capacity(
        block.tokens.len() * 4 + source_pack.len() + title.map_or(0, str::len) + 4,
    );
    for t in &block.tokens {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    bytes.push(0xff);
    bytes.extend_from_slice(source_pack.as_bytes());
    bytes.push(0xfe);
    if let Some(t) = title {
        bytes.extend_from_slice(t.as_bytes());
    }
    fnv1a(&bytes)
}
