//! Shared core contracts and data structures for Phase 22 (`#180 P22-F0`).
//!
//! Compatible with `#![forbid(unsafe_code)]` and `wasm32-unknown-unknown`.

/// Authoritative WAL operation kind (`assert` or `retract`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpKind {
    Assert,
    Retract,
}

impl OpKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Assert => "assert",
            Self::Retract => "retract",
        }
    }

    pub fn from_label(s: &str) -> Option<Self> {
        match s.trim() {
            "assert" => Some(Self::Assert),
            "retract" => Some(Self::Retract),
            _ => None,
        }
    }
}

/// Truth polarity inseparably bound to an atomic claim.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Polarity {
    #[default]
    Affirmative,
    Negative,
    Uncertain,
}

impl Polarity {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Affirmative => "affirmative",
            Self::Negative => "negative",
            Self::Uncertain => "uncertain",
        }
    }

    pub fn from_label(s: &str) -> Option<Self> {
        match s.trim() {
            "" | "affirmative" => Some(Self::Affirmative),
            "negative" => Some(Self::Negative),
            "uncertain" => Some(Self::Uncertain),
            _ => None,
        }
    }
}

/// Five-tier monotonic epistemic delivery assurance hierarchy (`L0..L4`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AssuranceLevel {
    /// Offline heuristic or 1-byte=1-token upper bound (`IsExact() == false`).
    L0Estimated = 0,
    /// Prepared prompt tokenized with exact `.bvocab` / target model vocabulary.
    L1Tokenized = 1,
    /// HTTP 200 or count-only match (`prompt_n + cache_n`); caps at `UNVERIFIED_SENT` (`0` admitted facts).
    L2TimingsObserved = 2,
    /// In-engine consumer verified & HMAC-SHA256 signed post-template `final_accepted_token_ids`.
    L3Admitted = 3,
    /// Complete atomic fact span verified surviving verbatim in Turn `t`'s post-addition window under active epoch & revision.
    L4ContextPresent = 4,
}

impl AssuranceLevel {
    pub const fn as_u64(self) -> u64 {
        self as u64
    }

    pub const fn from_u64(v: u64) -> Option<Self> {
        match v {
            0 => Some(Self::L0Estimated),
            1 => Some(Self::L1Tokenized),
            2 => Some(Self::L2TimingsObserved),
            3 => Some(Self::L3Admitted),
            4 => Some(Self::L4ContextPresent),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::L0Estimated => "L0_ESTIMATED",
            Self::L1Tokenized => "L1_TOKENIZED",
            Self::L2TimingsObserved => "L2_TIMINGS_OBSERVED",
            Self::L3Admitted => "L3_ADMITTED",
            Self::L4ContextPresent => "L4_CONTEXT_PRESENT",
        }
    }
}

/// Incoming bi-temporal fact assertion or retraction event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactEvent {
    pub fact_id: String,
    pub op: OpKind,
    pub entity: String,
    pub attribute: String,
    pub value: String,
    pub canonical_decimal: String,
    pub unit: String,
    pub polarity: Polarity,
    pub exception: String,
    pub provenance_uri: String,
    pub provenance_rev: String,
    pub byte_span: [i64; 2],
    pub raw_source: String,
    pub source: String,
    pub authority_priority: i32,
    pub scope: String,
    pub permission_epoch: u64,
    pub depends_on_revs: Vec<String>,
    pub mandatory_exception_of_fact: String,
    pub scoped_summary_approved: bool,
    pub valid_from: i64,
    pub valid_to: i64,
    pub observed_at: i64,
    pub published_at: i64,
    pub expected_previous_rev: Option<String>,
}

impl Default for FactEvent {
    fn default() -> Self {
        Self {
            fact_id: String::new(),
            op: OpKind::Assert,
            entity: String::new(),
            attribute: String::new(),
            value: String::new(),
            canonical_decimal: String::new(),
            unit: String::new(),
            polarity: Polarity::Affirmative,
            exception: String::new(),
            provenance_uri: String::new(),
            provenance_rev: String::new(),
            byte_span: [0, 0],
            raw_source: String::new(),
            source: String::new(),
            authority_priority: 0,
            scope: String::from("default"),
            permission_epoch: 1,
            depends_on_revs: Vec::new(),
            mandatory_exception_of_fact: String::new(),
            scoped_summary_approved: false,
            valid_from: 0,
            valid_to: 100,
            observed_at: 0,
            published_at: 0,
            expected_previous_rev: None,
        }
    }
}

/// Immutable, digest-addressed committed fact revision (`rev_digest == scoped_bundle_digest`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactRevision {
    pub seq: u64,
    pub record_index: usize,
    pub event: FactEvent,
    pub raw_digest: String,
    pub canonical_fact_digest: String,
    pub scoped_bundle_digest: String,
}

impl FactRevision {
    #[inline]
    pub fn rev_digest(&self) -> &str {
        &self.scoped_bundle_digest
    }
}

/// Resolution status of a `(scope, entity, attribute)` slot at `AsOf(valid_at, known_seq)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotStatus {
    Active,
    Conflict,
    Retracted,
    Redacted,
}

/// Resolved bi-temporal slot outcome at `AsOf(valid_at, known_seq)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedSlot {
    pub scope: String,
    pub entity: String,
    pub attribute: String,
    pub status: SlotStatus,
    pub winners: Vec<FactRevision>,
}

/// Atomic fact group binding claim value inseparably to unit, polarity, exception, and provenance span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtomicFactGroup {
    pub fact_id: String,
    pub rev_digest: String,
    pub entity: String,
    pub attribute: String,
    pub value: String,
    pub unit: String,
    pub polarity: Polarity,
    pub exception: String,
    pub provenance_uri: String,
    pub provenance_rev: String,
    pub byte_span: [i64; 2],
    pub depends_on_revs: Vec<String>,
    pub mandatory_exception_of_fact: String,
    pub mandatory: bool,
}

impl AtomicFactGroup {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.fact_id.is_empty()
            || self.rev_digest.is_empty()
            || self.entity.is_empty()
            || self.attribute.is_empty()
        {
            return Err("atomic group requires non-empty fact_id, rev_digest, entity, and attribute");
        }
        if self.byte_span[0] < 0 || self.byte_span[1] < self.byte_span[0] {
            return Err("invalid byte_span bounds in AtomicFactGroup");
        }
        Ok(())
    }
}

/// Exact byte interval and covering token interval of an admitted `AtomicFactGroup` inside `final_prompt`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupSpan {
    pub fact_id: String,
    pub rev_digest: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub token_start: usize,
    pub token_end: usize,
    pub complete_atomic_group: bool,
}

/// Full-string tokenization output (`L0` heuristic/upper-bound or `L1` exact `.bvocab` BPE).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tokenization {
    pub tokenizer_id: String,
    pub exact_model_tokens: bool,
    pub strict_upper_bound: bool,
    pub ids: Vec<u32>,
    pub byte_spans: Vec<[usize; 2]>,
    pub complete_token_digest: String,
}

impl Tokenization {
    #[inline]
    pub fn count(&self) -> usize {
        self.ids.len()
    }
}

/// Pluggable full-string tokenizer contract (`L1` exact `.bvocab` vs `L0` offline estimator).
pub trait ExactOrEstimatedTokenizer {
    fn tokenizer_id(&self) -> &str;
    fn is_exact(&self) -> bool;
    fn is_strict_upper_bound(&self) -> bool {
        false
    }
    fn tokenize_full(&self, text: &str) -> Result<Tokenization, &'static str>;
    fn count_tokens_full(&self, text: &str) -> Result<usize, &'static str> {
        Ok(self.tokenize_full(text)?.count())
    }
}

/// Adaptive evidence serialization format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FormatKind {
    #[default]
    Adaptive,
    Prose,
    FactDsl,
    Tsv,
}

impl FormatKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Adaptive => "adaptive",
            Self::Prose => "prose",
            Self::FactDsl => "fact_dsl",
            Self::Tsv => "tsv",
        }
    }
}

/// Evidence and total-context token budget specification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BudgetSpec {
    pub max_added_tokens: usize,
    pub unlimited: bool,
    pub max_total_context: usize,
}

impl BudgetSpec {
    pub const fn tokens(max_added_tokens: usize) -> Self {
        Self {
            max_added_tokens,
            unlimited: false,
            max_total_context: 0,
        }
    }

    pub const fn full(max_total_context: usize) -> Self {
        Self {
            max_added_tokens: 0,
            unlimited: true,
            max_total_context,
        }
    }
}

/// Objective weights for `Closure(S) ⊆ S` subset optimization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelectionPolicy {
    pub alpha_redundancy: f64,
    pub beta_energy: f64,
    pub joules_per_token: f64,
    pub jaccard_sim_floor: f64,
    pub max_exact_search_size: usize,
}

impl Default for SelectionPolicy {
    fn default() -> Self {
        Self {
            alpha_redundancy: 1.0,
            beta_energy: 0.01,
            joules_per_token: 0.02,
            jaccard_sim_floor: 0.55,
            max_exact_search_size: 16,
        }
    }
}

/// Candidate atomic fact group with utility and edge-placement metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct EvidenceCandidate {
    pub group: AtomicFactGroup,
    pub utility: f64,
    pub valid_from: i64,
    pub critical_edge_anchor: bool,
}

/// Request parameters for full-string retokenized adaptive rendering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderRequest {
    pub system_prompt: String,
    pub user_query: String,
    pub format: FormatKind,
    pub budget: BudgetSpec,
    pub notice: String,
    pub always_include_notice: bool,
}

/// Output of full-string retokenized adaptive rendering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderResult {
    pub chosen_format: FormatKind,
    pub final_prompt: String,
    pub base_prompt_tokens: usize,
    pub total_tokens: usize,
    pub added_evidence_tokens: usize,
    pub notice_included: bool,
    pub tokenization: Tokenization,
    pub admitted_groups: Vec<AtomicFactGroup>,
    pub dropped_groups: Vec<AtomicFactGroup>,
    pub group_spans: Vec<GroupSpan>,
}

/// Immutable post-template, post-truncation Two-Phase Delivery commitment (`uketori:manifest:v1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FinalManifest {
    pub request_id: String,
    pub attempt: u64,
    pub snapshot_seq: u64,
    pub valid_at: i64,
    pub scope: String,
    pub permission_epoch: u64,
    pub context_epoch: u64,
    pub model_id: String,
    pub backend_revision: String,
    pub tokenizer_id: String,
    pub tokenizer_exact: bool,
    pub payload_sha256: String,
    pub payload_byte_len: usize,
    pub total_tokens: usize,
    pub complete_token_digest: String,
    pub group_spans: Vec<GroupSpan>,
    pub manifest_digest: String,
}

/// Downstream consumer delivery witness (`L2_TIMINGS_OBSERVED` or HMAC-signed `L3_ADMITTED`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConsumerAttestation {
    pub adapter_id: String,
    pub request_id: String,
    pub attempt: u64,
    pub assurance: AssuranceLevel,
    pub tokenizer_id: String,
    pub accepted_token_digest: String,
    pub accepted_token_count: usize,
    pub accepted_byte_len: usize,
    pub server_truncated: bool,
    pub permission_epoch: u64,
    pub context_epoch: u64,
    pub witness_digest: String,
}

/// Two-Phase Delivery receipt lifecycle state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReceiptState {
    Prepared,
    UnverifiedSent,
    Admitted,
    Invalidated,
}

impl ReceiptState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prepared => "PREPARED",
            Self::UnverifiedSent => "UNVERIFIED_SENT",
            Self::Admitted => "ADMITTED",
            Self::Invalidated => "INVALIDATED",
        }
    }
}

/// Verified atomic fact span inside an `L3_ADMITTED` receipt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmittedFact {
    pub fact_id: String,
    pub rev_digest: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub token_start: usize,
    pub token_end: usize,
}

/// Two-Phase Delivery receipt keyed by `(request_id, attempt)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeliveryReceipt {
    pub manifest: FinalManifest,
    pub state: ReceiptState,
    pub assurance: AssuranceLevel,
    pub adapter_id: String,
    pub admitted_facts: Vec<AdmittedFact>,
    pub duplicate_ack_count: usize,
    pub invalidation_reason: String,
}

/// Classification of why a previously admitted fact is not `L4_CONTEXT_PRESENT` on Turn `t`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ContextInvalidationReason {
    #[default]
    None,
    NotPreviouslyAdmitted,
    InsufficientAssurance,
    ContextShift,
    SlidingWindowEviction,
    HistorySummarization,
    SessionFork,
    ModelChange,
    TemplateChange,
    PermissionChange,
    FactRevisionOrRetraction,
    ContextRebuild,
}

impl ContextInvalidationReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "",
            Self::NotPreviouslyAdmitted => "not_previously_admitted",
            Self::InsufficientAssurance => "insufficient_receipt_assurance",
            Self::ContextShift => "context_shift",
            Self::SlidingWindowEviction => "sliding_window_eviction",
            Self::HistorySummarization => "history_summarization",
            Self::SessionFork => "session_fork",
            Self::ModelChange => "model_change",
            Self::TemplateChange => "template_change",
            Self::PermissionChange => "permission_change",
            Self::FactRevisionOrRetraction => "fact_revision_or_retraction",
            Self::ContextRebuild => "context_rebuild",
        }
    }
}

/// One retained historical turn inside a tracked `ConversationWindow`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetainedTurn {
    pub turn_number: usize,
    pub request_id: String,
    pub attempt: u64,
    pub payload: String,
    pub token_ids: Vec<u32>,
    pub template_digest: String,
    pub summarized: bool,
}

/// Outcome of verifying `L4_CONTEXT_PRESENT` survival on Turn `t`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextMembershipProof {
    pub fact_id: String,
    pub rev_digest: String,
    pub present: bool,
    pub assurance: AssuranceLevel,
    pub reason: ContextInvalidationReason,
    pub source_request_id: String,
    pub must_resupply_full: bool,
}

/// Output of `plan_babelea_turn_delta` gating `KvMonotonicSessionLedger` omission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BabeleaKvDeltaPlan {
    pub safely_omitted_l4_facts: Vec<(String, String)>,
    pub mandatory_resupply_groups: Vec<(AtomicFactGroup, ContextInvalidationReason)>,
    pub fresh_delta_groups: Vec<AtomicFactGroup>,
}
