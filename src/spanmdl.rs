//! **SpanMDL**: chunkless, tokenizerless span retrieval by description length.
//!
//! Records are indexed as raw characters. Nothing is chunked, stemmed, split
//! into words, or embedded, so English, Japanese, and source code share one
//! path. Retrieval runs in four steps:
//!
//! 1. **Price** the query with an online order-3 character model. Predictable
//!    text costs few bits, rare names cost many.
//! 2. **Copy** query ranges from records. A copy saves its bits and pays for a
//!    pointer, so only ranges with positive *compression gain* are evidence.
//! 3. **Select** copies greedily by the query bits still unexplained, which
//!    ranks complementary evidence above repeated evidence.
//! 4. **Pack** verbatim spans under an exact token budget, or **abstain** with
//!    an empty pack when the corpus does not explain the query.
//!
//! Records of one session are dialogue turns: a strong turn also offers its
//! neighbours, so a reply that shares no text with the question is reachable.
//! Dated records answer calendar questions, including relative ones.
//!
//! A copy needs at least two characters touching non-ASCII text or three ASCII
//! characters, so one-character and two-letter queries always abstain.
//!
//! ```
//! use babelea::spanmdl::{SpanIndex, SpanQuery, SpanRecord, Verdict};
//! use babelea::NaiveTokenizer;
//!
//! let index: SpanIndex = [
//!     SpanRecord::new("ops", "Deploys run on Friday. The staging port is 9317."),
//!     SpanRecord::new("ja", "本番環境は東京リージョンにあります。"),
//! ]
//! .into_iter()
//! .collect();
//!
//! let pack = index.search(&NaiveTokenizer, &SpanQuery::new("What is the staging port?", 6));
//! assert_eq!(pack.spans[0].text, "The staging port is 9317.");
//! assert!(pack.total_tokens() <= 6);
//!
//! let pack = index.search(&NaiveTokenizer, &SpanQuery::new("Who is Xylophonezebra?", 64));
//! assert_eq!(pack.coverage.verdict, Verdict::Abstain);
//! assert!(pack.is_empty());
//! ```

mod coverage;
mod extent;
mod mdl;
mod model;
mod pack;

use crate::fact::{Day, TokenId};
use crate::tokenizer::Tokenizer;
use model::{DayHit, DayIndex, Folded, SeedIndex, SurprisalModel};
use std::collections::HashMap;
use std::ops::Range;

/// One source text: a document, a file, or a dialogue turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanRecord {
    pub id: String,
    /// Origin such as a path or channel; sessions are scoped to it.
    pub source: String,
    /// Conversation this record is a turn of.
    pub session: Option<String>,
    /// Day the text was written, which anchors its relative dates.
    pub day: Option<Day>,
    pub text: String,
}

impl SpanRecord {
    pub fn new(id: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            source: String::new(),
            session: None,
            day: None,
            text: text.into(),
        }
    }

    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source = source.into();
        self
    }

    pub fn with_session(mut self, session: impl Into<String>) -> Self {
        self.session = Some(session.into());
        self
    }

    pub fn with_day(mut self, day: Day) -> Self {
        self.day = Some(day);
        self
    }
}

/// A query with its token budget and retrieval limits.
#[derive(Clone, Debug, PartialEq)]
pub struct SpanQuery {
    pub text: String,
    /// Hard upper bound on [`SpanPack::total_tokens`].
    pub budget_tokens: usize,
    /// Day that anchors relative dates in the query; `None` ignores them.
    pub as_of: Option<Day>,
    /// Maximum number of directly matched spans.
    pub max_spans: usize,
    /// Maximum tokens of one span.
    pub max_span_tokens: usize,
    /// Drops matches whose gain is below this share of the strongest one.
    pub min_relative_gain: f64,
    /// Offers the previous and next turn of strong dialogue matches.
    pub neighbor_turns: bool,
    /// Appends `[YYYY-MM-DD]` to packed lines with a relative date.
    pub ground_dates: bool,
}

impl SpanQuery {
    pub fn new(text: impl Into<String>, budget_tokens: usize) -> Self {
        Self {
            text: text.into(),
            budget_tokens,
            as_of: None,
            max_spans: 64,
            max_span_tokens: 256,
            min_relative_gain: 0.15,
            neighbor_turns: true,
            ground_dates: true,
        }
    }

    pub fn with_as_of(mut self, day: Day) -> Self {
        self.as_of = Some(day);
        self
    }
}

/// Size class of an extracted span, from narrowest to widest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Granularity {
    /// Cut to fit the budget inside a longer clause.
    Window,
    Clause,
    Sentence,
    Line,
    Paragraph,
    Record,
}

/// Why a span was packed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpanRole {
    /// Explains part of the query by a verbatim copy or a calendar match.
    Direct,
    /// Adjacent turn of a direct dialogue match.
    Neighbor,
}

/// A verbatim slice of one record.
#[derive(Clone, Debug, PartialEq)]
pub struct RetrievedSpan {
    /// Append position of the record in the index.
    pub record_index: usize,
    pub record_id: String,
    pub source: String,
    pub session: Option<String>,
    pub day: Option<Day>,
    /// Byte range of `text` in the record.
    pub bytes: Range<usize>,
    /// One-based line of the first byte.
    pub line: usize,
    pub granularity: Granularity,
    pub role: SpanRole,
    /// Query bits this span explained when it was selected.
    pub gain_bits: f64,
    /// Byte-exact source slice.
    pub text: String,
    /// `text` as packed, with relative dates grounded when enabled.
    pub rendered: String,
}

/// How well the corpus explains a query.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Verdict {
    /// Verbatim evidence explains the informative part of the query.
    Grounded,
    /// Evidence exists but leaves informative parts unexplained.
    Partial,
    /// No usable evidence; the pack is empty.
    Abstain,
}

/// Accounting behind a [`Verdict`], independent of the token budget.
#[derive(Clone, Debug, PartialEq)]
pub struct Coverage {
    pub verdict: Verdict,
    /// Attested share of the informative query words, in `0.0..=1.0`.
    pub confidence: f64,
    /// Description length of the query under the corpus model.
    pub total_bits: f64,
    /// Part of `total_bits` that verbatim copies account for.
    pub explained_bits: f64,
    /// Informative query words without evidence, verbatim from the query.
    pub missing: Vec<String>,
}

/// Budgeted retrieval result.
///
/// `tokens` joins the independently encoded spans with the tokenizer's
/// delimiter. Blocks are never re-tokenized, so the count is exact.
#[derive(Clone, Debug, PartialEq)]
pub struct SpanPack {
    /// Disjoint spans in append order, not rank order.
    pub spans: Vec<RetrievedSpan>,
    pub tokens: Vec<TokenId>,
    pub budget_tokens: usize,
    pub coverage: Coverage,
}

impl SpanPack {
    /// Returns the exact pack size, delimiters included.
    pub fn total_tokens(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }
}

#[derive(Clone, Debug)]
struct Entry {
    record: SpanRecord,
    folded: Folded,
    chars: usize,
    previous_turn: Option<usize>,
    next_turn: Option<usize>,
}

/// Append-only span index over raw text.
///
/// Append dialogue turns in conversation order: adjacency and pack order both
/// follow it. Results depend only on the records and their order.
#[derive(Clone, Debug, Default)]
pub struct SpanIndex {
    entries: Vec<Entry>,
    model: SurprisalModel,
    seeds: SeedIndex,
    days: DayIndex,
    /// Latest turn per `(source, session)`.
    latest_turn: HashMap<(String, String), usize>,
}

impl SpanIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn record(&self, index: usize) -> Option<&SpanRecord> {
        self.entries.get(index).map(|entry| &entry.record)
    }

    /// Appends one record and returns its position.
    pub fn push(&mut self, record: SpanRecord) -> usize {
        let position = self.entries.len();
        let folded = Folded::new(&record.text);
        self.model.learn(&folded.text);
        self.seeds.insert(position, &folded.text);

        if let Some(day) = record.day {
            let hit = DayHit {
                record: position,
                mention: None,
            };
            self.days.insert(day, hit);
        }
        for (range, day, _) in mdl::dated_ranges(&record.text, record.day) {
            let hit = DayHit {
                record: position,
                mention: Some(folded.fold_range(&range)),
            };
            self.days.insert(day, hit);
        }

        let previous_turn = record.session.as_ref().and_then(|session| {
            self.latest_turn
                .insert((record.source.clone(), session.clone()), position)
        });
        if let Some(previous) = previous_turn {
            self.entries[previous].next_turn = Some(position);
        }
        self.entries.push(Entry {
            chars: folded.text.chars().count(),
            record,
            folded,
            previous_turn,
            next_turn: None,
        });
        position
    }

    /// Retrieves the spans that best explain `query` within its token budget.
    ///
    /// Guarantees `total_tokens() <= budget_tokens` for any tokenizer, and an
    /// empty pack whenever the verdict is [`Verdict::Abstain`].
    pub fn search<T: Tokenizer + ?Sized>(&self, tokenizer: &T, query: &SpanQuery) -> SpanPack {
        let analysis = mdl::QueryAnalysis::new(self, &query.text, query.as_of);
        let candidates = mdl::candidates(self, &analysis);
        let selection = mdl::select(
            self,
            &analysis,
            &candidates,
            query.max_spans,
            query.min_relative_gain,
        );
        let coverage = coverage::evaluate(self, &query.text, &analysis, &candidates, &selection);
        let (spans, tokens) = if coverage.verdict == Verdict::Abstain {
            (Vec::new(), Vec::new())
        } else {
            pack::pack(self, tokenizer, query, &candidates, &selection)
        };
        SpanPack {
            spans,
            tokens,
            budget_tokens: query.budget_tokens,
            coverage,
        }
    }
}

impl Extend<SpanRecord> for SpanIndex {
    fn extend<I: IntoIterator<Item = SpanRecord>>(&mut self, records: I) {
        for record in records {
            self.push(record);
        }
    }
}

impl FromIterator<SpanRecord> for SpanIndex {
    fn from_iter<I: IntoIterator<Item = SpanRecord>>(records: I) -> Self {
        let mut index = Self::new();
        index.extend(records);
        index
    }
}
