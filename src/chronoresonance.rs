//! ChronoResonance: a deterministic causal-state compiler and temporal
//! resonance engine for multi-session dialogue memory.
//!
//! - **Causal state**: first-person English and Japanese statements become
//!   [`StateFact`]s. Single-valued states that change across sessions form
//!   [`StateUpdate`] chains, so a newer value supersedes an older one without
//!   erasing its history.
//! - **Temporal resonance**: turns are ranked by rare shared terms, EN/JA
//!   concept links, causal-chain and exchange neighbors, and recency decay.
//! - **Exact budgets**: [`ChronoResonance::compile`] measures the rendered
//!   context with the caller's [`Tokenizer`] and never exceeds the budget.
//!
//! The engine makes no model calls, reads no clock, and yields identical
//! output for identical input. Extraction is rule-based: statements outside
//! its patterns are still retrievable as evidence but form no state.
//!
//! ```
//! use babelea::chronoresonance::{ChronoResonance, PackOptions, Turn};
//! use babelea::normalize::parse_iso_day;
//! use babelea::NaiveTokenizer;
//!
//! let mut memory = ChronoResonance::new();
//! for (id, session, text, date) in [
//!     ("t1", "s1", "I live in Austin.", "2024-01-05"),
//!     ("t2", "s2", "I moved to Portland.", "2024-03-09"),
//! ] {
//!     let day = parse_iso_day(date).unwrap();
//!     memory.push(Turn::new(id, session, "Alice", text).dated(day));
//! }
//!
//! let pack = memory.compile("Where does Alice live now?", &NaiveTokenizer, &PackOptions::new(200));
//! assert!(pack.text.contains("Austin (5 January 2024) ==> Portland (9 March 2024)"));
//! assert!(pack.total_tokens <= 200);
//! ```

mod date;
mod extract;
mod ledger;
mod pack;
mod resonance;

use std::collections::BTreeMap;

pub use date::{CalendarDate, DatePrecision};
pub use extract::Slot;
pub use ledger::{StateFact, StateUpdate, StateVersion};

use crate::fact::Day;
use crate::tokenizer::Tokenizer;
use extract::single_line;
use resonance::{Features, Query};

/// One utterance of a conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Turn {
    /// Caller-defined identifier, returned with packed evidence.
    pub id: String,
    /// Turns sharing this value belong to one session.
    pub session_id: String,
    /// Who spoke; first-person statements resolve to this name.
    pub speaker: String,
    /// Utterance text.
    pub text: String,
    /// Day of the utterance, in days since 1970-01-01.
    pub date: Option<Day>,
}

impl Turn {
    /// Creates an undated turn.
    pub fn new(
        id: impl Into<String>,
        session_id: impl Into<String>,
        speaker: impl Into<String>,
        text: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            session_id: session_id.into(),
            speaker: speaker.into(),
            text: text.into(),
            date: None,
        }
    }

    /// Sets the utterance day; see [`crate::normalize::parse_iso_day`].
    #[must_use]
    pub fn dated(mut self, day: Day) -> Self {
        self.date = Some(day);
        self
    }
}

/// Controls temporal ranking.
#[derive(Clone, Debug, PartialEq)]
pub struct RankOptions {
    /// Ignore everything said after this day and measure recency from it.
    /// Defaults to the latest dated turn.
    pub as_of: Option<Day>,
    /// Age in days at which the recency bonus halves; at least 1.
    pub half_life_days: u32,
    /// Share of a score subject to recency decay, from 0 to 1.
    /// Queries about the present raise it; queries about the past or a
    /// specific date disable it.
    pub recency_weight: f64,
}

impl Default for RankOptions {
    fn default() -> Self {
        Self {
            as_of: None,
            half_life_days: 90,
            recency_weight: 0.35,
        }
    }
}

/// Controls context packing.
#[derive(Clone, Debug, PartialEq)]
pub struct PackOptions {
    /// Hard upper bound on the tokens of the packed text.
    pub budget_tokens: usize,
    /// Maximum number of state-update lines.
    pub max_state_lines: usize,
    /// Maximum tokens of the state-update card, header included.
    pub max_state_tokens: usize,
    /// Ranking controls.
    pub rank: RankOptions,
}

impl PackOptions {
    /// Uses at most two state lines in 90 tokens and default ranking.
    pub fn new(budget_tokens: usize) -> Self {
        Self {
            budget_tokens,
            max_state_lines: 2,
            max_state_tokens: 90,
            rank: RankOptions::default(),
        }
    }
}

/// A ranked turn.
#[derive(Clone, Debug, PartialEq)]
pub struct Resonance<'a> {
    /// Source turn.
    pub turn: &'a Turn,
    /// Index of the turn in ingestion order.
    pub index: usize,
    /// Final ranking score.
    pub score: f64,
    /// Evidence strength before supersession and recency adjustments.
    pub relevance: f64,
    /// Recency multiplier in `0.0..=1.0`.
    pub temporal: f64,
}

/// A budgeted context block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextPack {
    /// Rendered state updates followed by evidence in chronological order.
    pub text: String,
    /// Exact token count of `text`; never above the requested budget.
    pub total_tokens: usize,
    /// State-update lines included in `text`.
    pub state_lines: Vec<String>,
    /// Identifiers of the evidence turns, in rendered order.
    pub turn_ids: Vec<String>,
}

#[derive(Clone, Debug)]
struct IndexedTurn {
    speaker: String,
    order: Option<Day>,
    features: Features,
    slots: u16,
    dates: Vec<CalendarDate>,
    line: String,
    previous: Option<usize>,
    next: Option<usize>,
}

#[derive(Clone, Debug, Default)]
struct Session {
    index: usize,
    date: Option<Day>,
    last: Option<usize>,
}

/// Incrementally indexed conversation memory.
#[derive(Clone, Debug, Default)]
pub struct ChronoResonance {
    turns: Vec<Turn>,
    indexed: Vec<IndexedTurn>,
    facts: Vec<StateFact>,
    sessions: BTreeMap<String, Session>,
    latest: Option<Day>,
}

fn japanese_text(text: &str) -> bool {
    use crate::text_norm::{is_hiragana, is_kanji, is_katakana};
    text.chars()
        .any(|c| is_hiragana(c) || is_katakana(c) || is_kanji(c))
}

/// Renders one evidence line with resolved relative dates appended inline.
fn evidence_line(speaker: &str, text: &str, day: Option<Day>) -> String {
    let japanese = japanese_text(text);
    let mut line = String::new();
    if let Some(day) = day {
        let date = CalendarDate::on(day);
        let date = if japanese {
            date.japanese()
        } else {
            date.to_string()
        };
        line.push_str(&format!("[{date}] "));
    }
    line.push_str(speaker);
    line.push_str(": ");
    let mut copied = 0;
    for mention in date::mentions(text, day).iter().filter(|m| m.relative) {
        line.push_str(&text[copied..mention.end]);
        if japanese {
            line.push_str(&format!("（{}）", mention.date.japanese()));
        } else {
            line.push_str(&format!(" [{}]", mention.date));
        }
        copied = mention.end;
    }
    line.push_str(&text[copied..]);
    line
}

impl ChronoResonance {
    /// Creates an empty memory.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of indexed turns.
    pub fn len(&self) -> usize {
        self.turns.len()
    }

    /// Reports whether no turn has been indexed.
    pub fn is_empty(&self) -> bool {
        self.turns.is_empty()
    }

    /// Appends a turn and returns its index.
    ///
    /// Append order is causal order for turns without a date. Dates outside
    /// years 1 through 9999 are treated as unknown, and an undated turn takes
    /// the last known date of its session.
    pub fn push(&mut self, turn: Turn) -> usize {
        let index = self.turns.len();
        let next_session = self.sessions.len();
        let session = self
            .sessions
            .entry(turn.session_id.clone())
            .or_insert_with(|| Session {
                index: next_session,
                ..Session::default()
            });
        let stated = turn.date.filter(|&day| date::in_supported_range(day));
        let day = stated.or(session.date);
        session.date = day;
        let previous = session.last.replace(index);
        let session = session.index;
        let order = day.or(self.latest);
        self.latest = self.latest.max(day);

        let speaker = single_line(&turn.speaker);
        let text = single_line(&turn.text);
        let mut slots = 0;
        for fact in extract::extract(&turn.text, day) {
            slots |= fact.slot.mask();
            self.facts.push(StateFact {
                speaker: speaker.clone(),
                slot: fact.slot,
                value: fact.value,
                turn: index,
                session,
                recorded: day,
                event: fact.event,
                historical: fact.historical,
                order,
            });
        }
        if let Some(previous) = previous {
            self.indexed[previous].next = Some(index);
        }
        self.indexed.push(IndexedTurn {
            line: evidence_line(&speaker, &text, day),
            features: resonance::features(&text),
            dates: date::mentions(&text, day).iter().map(|m| m.date).collect(),
            speaker,
            order,
            slots,
            previous,
            next: None,
        });
        self.turns.push(turn);
        index
    }

    /// Returns every extracted state fact in ingestion order.
    pub fn facts(&self) -> &[StateFact] {
        &self.facts
    }

    /// Returns cross-session update chains visible at `as_of`.
    pub fn state_updates(&self, as_of: Option<Day>) -> Vec<StateUpdate> {
        ledger::compile(&self.facts, as_of)
    }

    // Out-of-range days must not reach relative-date arithmetic.
    fn reference_day(&self, options: &RankOptions) -> Option<Day> {
        options
            .as_of
            .filter(|&day| date::in_supported_range(day))
            .or(self.latest)
    }

    fn resonate(
        &self,
        query: &Query,
        updates: &[StateUpdate],
        options: &RankOptions,
    ) -> Vec<resonance::Score> {
        let reference = self.reference_day(options);
        resonance::score(&self.indexed, updates, query, reference, options)
    }

    fn query(&self, text: &str, options: &RankOptions) -> Query {
        Query::new(text, self.reference_day(options))
    }

    /// Ranks relevant turns, best first.
    ///
    /// A blank query matches nothing, as does a query sharing no term,
    /// concept, state slot, or date with any turn.
    pub fn rank(&self, query: &str, options: &RankOptions) -> Vec<Resonance<'_>> {
        if query.trim().is_empty() {
            return Vec::new();
        }
        let updates = self.state_updates(options.as_of);
        self.resonate(&self.query(query, options), &updates, options)
            .into_iter()
            .map(|s| Resonance {
                turn: &self.turns[s.turn],
                index: s.turn,
                score: s.score,
                relevance: s.relevance,
                temporal: s.temporal,
            })
            .collect()
    }

    /// Packs relevant state updates and evidence within the token budget.
    ///
    /// Counts come from [`Tokenizer::encode_text`] over the complete text, so
    /// they are exact for that tokenizer. Turns that do not fit are skipped
    /// whole, never truncated.
    pub fn compile<T: Tokenizer + ?Sized>(
        &self,
        query: &str,
        tokenizer: &T,
        options: &PackOptions,
    ) -> ContextPack {
        if query.trim().is_empty() || options.budget_tokens == 0 {
            return ContextPack {
                text: String::new(),
                total_tokens: 0,
                state_lines: Vec::new(),
                turn_ids: Vec::new(),
            };
        }
        let parsed = self.query(query, &options.rank);
        let updates = self.state_updates(options.rank.as_of);
        let scores = self.resonate(&parsed, &updates, &options.rank);
        let lines = resonance::relevant_updates(&updates, &parsed)
            .into_iter()
            .map(StateUpdate::line);
        let packed = pack::pack(
            &self.indexed,
            &scores,
            lines,
            tokenizer,
            options.budget_tokens,
            options.max_state_lines,
            options.max_state_tokens,
        );
        ContextPack {
            turn_ids: packed
                .selected
                .iter()
                .map(|&p| self.turns[scores[p].turn].id.clone())
                .collect(),
            text: packed.text,
            total_tokens: packed.total_tokens,
            state_lines: packed.state_lines,
        }
    }
}

impl Extend<Turn> for ChronoResonance {
    fn extend<I: IntoIterator<Item = Turn>>(&mut self, turns: I) {
        for turn in turns {
            self.push(turn);
        }
    }
}
