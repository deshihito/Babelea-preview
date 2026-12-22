//! Cross-session supersession chains over extracted state facts.

use std::collections::BTreeMap;

use super::date::CalendarDate;
use super::extract::{single_line, Slot};
use crate::fact::Day;
use crate::text_norm::{is_hiragana, is_kanji, is_katakana};

/// Most recent versions rendered in one state-update line.
const MAX_RENDERED_VERSIONS: usize = 4;
/// Longest speaker name rendered in a state-update line, in characters.
const MAX_SPEAKER_CHARS: usize = 64;

/// One state statement anchored to its source turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateFact {
    /// Speaker the statement is about.
    pub speaker: String,
    /// Kind of state.
    pub slot: Slot,
    /// Verbatim value, on a single line.
    pub value: String,
    /// Index of the source turn in ingestion order.
    pub turn: usize,
    /// Index of the source session in first-seen order.
    pub session: usize,
    /// When the statement was made, if known.
    pub recorded: Option<Day>,
    /// Date mentioned in the statement itself, if any.
    pub event: Option<CalendarDate>,
    /// Whether the statement describes a past state.
    pub historical: bool,
    // Causal position: statement day, carried forward over undated turns.
    pub(super) order: Option<Day>,
}

/// One value in a supersession chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateVersion {
    /// Value held in this version.
    pub value: String,
    /// Mentioned date, or else the statement date.
    pub date: Option<CalendarDate>,
    /// Index of the source turn.
    pub turn: usize,
}

/// A single-valued state that changed across sessions, oldest first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateUpdate {
    /// Speaker the state belongs to.
    pub speaker: String,
    /// Kind of state.
    pub slot: Slot,
    /// At least two versions; the last one is current.
    pub versions: Vec<StateVersion>,
}

fn japanese(text: &str) -> bool {
    text.chars()
        .any(|c| is_kanji(c) || is_hiragana(c) || is_katakana(c))
}

impl StateUpdate {
    /// Returns the version that currently holds.
    pub fn current(&self) -> Option<&StateVersion> {
        self.versions.last()
    }

    /// Returns the versions that have been replaced.
    pub fn superseded(&self) -> &[StateVersion] {
        &self.versions[..self.versions.len().saturating_sub(1)]
    }

    /// Renders one line, keeping only the most recent versions.
    ///
    /// Dates follow the script of the value they annotate.
    pub fn line(&self) -> String {
        let speaker: String = single_line(&self.speaker)
            .chars()
            .take(MAX_SPEAKER_CHARS)
            .collect();
        let mut line = format!("{speaker} {} UPDATED ", self.slot.name());
        let skip = self.versions.len().saturating_sub(MAX_RENDERED_VERSIONS);
        for (index, version) in self.versions.iter().skip(skip).enumerate() {
            if index != 0 {
                line.push_str(" ==> ");
            }
            line.push_str(&version.value);
            if let Some(date) = version.date {
                if japanese(&version.value) {
                    line.push_str(&format!("（{}）", date.japanese()));
                } else {
                    line.push_str(&format!(" ({date})"));
                }
            }
        }
        line
    }
}

/// Compiles update chains from facts visible at `as_of`.
///
/// Each session contributes its final state, so changes within one session are
/// never reported. A past-tense statement can precede but never replace a
/// current one.
pub(super) fn compile(facts: &[StateFact], as_of: Option<Day>) -> Vec<StateUpdate> {
    let mut groups: BTreeMap<(String, Slot), Vec<&StateFact>> = BTreeMap::new();
    for fact in facts {
        let future = matches!((as_of, fact.order), (Some(limit), Some(day)) if day > limit);
        if fact.slot.is_single_valued() && !future {
            groups
                .entry((fact.speaker.to_lowercase(), fact.slot))
                .or_default()
                .push(fact);
        }
    }

    let mut updates = Vec::new();
    for ((_, slot), mut entries) in groups {
        entries.sort_by_key(|f| (f.order, f.turn));
        let mut finals: BTreeMap<usize, &StateFact> = BTreeMap::new();
        for fact in entries {
            match finals.get(&fact.session) {
                Some(previous) if fact.historical && !previous.historical => {}
                _ => {
                    finals.insert(fact.session, fact);
                }
            }
        }
        let mut states: Vec<&StateFact> = finals.into_values().collect();
        states.sort_by_key(|f| (f.order, f.turn));

        let mut chain: Vec<&StateFact> = Vec::new();
        for fact in states {
            if fact.historical && chain.iter().any(|f| !f.historical) {
                continue;
            }
            match chain.last_mut() {
                Some(last) if last.value.to_lowercase() == fact.value.to_lowercase() => {
                    // Restating a past value as current confirms it.
                    if last.historical && !fact.historical {
                        *last = fact;
                    }
                }
                _ => chain.push(fact),
            }
        }
        if chain.len() < 2 {
            continue;
        }
        updates.push(StateUpdate {
            speaker: chain[chain.len() - 1].speaker.clone(),
            slot,
            versions: chain
                .iter()
                .map(|f| StateVersion {
                    value: f.value.clone(),
                    date: f.event.or_else(|| f.recorded.map(CalendarDate::on)),
                    turn: f.turn,
                })
                .collect(),
        });
    }
    updates
}
