//! Description-length scoring of verbatim copies and residual-bit selection.
//!
//! A query range copied from a record saves its surprisal and pays for a
//! pointer into that record. Only copies with a positive balance are evidence.

use super::model::{atoms, holds_stem, seed_grams, Atom, AtomKind, Folded};
use super::{extent, Entry, Granularity, SpanIndex};
use crate::fact::Day;
use crate::resolve::find_dates;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;

const MAX_QUERY_SEEDS: usize = 48;
const MAX_CANDIDATES: usize = 512;
const MAX_WINDOWS_PER_RECORD: usize = 4;
/// Copies further apart than this do not corroborate each other.
const WINDOW_BYTES: usize = 2048;
/// Residual share that survives a whole-atom copy.
const RETENTION: f64 = 0.18;
/// Residual share that survives a copy that fragments an atom.
const FRAGMENT_RETENTION: f64 = 0.68;
const FRAGMENT_SCALE: f64 = (1.0 - FRAGMENT_RETENTION) / (1.0 - RETENTION);
/// Pointer discount for two copies joined only by separators.
const JOIN_DISCOUNT: f64 = 0.62;
/// Share of a turn's gain credited to turns one and two steps away.
const NEIGHBORHOOD: [f64; 2] = [0.30, 0.16];
/// Score share that a fully repeated sentence keeps.
const REPEAT_SHARE: f64 = 0.25;
const MIN_SCORE_BITS: f64 = 0.15;

pub(super) struct QueryAnalysis {
    pub(super) folded: Folded,
    pub(super) atoms: Vec<Atom>,
    /// Prefix sums of per-byte surprisal, one longer than the folded text.
    prefix_bits: Vec<f64>,
    /// Folded ranges of resolved dates, flagged when the wording is relative.
    dates: Vec<(Range<usize>, Day, bool)>,
}

impl QueryAnalysis {
    pub(super) fn new(index: &SpanIndex, query: &str, as_of: Option<Day>) -> Self {
        let folded = Folded::new(query);
        let mut prefix_bits = Vec::with_capacity(folded.text.len() + 1);
        prefix_bits.push(0.0);
        let mut total = 0.0;
        for (c, bits) in folded.text.chars().zip(index.model.char_bits(&folded.text)) {
            let width = c.len_utf8();
            for _ in 0..width {
                total += bits / width as f64;
                prefix_bits.push(total);
            }
        }
        let dates = dated_ranges(query, as_of)
            .into_iter()
            .map(|(range, day, relative)| (folded.fold_range(&range), day, relative))
            .collect();
        Self {
            atoms: atoms(&folded.text),
            folded,
            prefix_bits,
            dates,
        }
    }

    pub(super) fn bits(&self, range: &Range<usize>) -> f64 {
        self.prefix_bits[range.end] - self.prefix_bits[range.start]
    }

    /// Checks whether `range` lies inside a date that resolved to a calendar day.
    pub(super) fn is_date(&self, range: &Range<usize>) -> bool {
        self.dates
            .iter()
            .any(|(date, _, _)| date.start <= range.start && range.end <= date.end)
    }

    fn byte_bits(&self) -> Vec<f64> {
        self.prefix_bits.windows(2).map(|w| w[1] - w[0]).collect()
    }
}

/// Finds dates in `text`; relative wording counts only when `as_of` anchors it.
pub(super) fn dated_ranges(text: &str, as_of: Option<Day>) -> Vec<(Range<usize>, Day, bool)> {
    let base = as_of.unwrap_or(0);
    // Only relative expressions move with the base day.
    let shifted = find_dates(text, base + 400);
    find_dates(text, base)
        .into_iter()
        .map(|found| {
            let absolute = shifted
                .iter()
                .any(|other| other.start == found.start && other.day == found.day);
            (found.start..found.end, found.day, !absolute)
        })
        .filter(|&(_, _, relative)| as_of.is_some() || !relative)
        .collect()
}

/// One query range explained by one record range.
#[derive(Clone, Debug)]
pub(super) struct CopyMatch {
    pub(super) query: Range<usize>,
    pub(super) record: Range<usize>,
    copy_bits: f64,
    /// Bits saved after paying for the pointer.
    pub(super) gain: f64,
    capacity: f64,
    whole: bool,
    /// Calendar match; `record` is empty when only the record's day matched.
    pub(super) dated: bool,
}

impl CopyMatch {
    fn price(
        analysis: &QueryAnalysis,
        (query, record): (Range<usize>, Range<usize>),
        copy_bits: f64,
        capacity: f64,
        whole: bool,
    ) -> Option<Self> {
        let saved = analysis.bits(&query) - copy_bits;
        if saved <= 0.0 {
            return None;
        }
        let mut gain = saved.min(capacity);
        if whole && capacity.is_finite() {
            // Rare whole atoms stay discriminative even when they are short.
            let information = capacity / CAPACITY_SCALE + 1.0;
            if information >= 3.5 {
                gain = gain.max((2.8 * (information - 2.0)).min(capacity));
            }
        }
        if !whole {
            gain *= FRAGMENT_SCALE;
        }
        (gain > 0.0).then_some(Self {
            query,
            record,
            copy_bits,
            gain,
            capacity,
            whole,
            dated: false,
        })
    }

    fn retention(&self) -> f64 {
        if self.whole {
            RETENTION
        } else {
            FRAGMENT_RETENTION
        }
    }

    /// Residual of one query byte after this copy explains it.
    fn explain(&self, residual: f64) -> f64 {
        let keep = self.retention();
        let pointer = self.copy_bits / self.query.len() as f64;
        residual.min(keep * residual + (1.0 - keep) * pointer)
    }
}

/// Evidence found in one local window of one record.
#[derive(Clone, Debug)]
pub(super) struct Candidate {
    pub(super) record: usize,
    pub(super) matches: Vec<CopyMatch>,
    pub(super) gain: f64,
    /// Gain credited from nearby turns of the same session.
    nearby: f64,
}

impl Candidate {
    /// Returns the folded range of the strongest textual copy.
    pub(super) fn focus(&self) -> Range<usize> {
        self.matches
            .iter()
            .filter(|m| !m.record.is_empty())
            .fold(None::<&CopyMatch>, |best, m| match best {
                Some(b) if b.gain >= m.gain => Some(b),
                _ => Some(m),
            })
            .map_or(0..0, |m| m.record.clone())
    }

    /// Checks that the evidence window states `atom`, profitably copied or not.
    pub(super) fn attests(&self, index: &SpanIndex, analysis: &QueryAnalysis, atom: &Atom) -> bool {
        // Dates and joined identifiers match without sharing the exact text.
        let copied = |m: &CopyMatch| {
            m.query.start <= atom.range.start
                && atom.range.end <= m.query.end
                && (m.dated || m.record.len() != m.query.len())
        };
        if self.matches.iter().any(copied) {
            return true;
        }
        let text = &index.entries[self.record].folded.text;
        let window = local_window(text, &self.focus());
        atom.occurs_in(&analysis.folded.text, &text[window])
    }

    /// Returns the folded range that covers every textual copy.
    pub(super) fn cover(&self) -> Range<usize> {
        self.matches
            .iter()
            .filter(|m| !m.record.is_empty())
            .map(|m| m.record.clone())
            .reduce(|a, b| a.start.min(b.start)..a.end.max(b.end))
            .unwrap_or(0..0)
    }
}

/// Returns the `WINDOW_BYTES` neighbourhood of `focus` on char boundaries.
fn local_window(text: &str, focus: &Range<usize>) -> Range<usize> {
    let mut start = focus.start.saturating_sub(WINDOW_BYTES / 2);
    let mut end = (focus.end + WINDOW_BYTES / 2).min(text.len());
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    while !text.is_char_boundary(end) {
        end += 1;
    }
    start..end
}

/// Corpus size from which relative document frequencies are meaningful.
const RARITY_FLOOR: usize = 48;
const CAPACITY_FLOOR: usize = 16;
const CAPACITY_SCALE: f64 = 2.5;

fn rarity_bits(df: usize, records: usize) -> f64 {
    if records < RARITY_FLOOR {
        (1.0 + df as f64).log2()
    } else {
        (1.0 + RARITY_FLOOR as f64 * df as f64 / records as f64).log2()
    }
}

/// Caps a copy at the information it carries about which record to select.
///
/// Surprisal alone would credit a speaker name found in half of all turns.
fn selection_capacity(df: usize, records: usize) -> f64 {
    if records < CAPACITY_FLOOR {
        return f64::INFINITY;
    }
    let information = -(df as f64 / records as f64).log2();
    CAPACITY_SCALE * (information - 1.0).max(0.0)
}

fn select_seeds(index: &SpanIndex, analysis: &QueryAnalysis) -> Vec<(u64, Range<usize>)> {
    let mut seeds: Vec<(f64, u64, Range<usize>)> = seed_grams(&analysis.folded.text)
        .into_iter()
        .filter(|(key, _)| index.seeds.get(*key).is_some())
        .map(|(key, range)| {
            let density = analysis.bits(&range) / range.len() as f64;
            let at_atom_edge = analysis.atoms.iter().any(|atom| {
                atom.chars >= 3 && (atom.range.start == range.start || atom.range.end == range.end)
            });
            (density + if at_atom_edge { 100.0 } else { 0.0 }, key, range)
        })
        .collect();
    seeds.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.2.start.cmp(&b.2.start)));

    // Relative dates are matched by calendar day, never by their wording.
    let mut covered = vec![false; analysis.folded.text.len()];
    for (range, _, _) in analysis.dates.iter().filter(|date| date.2) {
        covered[range.clone()].fill(true);
    }
    let mut selected = Vec::new();
    for (_, key, range) in seeds {
        if selected.len() == MAX_QUERY_SEEDS {
            break;
        }
        if covered[range.clone()].iter().all(|&done| done) {
            continue;
        }
        covered[range.clone()].fill(true);
        selected.push((key, range));
    }
    selected
}

/// Extends an aligned seed to the longest common substring around it.
fn extend(
    query: &str,
    record: &str,
    seed: &Range<usize>,
    at: usize,
) -> Option<(Range<usize>, Range<usize>)> {
    let (q, r) = (query.as_bytes(), record.as_bytes());
    if q.get(seed.clone()) != r.get(at..at + seed.len()) {
        return None;
    }
    let mut left = q[..seed.start]
        .iter()
        .rev()
        .zip(r[..at].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    while !query.is_char_boundary(seed.start - left) {
        left -= 1;
    }
    let mut right = q[seed.end..]
        .iter()
        .zip(&r[at + seed.len()..])
        .take_while(|(a, b)| a == b)
        .count();
    while !query.is_char_boundary(seed.end + right) {
        right -= 1;
    }
    let (mut start, mut end) = (seed.start - left, seed.end + right);
    let shift = |q: usize| at + q - seed.start;

    // One- and two-letter word fragments at the edges are coincidences.
    let letter = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric());
    let run = |chars: &mut dyn Iterator<Item = char>| {
        chars.take_while(|c| c.is_ascii_alphanumeric()).count()
    };
    if letter(extent::char_before(query, start))
        || letter(extent::char_before(record, shift(start)))
    {
        let fragment = run(&mut query[start..end].chars());
        start += if fragment < 3 { fragment } else { 0 };
    }
    if letter(extent::char_after(query, end)) || letter(extent::char_after(record, shift(end))) {
        let fragment = run(&mut query[start..end].chars().rev());
        end -= if fragment < 3 { fragment } else { 0 };
    }
    let range = extent::trim(query, start..end);
    (!range.is_empty()).then(|| (range.clone(), shift(range.start)..shift(range.end)))
}

/// Checks that a copy carries at least one unfragmented atom.
fn is_whole(
    analysis: &QueryAnalysis,
    record: &str,
    query: &Range<usize>,
    copied: &Range<usize>,
) -> bool {
    let unsegmented = analysis.folded.text[query.clone()]
        .chars()
        .filter(|c| c.is_alphanumeric() && !c.is_ascii())
        .take(4)
        .count();
    unsegmented == 4
        || analysis.atoms.iter().any(|atom| {
            if atom.range.start < query.start || atom.range.end > query.end {
                return false;
            }
            let start = copied.start + (atom.range.start - query.start);
            atom.is_complete()
                && (atom.kind != AtomKind::Word
                    || holds_stem(record, &(start..start + atom.range.len())))
        })
}

/// Finds the records of every occurrence of `needle`, walking its rarest seed.
fn find_all<'a>(index: &'a SpanIndex, needle: &'a str) -> impl Iterator<Item = u32> + 'a {
    seed_grams(needle)
        .into_iter()
        .map(|(key, range)| (index.seeds.get(key), range.start))
        // An unindexed seed sorts first, which proves the needle absent.
        .min_by_key(|(postings, _)| postings.map_or(0, |p| p.hits.len()))
        .and_then(|(postings, offset)| Some((postings?, offset)))
        .into_iter()
        .flat_map(|(postings, offset)| postings.hits.iter().map(move |hit| (hit, offset)))
        .filter(move |&(&(record, at), offset)| {
            let text = index.entries[record as usize].folded.text.as_bytes();
            (at as usize)
                .checked_sub(offset)
                .is_some_and(|start| text[start..].starts_with(needle.as_bytes()))
        })
        .map(|(&(record, _), _)| record)
}

pub(super) fn occurrences(index: &SpanIndex, needle: &str) -> usize {
    find_all(index, needle).count()
}

fn document_frequency(index: &SpanIndex, needle: &str) -> usize {
    let mut last = None;
    find_all(index, needle)
        .filter(|&record| last.replace(record) != Some(record))
        .count()
}

/// Collects every profitable copy, keyed by record.
fn copies_by_record(
    index: &SpanIndex,
    analysis: &QueryAnalysis,
) -> BTreeMap<usize, Vec<CopyMatch>> {
    let records = index.entries.len();
    let seeds = select_seeds(index, analysis);
    let common = |key: u64| {
        let df = index.seeds.get(key).map_or(0, |p| p.records);
        df as f64 > 0.35 * records as f64
    };
    // Large corpora reach every useful record through a selective seed.
    let skip_common = records >= 500 && seeds.iter().any(|&(key, _)| !common(key));

    let mut hits: Vec<(usize, usize, i64, usize)> = Vec::new();
    for (slot, (key, range)) in seeds.iter().enumerate() {
        if skip_common && common(*key) {
            continue;
        }
        if let Some(postings) = index.seeds.get(*key) {
            hits.extend(postings.hits.iter().map(|&(record, at)| {
                let diagonal = i64::from(at) - range.start as i64;
                (record as usize, range.start, diagonal, slot)
            }));
        }
    }
    hits.sort_unstable();

    let query = &analysis.folded.text;
    let mut frequencies: HashMap<Range<usize>, usize> = HashMap::new();
    let mut out: BTreeMap<usize, Vec<CopyMatch>> = BTreeMap::new();
    // End of the last copy per diagonal, so seeds inside it are not re-extended.
    let mut explored: HashMap<i64, usize> = HashMap::new();
    let mut current = None;
    for (record, _, diagonal, slot) in hits {
        if current != Some(record) {
            explored.clear();
            current = Some(record);
        }
        let seed = &seeds[slot].1;
        if explored.get(&diagonal).is_some_and(|&end| seed.end <= end) {
            continue;
        }
        let entry = &index.entries[record];
        let text = &entry.folded.text;
        let at = (seed.start as i64 + diagonal) as usize;
        let Some((copied, source)) = extend(query, text, seed, at) else {
            continue;
        };
        explored.insert(diagonal, copied.end.max(seed.end));
        let df = *frequencies
            .entry(copied.clone())
            .or_insert_with(|| document_frequency(index, &query[copied.clone()]))
            .max(&mut 1);
        let window = entry.chars.clamp(2, WINDOW_BYTES) as f64;
        let copy_bits = 1.35 * window.log2() + rarity_bits(df, records);
        let whole = is_whole(analysis, text, &copied, &source);
        let capacity = selection_capacity(df, records);
        let priced = CopyMatch::price(analysis, (copied, source), copy_bits, capacity, whole);
        out.entry(record).or_default().extend(priced);
    }

    for (range, day, _) in &analysis.dates {
        let hits = index.days.get(*day);
        let df = hits
            .iter()
            .map(|hit| hit.record)
            .collect::<HashSet<_>>()
            .len();
        for hit in hits {
            let source = hit.mention.clone().unwrap_or(0..0);
            let priced = CopyMatch::price(
                analysis,
                (range.clone(), source),
                rarity_bits(df, records),
                selection_capacity(df, records),
                true,
            );
            out.entry(hit.record)
                .or_default()
                .extend(priced.map(|m| CopyMatch { dated: true, ..m }));
        }
    }
    out
}

/// Splits off the densest local window of `matches`, sorted by record offset.
fn take_best_window(matches: &mut Vec<CopyMatch>) -> Vec<CopyMatch> {
    let mut counts: HashMap<Range<usize>, usize> = HashMap::new();
    let (mut left, mut gain) = (0, 0.0);
    let mut best = (f64::NEG_INFINITY, 0..0);
    for right in 0..matches.len() {
        let seen = counts.entry(matches[right].query.clone()).or_insert(0);
        *seen += 1;
        if *seen == 1 {
            gain += matches[right].gain;
        }
        while matches[right].record.start - matches[left].record.start > WINDOW_BYTES {
            if let Some(seen) = counts.get_mut(&matches[left].query) {
                *seen -= 1;
                if *seen == 0 {
                    gain -= matches[left].gain;
                }
            }
            left += 1;
        }
        if gain > best.0 + 1e-9 {
            best = (gain, left..right + 1);
        }
    }
    // Later repeats inside the window belong to it, not to a window of their own.
    let start = matches[best.1.clone()]
        .first()
        .map_or(0, |m| m.record.start);
    let end = matches.partition_point(|m| m.record.start <= start + WINDOW_BYTES);
    matches.drain(best.1.start..end.max(best.1.end)).collect()
}

/// Keeps the strongest copies whose query ranges do not overlap.
fn disjoint(analysis: &QueryAnalysis, mut matches: Vec<CopyMatch>) -> Vec<CopyMatch> {
    let anchor = matches
        .iter()
        .max_by(|a, b| {
            a.gain
                .total_cmp(&b.gain)
                .then(b.record.start.cmp(&a.record.start))
        })
        .map_or(0, |m| m.record.start);
    matches.sort_by(|a, b| {
        b.gain
            .total_cmp(&a.gain)
            .then(a.query.start.cmp(&b.query.start))
            .then(
                a.record
                    .start
                    .abs_diff(anchor)
                    .cmp(&b.record.start.abs_diff(anchor)),
            )
            .then(a.record.start.cmp(&b.record.start))
    });
    let mut kept: Vec<CopyMatch> = Vec::new();
    for item in matches {
        kept.extend(clip(analysis, item, &kept));
    }
    kept
}

/// Cuts `item` down to its best piece that `kept` leaves unexplained.
fn clip(analysis: &QueryAnalysis, item: CopyMatch, kept: &[CopyMatch]) -> Option<CopyMatch> {
    let mut pieces = vec![item.query.clone()];
    for prior in kept {
        pieces = pieces
            .into_iter()
            .flat_map(|piece| {
                let before = piece.start..piece.end.min(prior.query.start);
                let after = piece.start.max(prior.query.end)..piece.end;
                [before, after]
            })
            .filter(|piece| piece.start < piece.end)
            .collect();
    }
    if pieces.first() == Some(&item.query) {
        return Some(item);
    }
    // A calendar match is indivisible, so a partial piece means nothing.
    if item.dated {
        return None;
    }
    pieces
        .into_iter()
        .filter_map(|piece| {
            let query = extent::trim(&analysis.folded.text, piece);
            let start = item.record.start + (query.start - item.query.start);
            let record = start..start + query.len();
            let ranges = (query, record);
            CopyMatch::price(analysis, ranges, item.copy_bits, item.capacity, item.whole)
        })
        .fold(None::<CopyMatch>, |best, piece| match best {
            Some(b) if b.gain >= piece.gain => Some(b),
            _ => Some(piece),
        })
}

/// Joins copies split only by separators, as in `alpha vector` / `alpha_vector`.
fn join_separated(
    analysis: &QueryAnalysis,
    record: &str,
    mut matches: Vec<CopyMatch>,
) -> Vec<CopyMatch> {
    let separator = |c: char| matches!(c, '_' | '-' | '/' | ':' | '.');
    matches.sort_by_key(|m| (m.query.start, m.record.start));
    let mut out: Vec<CopyMatch> = Vec::new();
    for item in matches {
        let joined = out.last().and_then(|last| {
            let query_gap = analysis.folded.text.get(last.query.end..item.query.start)?;
            let record_gap = record.get(last.record.end..item.record.start)?;
            let close = query_gap.len() <= 2
                && record_gap.len() <= 3
                && query_gap.chars().all(|c| c.is_whitespace() || separator(c))
                && record_gap.chars().all(separator)
                && !last.dated
                && !item.dated;
            if !close {
                return None;
            }
            CopyMatch::price(
                analysis,
                (
                    last.query.start..item.query.end,
                    last.record.start..item.record.end,
                ),
                (last.copy_bits + item.copy_bits) * JOIN_DISCOUNT,
                last.capacity.max(item.capacity),
                true,
            )
        });
        match (joined, out.last_mut()) {
            (Some(joined), Some(last)) if joined.gain > last.gain => *last = joined,
            _ => out.push(item),
        }
    }
    out
}

/// Retrieves scored evidence windows, strongest first.
pub(super) fn candidates(index: &SpanIndex, analysis: &QueryAnalysis) -> Vec<Candidate> {
    let mut out = Vec::new();
    for (record, mut matches) in copies_by_record(index, analysis) {
        let text = &index.entries[record].folded.text;
        // The record's own day applies to each of its windows.
        let own_day: Vec<CopyMatch> = matches
            .iter()
            .filter(|m| m.record.is_empty())
            .cloned()
            .collect();
        matches.retain(|m| !m.record.is_empty());
        matches.sort_by_key(|m| (m.record.start, m.record.end, m.query.start));
        for nth in 0..MAX_WINDOWS_PER_RECORD {
            if matches.is_empty() && (nth > 0 || own_day.is_empty()) {
                break;
            }
            let mut window = take_best_window(&mut matches);
            window.extend(own_day.iter().cloned());
            let window = join_separated(analysis, text, disjoint(analysis, window));
            let gain = window.iter().map(|m| m.gain).sum();
            out.push(Candidate {
                record,
                matches: window,
                gain,
                nearby: 0.0,
            });
        }
    }
    credit_nearby_turns(index, &mut out);
    out.sort_by(|a, b| {
        (b.gain + b.nearby)
            .total_cmp(&(a.gain + a.nearby))
            .then(a.record.cmp(&b.record))
            .then(a.focus().start.cmp(&b.focus().start))
    });
    out.truncate(MAX_CANDIDATES);
    out
}

/// Lets evidence in nearby turns corroborate a match.
fn credit_nearby_turns(index: &SpanIndex, candidates: &mut [Candidate]) {
    let mut strongest: HashMap<usize, f64> = HashMap::new();
    for candidate in candidates.iter() {
        let gain = strongest.entry(candidate.record).or_insert(0.0);
        *gain = gain.max(candidate.gain);
    }
    let steps: [fn(&Entry) -> Option<usize>; 2] = [|e| e.previous_turn, |e| e.next_turn];
    for candidate in candidates {
        for step in steps {
            let mut turn = Some(candidate.record);
            for share in NEIGHBORHOOD {
                turn = turn.and_then(|turn| step(&index.entries[turn]));
                let gain = turn.and_then(|turn| strongest.get(&turn));
                candidate.nearby += share * gain.copied().unwrap_or(0.0);
            }
        }
    }
}

pub(super) struct Selection {
    /// `(candidate slot, score in bits)` in selection order.
    pub(super) picks: Vec<(usize, f64)>,
    pub(super) explained_bits: f64,
}

/// Greedily picks candidates by the query bits they still explain.
///
/// Picks shrink the residual and make later copies of the same sentence cheap,
/// so repeated evidence loses to complementary evidence.
pub(super) fn select(
    index: &SpanIndex,
    analysis: &QueryAnalysis,
    candidates: &[Candidate],
    max_picks: usize,
    min_relative_gain: f64,
) -> Selection {
    let initial = analysis.byte_bits();
    let mut residual = initial.clone();
    let floor = min_relative_gain * candidates.iter().map(|c| c.gain).fold(0.0, f64::max);
    let sentences: Vec<Vec<u64>> = candidates
        .iter()
        .map(|c| {
            let text = &index.entries[c.record].folded.text;
            let focus = c.focus();
            let window = local_window(text, &focus);
            let focus = focus.start - window.start..focus.end - window.start;
            let text = &text[window];
            let sentence = extent::at(text, &focus, Granularity::Sentence);
            let mut keys = text_grams(&text[sentence]);
            keys.sort_unstable();
            keys.dedup();
            keys
        })
        .collect();
    let mut known: HashSet<u64> = HashSet::new();
    let mut open: Vec<usize> = (0..candidates.len())
        .filter(|&slot| candidates[slot].gain >= floor)
        .collect();
    let mut picks = Vec::new();
    while picks.len() < max_picks {
        let mut best: Option<(usize, f64)> = None;
        for (at, &slot) in open.iter().enumerate() {
            let candidate = &candidates[slot];
            let grams = &sentences[slot];
            let novel = grams.iter().filter(|g| !known.contains(g)).count();
            let novelty = if grams.is_empty() {
                1.0
            } else {
                novel as f64 / grams.len() as f64
            };
            let evidence = marginal_gain(candidate, &residual) + candidate.gain;
            let keep = REPEAT_SHARE + (1.0 - REPEAT_SHARE) * novelty;
            let score = keep * evidence + candidate.nearby;
            if best.is_none_or(|(_, top)| score > top) {
                best = Some((at, score));
            }
        }
        let Some((at, score)) = best.filter(|&(_, score)| score > MIN_SCORE_BITS) else {
            break;
        };
        let slot = open.remove(at);
        for item in &candidates[slot].matches {
            for byte in item.query.clone() {
                residual[byte] = item.explain(residual[byte]);
            }
        }
        known.extend(&sentences[slot]);
        picks.push((slot, score));
    }
    let explained_bits = initial.iter().sum::<f64>() - residual.iter().sum::<f64>();
    Selection {
        picks,
        explained_bits: explained_bits.max(0.0),
    }
}

fn marginal_gain(candidate: &Candidate, residual: &[f64]) -> f64 {
    candidate
        .matches
        .iter()
        .map(|item| {
            let saved: f64 = residual[item.query.clone()]
                .iter()
                .map(|&bits| bits - item.explain(bits))
                .sum();
            (saved / (1.0 - RETENTION)).min(item.capacity)
        })
        .sum()
}

/// Hashed four-char grams, the copy units of the novelty estimate.
fn text_grams(text: &str) -> Vec<u64> {
    let chars: Vec<char> = text.chars().collect();
    chars
        .windows(4)
        .map(|gram| {
            gram.iter().fold(0xcbf2_9ce4_8422_2325, |hash: u64, &c| {
                (hash ^ u64::from(c as u32)).wrapping_mul(0x0100_0000_01b3)
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::SpanRecord;
    use super::*;

    fn index(texts: &[&str]) -> SpanIndex {
        texts
            .iter()
            .enumerate()
            .map(|(i, text)| SpanRecord::new(format!("r{i}"), *text))
            .collect()
    }

    #[test]
    fn extension_is_maximal_and_utf8_safe() {
        let (query, record) = ("東京の天気", "明日、東京の天候");
        let at = record.find("東京").unwrap();
        let (q, r) = extend(query, record, &(0..6), at).unwrap();
        // 気 and 候 share a lead byte, which must not leak into the copy.
        assert_eq!(&query[q], "東京の天");
        assert_eq!(&record[r], "東京の天");
    }

    #[test]
    fn extension_drops_short_word_fragments() {
        let (query, record) = ("s the vector on", "xs the vector or");
        let seed = query.find("vec").unwrap();
        let at = record.find("vec").unwrap();
        let (q, _) = extend(query, record, &(seed..seed + 3), at).unwrap();
        assert_eq!(&query[q], "the vector");
    }

    #[test]
    fn document_frequency_counts_records_not_occurrences() {
        let index = index(&["station station", "the station", "stat ion", "動物園"]);
        assert_eq!(document_frequency(&index, "station"), 2);
        assert_eq!(document_frequency(&index, "動物"), 1);
        assert_eq!(document_frequency(&index, "missing"), 0);
    }

    #[test]
    fn capacity_silences_seeds_found_in_half_the_corpus() {
        assert!(selection_capacity(1, CAPACITY_FLOOR - 1).is_infinite());
        assert_eq!(selection_capacity(12, 24), 0.0);
        assert!(selection_capacity(1, 64) > selection_capacity(8, 64));
    }

    #[test]
    fn separators_join_into_one_identifier_copy() {
        let index = index(&[
            "fn parse_alpha_vector() returns a token",
            "unrelated filler",
        ]);
        let analysis = QueryAnalysis::new(&index, "AlphaVector", None);
        let found = candidates(&index, &analysis);
        assert_eq!(found[0].record, 0);
        assert_eq!(found[0].matches.len(), 1);
        assert_eq!(found[0].matches[0].query, 0..11);
    }

    #[test]
    fn relative_query_dates_need_an_anchor_day() {
        assert!(dated_ranges("what broke yesterday", None).is_empty());
        let found = dated_ranges("yesterday and 2026-12-01", Some(20_796));
        assert_eq!(found.len(), 2);
        assert_eq!((found[0].1, found[0].2), (20_795, true));
        assert!(!found[1].2);
    }
}
