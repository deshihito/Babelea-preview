//! Exact-budget packing: place every pick narrowly, then widen by rank.

use super::mdl::{Candidate, Selection};
use super::{extent, Granularity, RetrievedSpan, SpanIndex, SpanQuery, SpanRole};
use crate::fact::TokenId;
use crate::normalize::resolve_relative_date_additive;
use crate::tokenizer::Tokenizer;
use std::collections::HashSet;
use std::ops::Range;

/// Score share passed on to the reply of a matched turn.
const REPLY_DECAY: f64 = 0.45;
/// Score share passed on to the turn before a matched turn.
const PROMPT_DECAY: f64 = 0.30;
/// Turns scoring below this share of the best one offer no neighbours.
const NEIGHBOR_FLOOR: f64 = 0.5;
/// Budget share offered to the strongest span; weaker ones get less.
const TOP_SPAN_SHARE: f64 = 0.25;
/// Spans a budget must still hold when every one of them is narrow.
const MAX_NARROW_SPANS: usize = 30;
const MIN_SPAN_TOKENS: usize = 16;
/// Longer extents are rejected unencoded, which spares tokenizing whole files.
const MAX_BYTES_PER_TOKEN: usize = 64;

/// A request to place one span, in source byte offsets.
struct Anchor {
    record: usize,
    focus: Range<usize>,
    cover: Range<usize>,
    score: f64,
    role: SpanRole,
}

struct Placed {
    record: usize,
    focus: Range<usize>,
    range: Range<usize>,
    granularity: Granularity,
    score: f64,
    role: SpanRole,
    rendered: String,
    tokens: Vec<TokenId>,
}

struct Packer<'a, T: ?Sized> {
    index: &'a SpanIndex,
    tokenizer: &'a T,
    query: &'a SpanQuery,
    placed: Vec<Placed>,
    /// Tokens of all placed spans plus the delimiters between them.
    used: usize,
}

pub(super) fn pack<T: Tokenizer + ?Sized>(
    index: &SpanIndex,
    tokenizer: &T,
    query: &SpanQuery,
    candidates: &[Candidate],
    selection: &Selection,
) -> (Vec<RetrievedSpan>, Vec<TokenId>) {
    let mut packer = Packer {
        index,
        tokenizer,
        query,
        placed: Vec::new(),
        used: 0,
    };
    let anchors = anchors(index, query, candidates, selection);
    let best = anchors.first().map_or(0.0, |anchor| anchor.score);
    for anchor in &anchors {
        packer.place(anchor, anchor.score / best);
    }
    for slot in 0..packer.placed.len() {
        packer.widen(slot);
    }
    packer.finish()
}

/// Maps a folded range to the source; an empty one points at the first text.
fn locate(index: &SpanIndex, record: usize, range: &Range<usize>) -> Range<usize> {
    let entry = &index.entries[record];
    if range.is_empty() {
        let start = extent::trim(&entry.record.text, 0..entry.record.text.len()).start;
        return start..start;
    }
    entry.folded.to_source(range)
}

/// Ranks direct picks together with the turns next to the strong ones.
fn anchors(
    index: &SpanIndex,
    query: &SpanQuery,
    candidates: &[Candidate],
    selection: &Selection,
) -> Vec<Anchor> {
    let mut anchors: Vec<Anchor> = selection
        .picks
        .iter()
        .map(|&(slot, score)| {
            let candidate = &candidates[slot];
            Anchor {
                record: candidate.record,
                focus: locate(index, candidate.record, &candidate.focus()),
                cover: locate(index, candidate.record, &candidate.cover()),
                score,
                role: SpanRole::Direct,
            }
        })
        .collect();
    if query.neighbor_turns {
        let mut seen: HashSet<usize> = anchors.iter().map(|a| a.record).collect();
        let best = anchors.iter().map(|a| a.score).fold(0.0, f64::max);
        for at in 0..anchors.len() {
            let (record, score) = (anchors[at].record, anchors[at].score);
            if score < NEIGHBOR_FLOOR * best {
                continue;
            }
            let entry = &index.entries[record];
            for (turn, decay) in [
                (entry.next_turn, REPLY_DECAY),
                (entry.previous_turn, PROMPT_DECAY),
            ] {
                if let Some(turn) = turn.filter(|&turn| seen.insert(turn)) {
                    anchors.push(Anchor {
                        record: turn,
                        focus: locate(index, turn, &(0..0)),
                        cover: locate(index, turn, &(0..0)),
                        score: decay * score,
                        role: SpanRole::Neighbor,
                    });
                }
            }
        }
    }
    anchors.sort_by(|a, b| b.score.total_cmp(&a.score));
    anchors
}

impl<T: Tokenizer + ?Sized> Packer<'_, T> {
    fn render(&self, record: usize, range: &Range<usize>) -> (String, Vec<TokenId>) {
        let record = &self.index.entries[record].record;
        let text = &record.text[range.clone()];
        let rendered = match record.day {
            Some(day) if self.query.ground_dates => text
                .split('\n')
                .map(|line| resolve_relative_date_additive(line, day))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => text.to_owned(),
        };
        let tokens = self.tokenizer.encode_fact(&rendered).tokens;
        (rendered, tokens)
    }

    fn overlaps(&self, record: usize, range: &Range<usize>, except: Option<usize>) -> bool {
        self.placed.iter().enumerate().any(|(slot, span)| {
            Some(slot) != except
                && span.record == record
                && span.range.start < range.end
                && range.start < span.range.end
        })
    }

    /// Checks whether a placed span already states `range` word for word.
    fn is_redundant(&self, record: usize, range: &Range<usize>) -> bool {
        let canonical = |record: usize, range: &Range<usize>| {
            let entry = &self.index.entries[record];
            let text = &entry.folded.text[entry.folded.fold_range(range)];
            text.split_whitespace().collect::<Vec<_>>().join(" ")
        };
        let text = canonical(record, range);
        let needle = text.trim_end_matches(['.', '!', '?', '。', '！', '？']);
        self.placed
            .iter()
            .any(|span| contains_statement(&canonical(span.record, &span.range), needle))
    }

    /// Places one span, sized by its share of the strongest score.
    fn place(&mut self, anchor: &Anchor, share: f64) {
        let budget = self.query.budget_tokens;
        let delimiter = usize::from(!self.placed.is_empty());
        let free = budget
            .saturating_sub(self.used + delimiter)
            .min(self.query.max_span_tokens);
        let allotment = ((TOP_SPAN_SHARE * share * budget as f64) as usize)
            .max(budget / MAX_NARROW_SPANS)
            .max(MIN_SPAN_TOKENS)
            .min(free);
        let covered_already = self.placed.iter().any(|span| {
            span.record == anchor.record
                && span.range.start <= anchor.focus.start
                && anchor.focus.end <= span.range.end
        });
        if free == 0 || covered_already {
            return;
        }
        // Evidence that a narrow allotment cannot state may use what is free.
        let Some((range, granularity)) = self
            .fit(anchor, allotment)
            .or_else(|| self.fit(anchor, free).filter(|_| free > allotment))
        else {
            return;
        };
        let (rendered, tokens) = self.render(anchor.record, &range);
        self.used += delimiter + tokens.len();
        self.placed.push(Placed {
            record: anchor.record,
            focus: anchor.focus.clone(),
            range,
            granularity,
            score: anchor.score,
            role: anchor.role,
            rendered,
            tokens,
        });
    }

    /// Finds the most complete extent within `limit` tokens that adds something new.
    fn fit(&self, anchor: &Anchor, limit: usize) -> Option<(Range<usize>, Granularity)> {
        let text = &self.index.entries[anchor.record].record.text;
        let fits = |range: &Range<usize>| {
            if range.len() > limit.saturating_mul(MAX_BYTES_PER_TOKEN) {
                return false;
            }
            let size = self.render(anchor.record, range).1.len();
            size > 0 && size <= limit && !self.overlaps(anchor.record, range, None)
        };
        [
            (&anchor.cover, Granularity::Sentence),
            (&anchor.focus, Granularity::Sentence),
            (&anchor.focus, Granularity::Clause),
        ]
        .into_iter()
        .map(|(range, granularity)| (extent::at(text, range, granularity), granularity))
        .find(|(range, _)| fits(range))
        .or_else(|| {
            let clause = extent::at(text, &anchor.focus, Granularity::Clause);
            let window = extent::widest_window(text, &clause, &anchor.focus, fits)?;
            Some((window, Granularity::Window))
        })
        .filter(|(range, _)| !self.is_redundant(anchor.record, range))
    }

    /// Grows one span to the widest extent that the leftover budget allows.
    fn widen(&mut self, slot: usize) {
        for granularity in [
            Granularity::Clause,
            Granularity::Sentence,
            Granularity::Line,
            Granularity::Paragraph,
            Granularity::Record,
        ] {
            let span = &self.placed[slot];
            if granularity <= span.granularity {
                continue;
            }
            let record = span.record;
            let text = &self.index.entries[record].record.text;
            let range = extent::at(text, &span.focus, granularity);
            let grows = range.start <= span.range.start && range.end >= span.range.end;
            if !grows {
                continue;
            }
            let max_bytes = self
                .query
                .max_span_tokens
                .saturating_mul(MAX_BYTES_PER_TOKEN);
            if range.len() > max_bytes || self.overlaps(record, &range, Some(slot)) {
                break;
            }
            let (rendered, tokens) = self.render(record, &range);
            let used = self.used - span.tokens.len() + tokens.len();
            if tokens.len() > self.query.max_span_tokens || used > self.query.budget_tokens {
                break;
            }
            self.used = used;
            let span = &mut self.placed[slot];
            span.range = range;
            span.granularity = granularity;
            span.rendered = rendered;
            span.tokens = tokens;
        }
    }

    fn finish(mut self) -> (Vec<RetrievedSpan>, Vec<TokenId>) {
        self.placed
            .sort_by_key(|span| (span.record, span.range.start));
        let mut tokens = Vec::with_capacity(self.used);
        let mut spans = Vec::with_capacity(self.placed.len());
        for span in self.placed {
            if !spans.is_empty() {
                tokens.push(self.tokenizer.delimiter());
            }
            tokens.extend_from_slice(&span.tokens);
            let record = &self.index.entries[span.record].record;
            let newlines = record.text[..span.range.start].matches('\n').count();
            spans.push(RetrievedSpan {
                record_index: span.record,
                record_id: record.id.clone(),
                source: record.source.clone(),
                session: record.session.clone(),
                day: record.day,
                line: newlines + 1,
                granularity: span.granularity,
                role: span.role,
                gain_bits: span.score,
                text: record.text[span.range.clone()].to_owned(),
                bytes: span.range,
                rendered: span.rendered,
            });
        }
        debug_assert!(tokens.len() <= self.query.budget_tokens);
        (spans, tokens)
    }
}

/// Finds `needle` in `text` without cutting a word or number at its edges.
fn contains_statement(text: &str, needle: &str) -> bool {
    let cuts = |c: Option<char>| {
        c.is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ','))
    };
    !needle.is_empty()
        && text.match_indices(needle).any(|(at, _)| {
            let end = at + needle.len();
            let closed = text[end..].trim_start_matches(['.', ',']);
            let sentence_end = closed.chars().next().is_none_or(char::is_whitespace);
            !cuts(extent::char_before(text, at))
                && (sentence_end || !cuts(extent::char_after(text, end)))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statements_match_only_at_value_boundaries() {
        assert!(contains_statement("note: port is 80. done", "port is 80"));
        assert!(contains_statement("港は九番です。次", "港は九番です"));
        assert!(!contains_statement("port is 8080", "port is 80"));
        assert!(!contains_statement("ratio is 1.5", "ratio is 1"));
        assert!(!contains_statement("the report is 80", "port is 80"));
        assert!(!contains_statement("anything", ""));
    }
}
