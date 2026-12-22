//! Character-level surprisal model, offset-preserving folding, and seed postings.

use super::extent::{char_after, char_before};
use crate::fact::Day;
use crate::text_norm::{is_kanji, is_katakana};
use std::collections::HashMap;
use std::ops::Range;

/// Case- and width-folded text that maps back to source byte offsets.
#[derive(Clone, Debug)]
pub(super) struct Folded {
    pub(super) text: String,
    /// `(folded, source)` char starts plus the end; empty when offsets agree.
    offsets: Vec<(usize, usize)>,
}

/// Folds one char to one char, so every folded offset keeps a source offset.
fn fold_char(c: char) -> char {
    let c = match c {
        '\u{3000}' => ' ',
        '\u{ff01}'..='\u{ff5e}' => char::from_u32(c as u32 - 0xfee0).unwrap_or(c),
        _ => c,
    };
    let mut lower = c.to_lowercase();
    match (lower.next(), lower.next()) {
        (Some(folded), None) => folded,
        _ => c,
    }
}

impl Folded {
    pub(super) fn new(source: &str) -> Self {
        let mut text = String::with_capacity(source.len());
        let mut offsets = Vec::new();
        for (at, c) in source.char_indices() {
            let folded = fold_char(c);
            if offsets.is_empty() && folded.len_utf8() != c.len_utf8() {
                // Offsets agree up to the first width change; backfill them.
                offsets = source[..at].char_indices().map(|(i, _)| (i, i)).collect();
                offsets.push((at, at));
            } else if !offsets.is_empty() {
                offsets.push((text.len(), at));
            }
            text.push(folded);
        }
        if !offsets.is_empty() {
            offsets.push((text.len(), source.len()));
        }
        Self { text, offsets }
    }

    pub(super) fn to_source(&self, range: &Range<usize>) -> Range<usize> {
        let map = |at: usize| {
            if self.offsets.is_empty() {
                return at;
            }
            let slot = self.offsets.partition_point(|&(folded, _)| folded < at);
            self.offsets[slot.min(self.offsets.len() - 1)].1
        };
        map(range.start)..map(range.end)
    }

    pub(super) fn fold_range(&self, range: &Range<usize>) -> Range<usize> {
        let map = |at: usize| {
            if self.offsets.is_empty() {
                return at;
            }
            let slot = self.offsets.partition_point(|&(_, source)| source < at);
            self.offsets[slot.min(self.offsets.len() - 1)].0
        };
        map(range.start)..map(range.end)
    }
}

/// Additive smoothing mass per symbol.
const SMOOTHING: f64 = 0.5;

/// Online order-3 character model with backoff to shorter contexts.
#[derive(Clone, Debug, Default)]
pub(super) struct SurprisalModel {
    counts: HashMap<u128, u32>,
    total_chars: u64,
    vocabulary: u64,
}

/// Packs at most four chars and their count into one collision-free key.
fn gram_key(gram: &[char]) -> u128 {
    let packed = gram
        .iter()
        .fold(0u128, |key, &c| (key << 21) | u128::from(c as u32));
    packed | (gram.len() as u128) << 110
}

impl SurprisalModel {
    pub(super) fn total_chars(&self) -> u64 {
        self.total_chars
    }

    /// Adds one text; n-grams never cross text boundaries.
    pub(super) fn learn(&mut self, text: &str) {
        let mut history: Vec<char> = Vec::with_capacity(4);
        for c in text.chars() {
            if history.len() == 4 {
                history.remove(0);
            }
            history.push(c);
            for order in 1..=history.len() {
                let count = self
                    .counts
                    .entry(gram_key(&history[history.len() - order..]))
                    .or_insert(0);
                *count = count.saturating_add(1);
                if order == 1 && *count == 1 {
                    self.vocabulary += 1;
                }
            }
            self.total_chars += 1;
        }
    }

    fn count(&self, gram: &[char]) -> u32 {
        self.counts.get(&gram_key(gram)).copied().unwrap_or(0)
    }

    fn probability(&self, context: &[char], c: char) -> f64 {
        let smoothing = SMOOTHING * (self.vocabulary + 1).max(2) as f64;
        let mut gram = ['\0'; 4];
        for order in (1..=context.len()).rev() {
            let recent = &context[context.len() - order..];
            let seen = self.count(recent);
            if seen > 0 {
                gram[..order].copy_from_slice(recent);
                gram[order] = c;
                let joint = f64::from(self.count(&gram[..=order]));
                return (joint + SMOOTHING) / (f64::from(seen) + smoothing);
            }
        }
        (f64::from(self.count(&[c])) + SMOOTHING) / (self.total_chars.max(1) as f64 + smoothing)
    }

    /// Returns the surprisal in bits of every char of `text`.
    pub(super) fn char_bits(&self, text: &str) -> Vec<f64> {
        let mut context: Vec<char> = Vec::with_capacity(3);
        text.chars()
            .map(|c| {
                let bits = -self.probability(&context, c).log2();
                if context.len() == 3 {
                    context.remove(0);
                }
                context.push(c);
                bits.max(0.0)
            })
            .collect()
    }

    /// Bounds from above the longest substring of `atom`, in chars, on record.
    pub(super) fn longest_known_run(&self, atom: &str) -> usize {
        let chars: Vec<char> = atom.chars().collect();
        for order in (1..=4).rev() {
            let (mut best, mut run) = (0, 0);
            for gram in chars.windows(order) {
                run = if self.count(gram) > 0 { run + 1 } else { 0 };
                best = best.max(run);
            }
            if best > 0 {
                return best + order - 1;
            }
        }
        0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AtomKind {
    Word,
    Kanji,
    Katakana,
}

fn atom_kind(c: char) -> Option<AtomKind> {
    if is_katakana(c) {
        Some(AtomKind::Katakana)
    } else if is_kanji(c) {
        Some(AtomKind::Kanji)
    } else if ('\u{3040}'..='\u{309f}').contains(&c) {
        None
    } else if c.is_alphanumeric() || matches!(c, '_' | '-') {
        Some(AtomKind::Word)
    } else {
        None
    }
}

/// A maximal run of one script class, the unit a copy must not fragment.
#[derive(Clone, Debug)]
pub(super) struct Atom {
    pub(super) kind: AtomKind,
    pub(super) range: Range<usize>,
    pub(super) chars: usize,
}

impl Atom {
    /// Checks that the atom is long enough to carry meaning on its own.
    pub(super) fn is_complete(&self) -> bool {
        match self.kind {
            AtomKind::Word => self.chars >= 3,
            AtomKind::Kanji | AtomKind::Katakana => self.chars >= 2,
        }
    }
}

pub(super) fn atoms(text: &str) -> Vec<Atom> {
    let mut out: Vec<Atom> = Vec::new();
    for (at, c) in text.char_indices() {
        let Some(kind) = atom_kind(c) else { continue };
        let end = at + c.len_utf8();
        match out.last_mut() {
            Some(last) if last.range.end == at && last.kind == kind => {
                last.range.end = end;
                last.chars += 1;
            }
            _ => out.push(Atom {
                kind,
                range: at..end,
                chars: 1,
            }),
        }
    }
    out
}

/// Extends `range` over adjacent word chars; `_` and `-` separate subwords.
pub(super) fn enclosing_word(text: &str, range: &Range<usize>) -> Range<usize> {
    let word = |c: &char| atom_kind(*c) == Some(AtomKind::Word) && c.is_alphanumeric();
    let (mut start, mut end) = (range.start, range.end);
    while let Some(c) = char_before(text, start).filter(word) {
        start -= c.len_utf8();
    }
    while let Some(c) = char_after(text, end).filter(word) {
        end += c.len_utf8();
    }
    start..end
}

/// Seed grams of `text`: char pairs touching non-ASCII, ASCII triples without spaces.
pub(super) fn seed_grams(text: &str) -> Vec<(u64, Range<usize>)> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut out = Vec::with_capacity(chars.len());
    for (i, &(start, a)) in chars.iter().enumerate() {
        let Some(&(second, b)) = chars.get(i + 1) else {
            break;
        };
        if a.is_whitespace() || b.is_whitespace() {
            continue;
        }
        if !a.is_ascii() || !b.is_ascii() {
            let key = 1 << 62 | u64::from(a as u32) << 21 | u64::from(b as u32);
            out.push((key, start..second + b.len_utf8()));
        } else if let Some(&(third, c)) = chars.get(i + 2) {
            if c.is_ascii() && !c.is_whitespace() {
                let key =
                    u64::from(a as u32) << 14 | u64::from(b as u32) << 7 | u64::from(c as u32);
                out.push((key, start..third + 1));
            }
        }
    }
    out
}

/// Occurrences of one seed gram, in append order.
#[derive(Clone, Debug, Default)]
pub(super) struct Postings {
    /// Number of distinct records holding the seed.
    pub(super) records: usize,
    /// `(record, folded byte offset)` pairs.
    pub(super) hits: Vec<(u32, u32)>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct SeedIndex {
    postings: HashMap<u64, Postings>,
}

impl SeedIndex {
    pub(super) fn insert(&mut self, record: usize, text: &str) {
        let Ok(record) = u32::try_from(record) else {
            return;
        };
        for (key, range) in seed_grams(text) {
            // Offsets past 4 GiB cannot be addressed, so that tail stays unseeded.
            let Ok(at) = u32::try_from(range.start) else {
                return;
            };
            let postings = self.postings.entry(key).or_default();
            if postings.hits.last().is_none_or(|&(last, _)| last != record) {
                postings.records += 1;
            }
            postings.hits.push((record, at));
        }
    }

    pub(super) fn get(&self, key: u64) -> Option<&Postings> {
        self.postings.get(&key)
    }
}

/// Checks that `range` opens its word and makes up most of it.
///
/// Suffixes such as plurals may follow; a different stem may not.
pub(super) fn holds_stem(text: &str, range: &Range<usize>) -> bool {
    let word = enclosing_word(text, range);
    word.start == range.start && range.len() * 5 >= word.len() * 3
}

impl Atom {
    /// Checks that `text` holds this atom of `query` up to an inflected ending.
    pub(super) fn occurs_in(&self, query: &str, text: &str) -> bool {
        let atom = &query[self.range.clone()];
        let stem_chars = match self.kind {
            AtomKind::Word => (self.chars * 7).div_ceil(10).max(3),
            // Short CJK words change meaning with any character.
            _ if self.chars < 5 => self.chars,
            _ => (self.chars * 7).div_ceil(10),
        };
        let stem: usize = atom.chars().take(stem_chars).map(char::len_utf8).sum();
        text.match_indices(&atom[..stem]).any(|(at, _)| {
            let common: usize = atom
                .chars()
                .zip(text[at..].chars())
                .take_while(|(a, b)| a == b)
                .map(|(a, _)| a.len_utf8())
                .sum();
            self.kind != AtomKind::Word || holds_stem(text, &(at..at + common))
        })
    }
}

/// Where a calendar day is evidenced: the record's own day or a date in its text.
#[derive(Clone, Debug)]
pub(super) struct DayHit {
    pub(super) record: usize,
    /// Folded range of the date expression; `None` for the record's own day.
    pub(super) mention: Option<Range<usize>>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct DayIndex {
    hits: HashMap<Day, Vec<DayHit>>,
}

impl DayIndex {
    pub(super) fn insert(&mut self, day: Day, hit: DayHit) {
        self.hits.entry(day).or_default().push(hit);
    }

    pub(super) fn get(&self, day: Day) -> &[DayHit] {
        self.hits.get(&day).map_or(&[], Vec::as_slice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folding_maps_offsets_back_to_the_source() {
        let source = "Ｒｕｓｔ の İstanbul ABC";
        let folded = Folded::new(source);
        assert!(folded.text.starts_with("rust の "));
        for needle in ["rust", "の", "abc"] {
            let at = folded.text.find(needle).unwrap();
            let range = at..at + needle.len();
            let original = folded.to_source(&range);
            assert_eq!(Folded::new(&source[original.clone()]).text, needle);
            assert_eq!(folded.fold_range(&original), range);
        }
        let end = folded.text.len();
        assert_eq!(folded.to_source(&(end..end)).end, source.len());
        assert!(Folded::new("Plain ASCII 日本語").offsets.is_empty());
    }

    #[test]
    fn repeated_text_costs_fewer_bits_than_novel_text() {
        let mut model = SurprisalModel::default();
        for _ in 0..8 {
            model.learn("the nightly build runs in osaka");
        }
        let cost = |text: &str| model.char_bits(text).iter().sum::<f64>();
        assert!(cost("nightly build") * 2.0 < cost("zqxjkv wplmn!"));
    }

    #[test]
    fn known_runs_bound_the_longest_copied_substring() {
        let mut model = SurprisalModel::default();
        model.learn("the alpha vector parser");
        assert_eq!(model.longest_known_run("vector"), 6);
        assert_eq!(model.longest_known_run("vectorize"), 6);
        assert!(model.longest_known_run("hypervisor") <= 3);
        assert_eq!(model.longest_known_run(""), 0);
    }

    #[test]
    fn atoms_occur_up_to_inflection_but_not_inside_other_words() {
        let occurs = |query: &str, text: &str| atoms(query)[0].occurs_in(query, text);
        assert!(occurs("reviews", "it was reviewed"));
        assert!(occurs("vector", "parse_alpha_vector()"));
        assert!(!occurs("port", "the report"));
        assert!(!occurs("cat", "category"));
        assert!(occurs("東京", "東京都"));
        assert!(!occurs("カレー", "フレームカード"));
    }

    #[test]
    fn atoms_split_scripts_without_a_dictionary() {
        let text = "東京のサーバーはNX-4411です";
        let found: Vec<&str> = atoms(text).iter().map(|a| &text[a.range.clone()]).collect();
        assert_eq!(found, ["東京", "サーバー", "NX-4411"]);
    }
}
