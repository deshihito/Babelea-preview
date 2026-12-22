//! Abstention gate over the informative query atoms that records attest.

use super::mdl::{occurrences, Candidate, QueryAnalysis, Selection};
use super::model::{Atom, AtomKind};
use super::{Coverage, SpanIndex, Verdict};
use std::ops::Range;

/// Confidence that chance matches reach, per bit of corpus code length.
const CHANCE_PER_BIT: f64 = 0.028;
/// Factor over the chance level from which evidence counts as complete.
const GROUNDED_FACTOR: f64 = 1.3;
/// Share of the largest atom weight that ubiquitous words fall below.
const COMMON_SHARE: f64 = 0.3;
const MAX_MISSING: usize = 8;

pub(super) fn evaluate(
    index: &SpanIndex,
    query: &str,
    analysis: &QueryAnalysis,
    candidates: &[Candidate],
    selection: &Selection,
) -> Coverage {
    let corpus_chars = index.model.total_chars() as f64;
    let weighted: Vec<(&Atom, f64)> = analysis
        .atoms
        .iter()
        .filter(|atom| atom.is_complete())
        .map(|atom| {
            let count = occurrences(index, &analysis.folded.text[atom.range.clone()]);
            (atom, atom_weight(atom.chars, count, corpus_chars))
        })
        .filter(|&(_, weight)| weight > 0.0)
        .collect();
    let picks: Vec<&Candidate> = selection
        .picks
        .iter()
        .map(|&(slot, _)| &candidates[slot])
        .collect();
    let attested_anywhere =
        |atom: &Atom| picks.iter().any(|pick| pick.attests(index, analysis, atom));
    let share = |attested: &dyn Fn(&Atom) -> bool| {
        let sum = |all: bool| {
            weighted
                .iter()
                .filter(|(atom, _)| all || attested(atom))
                .fold(0.0, |sum, &(_, weight)| sum + weight)
        };
        sum(false) / sum(true)
    };

    let total_bits = analysis.bits(&(0..analysis.folded.text.len()));
    let confidence = if weighted.is_empty() {
        // Without atoms, as in all-hiragana text, explained bits must decide.
        selection.explained_bits / total_bits.max(f64::MIN_POSITIVE)
    } else {
        let anywhere = share(&attested_anywhere);
        // Scattered copies prove less than one window that holds them together.
        let together = picks
            .iter()
            .map(|pick| share(&|atom| pick.attests(index, analysis, atom)))
            .fold(0.0, f64::max);
        0.5 * (anywhere + together)
    };
    // Records of the requested day are evidence whatever else was asked.
    let on_day = picks
        .iter()
        .any(|pick| pick.matches.iter().any(|m| m.dated));
    // Larger corpora state more of any query by accident.
    let chance = CHANCE_PER_BIT * (corpus_chars + 1.0).log2();
    let confidence = confidence.max(if on_day { chance } else { 0.0 });
    let has_unknown = analysis
        .atoms
        .iter()
        .any(|atom| is_unknown(index, query, analysis, atom));
    let verdict = if picks.is_empty() || has_unknown || confidence < chance {
        Verdict::Abstain
    } else if confidence < (GROUNDED_FACTOR * chance).min(1.0) {
        Verdict::Partial
    } else {
        Verdict::Grounded
    };
    let missing = weighted
        .iter()
        .filter(|(atom, _)| !attested_anywhere(atom))
        .map(|(atom, _)| query[analysis.folded.to_source(&atom.range)].to_owned())
        .take(MAX_MISSING)
        .collect();
    Coverage {
        verdict,
        confidence,
        total_bits,
        explained_bits: selection.explained_bits,
        missing,
    }
}

/// Weighs an atom by length and by its code length in excess of common words.
fn atom_weight(chars: usize, occurrences: usize, corpus_chars: f64) -> f64 {
    let longest = (corpus_chars + 1.0).log2();
    let excess = (1.0 - COMMON_SHARE) * longest - (occurrences as f64 + 1.0).log2();
    chars as f64 * excess
}

/// Checks for a name or identifier that the corpus never recorded.
///
/// Evidence about a different entity must not answer for it, however much of
/// the surrounding phrasing is on record.
fn is_unknown(index: &SpanIndex, query: &str, analysis: &QueryAnalysis, atom: &Atom) -> bool {
    if analysis.is_date(&atom.range) {
        return false;
    }
    let mostly_unknown = || {
        let text = &analysis.folded.text[atom.range.clone()];
        index.model.longest_known_run(text) * 5 < atom.chars * 3
    };
    match atom.kind {
        AtomKind::Kanji => false,
        AtomKind::Katakana => atom.chars >= 4 && mostly_unknown(),
        AtomKind::Word => {
            atom.chars >= 6
                && is_identifier(query, &analysis.folded.to_source(&atom.range))
                && mostly_unknown()
        }
    }
}

/// Checks for digits, underscores, or capitals other than a sentence-initial one.
fn is_identifier(query: &str, range: &Range<usize>) -> bool {
    let opens_sentence = query[..range.start]
        .trim_end()
        .chars()
        .next_back()
        .is_none_or(|c| matches!(c, '.' | '!' | '?' | ':' | '。' | '！' | '？'));
    query[range.clone()].char_indices().any(|(at, c)| {
        c.is_numeric() || c == '_' || (c.is_uppercase() && !(at == 0 && opens_sentence))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentence_capitals_are_not_identifiers() {
        let query = "Describe the Barcelona trip. Explain qx_9317";
        let check = |needle: &str| {
            let at = query.find(needle).unwrap();
            is_identifier(query, &(at..at + needle.len()))
        };
        assert!(!check("Describe"));
        assert!(!check("Explain"));
        assert!(check("Barcelona"));
        assert!(check("qx_9317"));
        assert!(!check("trip"));
    }

    #[test]
    fn common_words_weigh_nothing() {
        let corpus = 30_000.0;
        assert!(atom_weight(3, 1_500, corpus) <= 0.0);
        assert!(atom_weight(7, 2, corpus) > 0.0);
        assert!(atom_weight(7, 0, corpus) > atom_weight(7, 2, corpus));
    }
}
