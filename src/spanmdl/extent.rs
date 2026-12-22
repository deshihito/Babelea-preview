//! Verbatim extents around a matched range, from clause to whole record.

use super::Granularity;
use std::ops::Range;

pub(super) fn char_before(text: &str, at: usize) -> Option<char> {
    text[..at].chars().next_back()
}

pub(super) fn char_after(text: &str, at: usize) -> Option<char> {
    text[at..].chars().next()
}

/// Shrinks `range` past whitespace at both edges.
pub(super) fn trim(text: &str, range: Range<usize>) -> Range<usize> {
    let slice = &text[range.clone()];
    let start = range.start + (slice.len() - slice.trim_start().len());
    start..start + slice.trim().len()
}

fn ends_word(rest: &str) -> bool {
    rest.chars().next().is_none_or(char::is_whitespace)
}

fn ends_sentence(c: char, rest: &str) -> bool {
    match c {
        '\n' | '。' | '！' | '？' => true,
        // A bare ASCII stop also occurs in `1.5`, `foo.rs`, and `a?b`.
        '.' | '!' | '?' => ends_word(rest),
        _ => false,
    }
}

fn ends_clause(c: char, rest: &str) -> bool {
    match c {
        '、' | '，' | '；' | '：' => true,
        ',' | ';' | ':' => ends_word(rest),
        _ => ends_sentence(c, rest),
    }
}

fn ends_paragraph(c: char, rest: &str) -> bool {
    c == '\n'
        && rest
            .chars()
            .find(|c| !matches!(c, ' ' | '\t' | '\r'))
            .is_none_or(|c| c == '\n')
}

/// Grows `focus` to the nearest breaks on both sides.
fn grow(text: &str, focus: &Range<usize>, is_break: fn(char, &str) -> bool) -> Range<usize> {
    let start = text[..focus.start]
        .char_indices()
        .rev()
        .map(|(at, c)| (at + c.len_utf8(), c))
        .find(|&(after, c)| is_break(c, &text[after..]))
        .map_or(0, |(after, _)| after);
    let start = (start + closers(&text[start..])).min(focus.start);
    // Start at the last focused char, which may itself close the unit.
    let tail = char_before(text, focus.end)
        .map_or(focus.end, |c| focus.end - c.len_utf8())
        .max(focus.start);
    let end = text[tail..]
        .char_indices()
        .map(|(at, c)| (tail + at + c.len_utf8(), c))
        .find(|&(after, c)| is_break(c, &text[after..]))
        .map_or(text.len(), |(after, _)| after);
    start..end + closers(&text[end..])
}

/// Measures leading closing quotes, which belong to the unit before them.
fn closers(text: &str) -> usize {
    text.chars()
        .take_while(|c| matches!(c, '」' | '』' | '）' | '】' | '”'))
        .map(char::len_utf8)
        .sum()
}

/// Returns the trimmed extent of `focus` at one granularity.
pub(super) fn at(text: &str, focus: &Range<usize>, granularity: Granularity) -> Range<usize> {
    let range = match granularity {
        Granularity::Window => focus.clone(),
        Granularity::Clause => grow(text, focus, ends_clause),
        Granularity::Sentence => grow(text, focus, ends_sentence),
        Granularity::Line => grow(text, focus, |c, _| c == '\n'),
        Granularity::Paragraph => grow(text, focus, ends_paragraph),
        Granularity::Record => 0..text.len(),
    };
    trim(text, range)
}

/// Finds the widest window around `focus` inside `bounds` that `fits` accepts.
///
/// Returns `None` when nothing beyond the focus itself fits, because echoing
/// the query back carries no evidence.
pub(super) fn widest_window(
    text: &str,
    bounds: &Range<usize>,
    focus: &Range<usize>,
    mut fits: impl FnMut(&Range<usize>) -> bool,
) -> Option<Range<usize>> {
    let before: Vec<usize> = text[bounds.start..focus.start]
        .char_indices()
        .rev()
        .map(|(at, _)| bounds.start + at)
        .collect();
    let after: Vec<usize> = text[focus.end..bounds.end]
        .char_indices()
        .map(|(at, c)| focus.end + at + c.len_utf8())
        .collect();
    let window = |radius: usize| {
        let pick = |edges: &[usize], default| {
            radius
                .min(edges.len())
                .checked_sub(1)
                .map_or(default, |at| edges[at])
        };
        let range = pick(&before, focus.start)..pick(&after, focus.end);
        trim(text, snap_to_words(text, range, focus))
    };
    let (mut low, mut high) = (0, before.len().max(after.len()));
    while low < high {
        let middle = (low + high).div_ceil(2);
        if fits(&window(middle)) {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    let best = window(low);
    (low > 0 && best.len() > focus.len() && fits(&best)).then_some(best)
}

/// Pulls cut edges inward so no ASCII word outside `focus` is split.
fn snap_to_words(text: &str, range: Range<usize>, focus: &Range<usize>) -> Range<usize> {
    let word = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric());
    let Range { mut start, mut end } = range;
    if word(char_before(text, start)) {
        while start < focus.start && word(char_after(text, start)) {
            start += 1;
        }
    }
    if word(char_after(text, end)) {
        while end > focus.end && word(char_before(text, end)) {
            end -= 1;
        }
    }
    start..end
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slice<'a>(text: &'a str, needle: &str, granularity: Granularity) -> &'a str {
        let start = text.find(needle).unwrap();
        &text[at(text, &(start..start + needle.len()), granularity)]
    }

    #[test]
    fn granularities_nest_around_the_focus() {
        let text = "Intro.\n\nUse v1.5 here, then port 9317 opens. Next one.\nTail line\n\nEnd";
        assert_eq!(
            slice(text, "9317", Granularity::Clause),
            "then port 9317 opens."
        );
        assert_eq!(
            slice(text, "9317", Granularity::Sentence),
            "Use v1.5 here, then port 9317 opens."
        );
        assert_eq!(
            slice(text, "9317", Granularity::Line),
            "Use v1.5 here, then port 9317 opens. Next one."
        );
        assert!(slice(text, "9317", Granularity::Paragraph).ends_with("Tail line"));
        assert_eq!(slice(text, "9317", Granularity::Record), text);
    }

    #[test]
    fn japanese_sentences_keep_their_closing_quote() {
        let text = "彼は「港は九番です。」と言った。次の文。";
        assert_eq!(
            slice(text, "九番", Granularity::Sentence),
            "彼は「港は九番です。」"
        );
        assert_eq!(slice(text, "と言", Granularity::Sentence), "と言った。");
    }

    #[test]
    fn windows_respect_the_limit_and_word_edges() {
        let text = "alpha bravo charlie delta echo foxtrot golf";
        let focus = 20..25;
        let window = widest_window(text, &(0..text.len()), &focus, |r| r.len() <= 20).unwrap();
        assert!(window.len() <= 20 && window.start <= 20 && window.end >= 25);
        assert!(text[window]
            .split(' ')
            .all(|word| text.split(' ').any(|whole| whole == word)));
        assert_eq!(
            widest_window(text, &(0..text.len()), &focus, |r| r.len() <= 5),
            None
        );
    }
}
