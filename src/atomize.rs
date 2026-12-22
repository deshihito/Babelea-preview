//! Sentence-level atomizer.
//!
//! Splits source text at sentence terminators (`。`, `．`, `.`, `!`,
//! `?`) and newlines. Consecutive terminators count as one boundary.
//! Each produced [`RawFact`] keeps the byte span of its (trimmed)
//! statement in the source, so the verbatim origin is always
//! recoverable. Empty and whitespace-only pieces are dropped.
//!
//! Draft rule: this is a purely mechanical split — one sentence is one
//! fact. Sentences containing several claims are not split further
//! (that is the LLM atomizer's job, behind the same trait).

use crate::ingest::{Atomizer, RawFact};

pub struct SentenceAtomizer;

fn is_terminator(c: char) -> bool {
    matches!(c, '。' | '．' | '.' | '!' | '?' | '！' | '？')
}

/// Whether `rest` starts with a range operator (`..` or `..=`) between two operands, as in `0..10`
/// or `0..=10`. `prev` is the character before it.
fn range_operator(prev: Option<char>, rest: &str) -> bool {
    let operand = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let Some(tail) = rest.strip_prefix("..") else {
        return false;
    };
    let tail = tail.strip_prefix('=').unwrap_or(tail);
    prev.is_some_and(operand) && tail.chars().next().is_some_and(operand)
}

/// Byte length of the dots at the start of `rest` that open a name, path or decimal (`.env`,
/// `../lib`, `.5`) instead of ending a sentence. `prev` is the character before them.
fn leading_dots(prev: Option<char>, rest: &str) -> Option<usize> {
    let dots = rest.len() - rest.trim_start_matches('.').len();
    let next = rest[dots..].chars().next()?;
    let opens_token = match prev {
        None => true,
        Some(p) if p.is_ascii() => !p.is_ascii_alphanumeric() && !matches!(p, '_' | ')' | ']' | '}'),
        Some(p) if !p.is_alphanumeric() => true,
        // Japanese text puts no space before the name. After a particle the dot opens it
        // (`設定は.envに書く`, `係数は.5`); after a sentence-ending kana it is a full stop
        // (`です.npmを使う`).
        Some(p) if "はがをにのとへでもや".contains(p) => true,
        Some(p) => next.is_ascii_lowercase() && !"すたるいだうんねよか".contains(p),
    };
    let continues = match dots {
        1 => next.is_ascii_alphanumeric() || matches!(next, '_' | '/' | '\\'),
        2 => matches!(next, '/' | '\\'),
        _ => false,
    };
    (opens_token && continues).then_some(dots)
}

impl SentenceAtomizer {
    fn push_fact(out: &mut Vec<RawFact>, source: &str, start: usize, end: usize) {
        // A byte order mark (U+FEFF) is not text, but `str::trim` keeps it: it is not whitespace.
        let blank = |c: char| c.is_whitespace() || c == '\u{FEFF}';
        let slice = &source[start..end];
        let trimmed = slice.trim_matches(blank);
        if trimmed.is_empty() {
            return;
        }
        let lead = slice.len() - slice.trim_start_matches(blank).len();
        let span_start = start + lead;
        out.push(RawFact {
            statement: trimmed.to_string(),
            source_span: (span_start, span_start + trimmed.len()),
            aliases: Vec::new(),
            title: None,
            ..Default::default()
        });
    }
}

impl Atomizer for SentenceAtomizer {
    fn atomize(&self, source: &str) -> Vec<RawFact> {
        let mut out = Vec::new();
        let mut sentence_start: Option<usize> = None;
        let mut prev_char: Option<char> = None;
        let mut chars = source.char_indices().peekable();

        while let Some((b, c)) = chars.next() {
            if sentence_start.is_none() && !c.is_whitespace() {
                sentence_start = Some(b);
            }
            let is_decimal_or_version_dot = c == '.'
                && prev_char.is_some_and(|p| p.is_ascii_alphanumeric() || p == '_')
                && chars
                    .peek()
                    .is_some_and(|&(_, nc)| nc.is_ascii_alphanumeric() || nc == '_');
            if c == '.' && !is_decimal_or_version_dot {
                if let Some(dots) = leading_dots(prev_char, &source[b..]) {
                    for _ in 1..dots {
                        chars.next();
                    }
                    prev_char = Some(c);
                    continue;
                }
            }
            // `\r\n`, `\n` and a lone `\r` (classic Mac OS) all end a line.
            if c == '\n' || c == '\r' {
                if let Some(s) = sentence_start.take() {
                    Self::push_fact(&mut out, source, s, b);
                }
                prev_char = Some(c);
            } else if c == '.' && range_operator(prev_char, &source[b..]) {
                chars.next();
                prev_char = Some('.');
            } else if is_terminator(c) && !is_decimal_or_version_dot {
                // Consume the run of terminators as one boundary.
                let mut end = b + c.len_utf8();
                let mut last_c = c;
                while let Some(&(nb, nc)) = chars.peek() {
                    if is_terminator(nc) {
                        chars.next();
                        end = nb + nc.len_utf8();
                        last_c = nc;
                    } else {
                        break;
                    }
                }
                if let Some(s) = sentence_start.take() {
                    Self::push_fact(&mut out, source, s, end);
                }
                prev_char = Some(last_c);
            } else {
                prev_char = Some(c);
            }
        }
        if let Some(s) = sentence_start.take() {
            Self::push_fact(&mut out, source, s, source.len());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::Atomizer;

    #[test]
    fn splits_english_and_japanese_sentences() {
        let src = "Alice likes tea. Bob works hard!\nCarol studies rust";
        let facts = SentenceAtomizer.atomize(src);
        let stmts: Vec<&str> = facts.iter().map(|f| f.statement.as_str()).collect();
        assert_eq!(
            stmts,
            ["Alice likes tea.", "Bob works hard!", "Carol studies rust"]
        );
        // Spans slice back to exactly the statements.
        for f in &facts {
            assert_eq!(&src[f.source_span.0..f.source_span.1], f.statement);
        }

        let ja = "田中さんは行った。次は京都だ．本当か？";
        let facts = SentenceAtomizer.atomize(ja);
        let stmts: Vec<&str> = facts.iter().map(|f| f.statement.as_str()).collect();
        assert_eq!(stmts, ["田中さんは行った。", "次は京都だ．", "本当か？"]);
        for f in &facts {
            assert_eq!(&ja[f.source_span.0..f.source_span.1], f.statement);
        }
    }

    #[test]
    fn a_lone_carriage_return_ends_a_line() {
        let src = "First line\rSecond line.\r\nThird line";
        let facts = SentenceAtomizer.atomize(src);
        let stmts: Vec<&str> = facts.iter().map(|f| f.statement.as_str()).collect();
        assert_eq!(stmts, ["First line", "Second line.", "Third line"]);
        for f in &facts {
            assert_eq!(&src[f.source_span.0..f.source_span.1], f.statement);
        }
    }

    #[test]
    fn skips_blank_lines_and_groups_terminators() {
        let src = "\n\nFirst!!\n\n\nSecond。\n";
        let facts = SentenceAtomizer.atomize(src);
        let stmts: Vec<&str> = facts.iter().map(|f| f.statement.as_str()).collect();
        assert_eq!(stmts, ["First!!", "Second。"]);
    }

    #[test]
    fn a_range_operator_does_not_split() {
        let src = "Scan 0..10 and 0..=10 over a..b. Stop.. Done.";
        let facts = SentenceAtomizer.atomize(src);
        let stmts: Vec<&str> = facts.iter().map(|f| f.statement.as_str()).collect();
        assert_eq!(stmts, ["Scan 0..10 and 0..=10 over a..b.", "Stop..", "Done."]);
        for f in &facts {
            assert_eq!(&src[f.source_span.0..f.source_span.1], f.statement);
        }
    }

    #[test]
    fn leading_dot_of_a_name_path_or_decimal_does_not_split() {
        for (src, want) in [
            (
                ".gitignore is tracked. Open .env, (.bpack) and \".bmem\".",
                vec![".gitignore is tracked.", "Open .env, (.bpack) and \".bmem\"."],
            ),
            (
                "Copy ~/.ssh/config to ./keys or ../../keys. Done.",
                vec!["Copy ~/.ssh/config to ./keys or ../../keys.", "Done."],
            ),
            (
                "Set alpha=.5 and offset -.25 ms. Next.",
                vec!["Set alpha=.5 and offset -.25 ms.", "Next."],
            ),
            (
                "設定は.envに書く。拡張子「.mdx」も可。",
                vec!["設定は.envに書く。", "拡張子「.mdx」も可。"],
            ),
            ("Wait ... what? No.", vec!["Wait ...", "what?", "No."]),
            ("終わりです.次は京都。", vec!["終わりです.", "次は京都。"]),
            ("終わりです.2026年に改定。", vec!["終わりです.", "2026年に改定。"]),
            ("先月実施.2026年に改定。", vec!["先月実施.", "2026年に改定。"]),
            ("準備します.npmを使う。", vec!["準備します.", "npmを使う。"]),
            ("係数は.5とする。", vec!["係数は.5とする。"]),
            ("設定は.NETに従う。", vec!["設定は.NETに従う。"]),
            ("環境変数.envを読む。", vec!["環境変数.envを読む。"]),
        ] {
            let facts = SentenceAtomizer.atomize(src);
            let got: Vec<&str> = facts.iter().map(|f| f.statement.as_str()).collect();
            assert_eq!(got, want);
            for f in &facts {
                assert_eq!(&src[f.source_span.0..f.source_span.1], f.statement);
            }
        }
    }

    #[test]
    fn byte_order_marks_are_not_part_of_a_statement() {
        let src = "\u{FEFF}.gitignore excludes target/. Next line.\u{FEFF}";
        let facts = SentenceAtomizer.atomize(src);
        let stmts: Vec<&str> = facts.iter().map(|f| f.statement.as_str()).collect();
        assert_eq!(stmts, [".gitignore excludes target/.", "Next line."]);
        for f in &facts {
            assert_eq!(&src[f.source_span.0..f.source_span.1], f.statement);
        }
        assert!(SentenceAtomizer.atomize("\u{FEFF}  \u{FEFF}").is_empty());
    }

    #[test]
    fn empty_source_yields_nothing() {
        assert!(SentenceAtomizer.atomize("  \n \n").is_empty());
        assert!(SentenceAtomizer.atomize("").is_empty());
    }

    #[test]
    fn issue_74_splits_fullwidth_bang_question_and_preserves_decimals_versions() {
        let ja = "本当ですか？すごい！次の文です。";
        let facts = SentenceAtomizer.atomize(ja);
        let stmts: Vec<&str> = facts.iter().map(|f| f.statement.as_str()).collect();
        assert_eq!(stmts, ["本当ですか？", "すごい！", "次の文です。"]);
        for f in &facts {
            assert_eq!(&ja[f.source_span.0..f.source_span.1], f.statement);
        }

        let ver = "Release v0.8.1 cuts latency to 3.5 ms. Next sentence!";
        let facts2 = SentenceAtomizer.atomize(ver);
        let stmts2: Vec<&str> = facts2.iter().map(|f| f.statement.as_str()).collect();
        assert_eq!(
            stmts2,
            ["Release v0.8.1 cuts latency to 3.5 ms.", "Next sentence!"]
        );
        for f in &facts2 {
            assert_eq!(&ver[f.source_span.0..f.source_span.1], f.statement);
        }
    }
}

pub mod bfmi;
pub mod bwt_mem;
pub mod span_scope;
pub mod verbatim_proj;
pub mod lossless_dag;
