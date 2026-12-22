//! Exact token-budget packing of state updates and ranked evidence.

use super::resonance::Score;
use super::IndexedTurn;
use crate::tokenizer::Tokenizer;

const STATE_HEADER: &str = "[State Updates]";
const EVIDENCE_HEADER: &str = "[Evidence]";
/// Token allowance for tokenizers whose counts are not additive across lines.
const BOUNDARY_SLACK: usize = 2;
/// Consecutive candidates that may overflow before packing stops.
const MAX_MISSES: usize = 64;

pub(super) struct Packed {
    pub text: String,
    pub total_tokens: usize,
    pub state_lines: Vec<String>,
    /// Positions into the ranking, in rendered order.
    pub selected: Vec<usize>,
}

fn render(lines: &[String], turns: &[IndexedTurn], scores: &[Score], selected: &[usize]) -> String {
    let mut text = String::new();
    let mut push = |line: &str| {
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(line);
    };
    if !lines.is_empty() {
        push(STATE_HEADER);
        lines.iter().for_each(|line| push(line));
        if !selected.is_empty() {
            push(EVIDENCE_HEADER);
        }
    }
    for &position in selected {
        push(&turns[scores[position].turn].line);
    }
    text
}

fn count<T: Tokenizer + ?Sized>(tokenizer: &T, text: &str) -> usize {
    if text.is_empty() {
        0
    } else {
        tokenizer.encode_text(text).len()
    }
}

/// Fills the budget greedily, measuring the whole rendered text on every step.
pub(super) fn pack<T: Tokenizer + ?Sized>(
    turns: &[IndexedTurn],
    scores: &[Score],
    candidate_lines: impl Iterator<Item = String>,
    tokenizer: &T,
    budget: usize,
    max_state_lines: usize,
    max_state_tokens: usize,
) -> Packed {
    let mut lines = Vec::new();
    let mut text = String::new();
    let mut total = 0;
    for line in candidate_lines {
        if lines.len() >= max_state_lines {
            break;
        }
        lines.push(line);
        let candidate = render(&lines, turns, scores, &[]);
        let cost = count(tokenizer, &candidate);
        if cost <= budget.min(max_state_tokens) {
            text = candidate;
            total = cost;
        } else {
            lines.pop();
        }
    }

    let mut selected: Vec<usize> = Vec::new();
    let mut misses = 0;
    for position in 0..scores.len() {
        if total >= budget || misses >= MAX_MISSES {
            break;
        }
        let turn = &turns[scores[position].turn];
        if count(tokenizer, &turn.line) > budget - total + BOUNDARY_SLACK {
            misses += 1;
            continue;
        }
        let chronology = |p: &usize| (turns[scores[*p].turn].order, scores[*p].turn);
        let mut next = selected.clone();
        let at = next.partition_point(|p| chronology(p) < chronology(&position));
        next.insert(at, position);
        let candidate = render(&lines, turns, scores, &next);
        let cost = count(tokenizer, &candidate);
        if cost <= budget {
            selected = next;
            text = candidate;
            total = cost;
            misses = 0;
        } else {
            misses += 1;
        }
    }
    Packed {
        text,
        total_tokens: total,
        state_lines: lines,
        selected,
    }
}
