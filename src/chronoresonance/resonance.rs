//! Temporal resonance scoring: lexical, cross-script, causal, and recency.

use std::collections::{BTreeMap, BTreeSet};

use super::date::{mentions, CalendarDate};
use super::extract::Slot;
use super::ledger::StateUpdate;
use super::{IndexedTurn, RankOptions};
use crate::fact::Day;
use crate::text_norm::{content_stems, is_hiragana, light_stem};

const CONCEPT_WEIGHT: f64 = 0.6;
const SLOT_BOOST: f64 = 1.0;
const DATE_BOOST: f64 = 2.0;
const ADJACENT_SHARE: f64 = 0.25;
const CHAIN_SHARE: f64 = 0.3;
const CURRENT_BOOST: f64 = 1.25;
const SUPERSEDED_DAMPING: f64 = 0.6;
/// Recency weight applied when a query asks about the present.
const PRESENT_RECENCY_WEIGHT: f64 = 0.7;

/// A language-neutral topic linking English words and Japanese substrings.
struct Concept {
    english: &'static [&'static str],
    japanese: &'static [&'static str],
    slot: Option<Slot>,
}

const CONCEPTS: &[Concept] = &[
    Concept {
        english: &[
            "live",
            "living",
            "lived",
            "move",
            "moved",
            "relocate",
            "relocated",
            "reside",
            "home",
            "city",
            "address",
        ],
        japanese: &["住", "引っ越", "移住", "在住"],
        slot: Some(Slot::Location),
    },
    Concept {
        english: &[
            "work",
            "job",
            "career",
            "company",
            "office",
            "employer",
            "employed",
            "occupation",
        ],
        japanese: &["仕事", "働", "職業", "職場", "勤務", "会社", "就職", "転職"],
        slot: Some(Slot::Occupation),
    },
    Concept {
        english: &[
            "study",
            "studying",
            "school",
            "college",
            "university",
            "degree",
            "major",
            "graduate",
            "graduated",
        ],
        japanese: &["勉強", "学校", "大学", "卒業", "専攻", "学位"],
        slot: Some(Slot::Education),
    },
    Concept {
        english: &[
            "married",
            "marriage",
            "wedding",
            "partner",
            "husband",
            "wife",
            "single",
            "divorced",
            "engaged",
            "relationship",
        ],
        japanese: &["結婚", "離婚", "婚約", "独身", "恋人", "旦那"],
        slot: Some(Slot::Relationship),
    },
    Concept {
        english: &["dog", "dogs", "puppy", "pet", "pets"],
        japanese: &["犬", "ペット"],
        slot: Some(Slot::FamilyPets),
    },
    Concept {
        english: &["cat", "cats", "kitten", "pet", "pets"],
        japanese: &["猫", "ペット"],
        slot: Some(Slot::FamilyPets),
    },
    Concept {
        english: &[
            "family", "children", "child", "kids", "daughter", "son", "sister", "brother",
            "mother", "father",
        ],
        japanese: &["家族", "子供", "子ども", "娘", "息子", "兄弟", "姉妹"],
        slot: Some(Slot::FamilyPets),
    },
    Concept {
        english: &[
            "like",
            "love",
            "favorite",
            "favourite",
            "prefer",
            "enjoy",
            "hobby",
            "hobbies",
            "recommend",
        ],
        japanese: &["好き", "趣味", "お気に入り", "好み", "おすすめ"],
        slot: Some(Slot::Preference),
    },
    Concept {
        english: &["food", "eat", "restaurant", "cooking", "dinner", "lunch"],
        japanese: &["食べ", "料理", "レストラン", "ご飯"],
        slot: None,
    },
    Concept {
        english: &["book", "read", "novel", "movie", "film", "watch"],
        japanese: &["読書", "読ん", "小説", "映画", "観た"],
        slot: Some(Slot::Possession),
    },
    Concept {
        english: &["music", "song", "concert", "band"],
        japanese: &["音楽", "歌", "コンサート", "ライブ"],
        slot: None,
    },
    Concept {
        english: &["travel", "trip", "visit", "visited", "vacation"],
        japanese: &["旅行", "訪れ", "出張"],
        slot: Some(Slot::Event),
    },
    Concept {
        english: &["birthday", "anniversary"],
        japanese: &["誕生日", "記念日"],
        slot: Some(Slot::Event),
    },
    Concept {
        english: &[
            "health", "doctor", "hospital", "sick", "allergy", "allergic",
        ],
        japanese: &["病院", "健康", "アレルギー"],
        slot: None,
    },
    Concept {
        english: &["run", "running", "marathon", "gym", "exercise"],
        japanese: &["走", "マラソン", "運動", "ジム"],
        slot: None,
    },
    Concept {
        english: &["buy", "bought", "purchase", "own"],
        japanese: &["買", "購入", "所有"],
        slot: Some(Slot::Possession),
    },
];

/// Script-independent features of one text.
#[derive(Clone, Debug, Default)]
pub(super) struct Features {
    pub terms: BTreeSet<String>,
    pub concepts: u32,
}

fn half_width(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '！'..='～' => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
            _ => c,
        })
        .collect()
}

fn ascii_words(lower: &str) -> impl Iterator<Item = &str> {
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
}

pub(super) fn features(text: &str) -> Features {
    let text = half_width(text);
    // Kana-only grams are mostly inflections and would match unrelated text.
    let terms = content_stems(&text)
        .into_iter()
        .filter(|term| !term.chars().all(is_hiragana))
        .collect();
    let lower = text.to_ascii_lowercase();
    let words: BTreeSet<String> = ascii_words(&lower).map(light_stem).collect();
    let mut concepts = 0;
    for (index, concept) in CONCEPTS.iter().enumerate() {
        if concept.japanese.iter().any(|j| text.contains(j))
            || concept
                .english
                .iter()
                .any(|e| words.contains(&light_stem(e)))
        {
            concepts |= 1 << index;
        }
    }
    Features { terms, concepts }
}

/// What a query is asking about, beyond its words.
pub(super) struct Query {
    pub features: Features,
    pub slots: u16,
    lower: String,
    windows: Vec<(Day, Day)>,
    asks_present: bool,
    asks_past: bool,
}

impl Query {
    pub fn new(text: &str, reference: Option<Day>) -> Self {
        let features = features(text);
        let lower = half_width(text).to_ascii_lowercase();
        let mut slots = CONCEPTS
            .iter()
            .enumerate()
            .filter(|(index, _)| features.concepts & (1 << index) != 0)
            .filter_map(|(_, concept)| concept.slot)
            .fold(0, |mask, slot| mask | slot.mask());
        let has_word = |needle: &str| ascii_words(&lower).any(|w| w == needle);
        if has_word("when") || lower.contains("いつ") {
            slots |= Slot::Event.mask();
        }
        let asks_present = [
            "now",
            "current",
            "currently",
            "latest",
            "recent",
            "recently",
        ]
        .iter()
        .any(|w| has_word(w))
            || ["今は", "今の", "今どこ", "現在", "最近", "最新"]
                .iter()
                .any(|w| lower.contains(w));
        let asks_past = ["previously", "before", "formerly", "originally"]
            .iter()
            .any(|w| has_word(w))
            || ["used to", "以前", "昔", "前は", "かつて"]
                .iter()
                .any(|w| lower.contains(w));
        let windows = mentions(text, reference)
            .iter()
            .map(|m| m.date.range())
            .collect();
        Self {
            features,
            slots,
            lower,
            windows,
            asks_present,
            asks_past,
        }
    }

    /// Reports whether the query names `speaker`.
    pub fn names(&self, speaker: &str) -> bool {
        let name = speaker.to_ascii_lowercase();
        if name.is_empty() {
            false
        } else if name.is_ascii() {
            ascii_words(&name).all(|part| ascii_words(&self.lower).any(|w| w == part))
                && ascii_words(&name).next().is_some()
        } else {
            self.lower.contains(&name)
        }
    }

    fn in_window(&self, order: Option<Day>, dates: &[CalendarDate]) -> bool {
        self.windows.iter().any(|&(from, to)| {
            order.is_some_and(|day| (from..=to).contains(&day))
                || dates.iter().any(|date| {
                    let (start, end) = date.range();
                    start <= to && from <= end
                })
        })
    }
}

/// Inverse document frequency that stays positive for ubiquitous features.
fn idf(total: usize, frequency: usize) -> f64 {
    (1.0 + (total as f64 - frequency as f64 + 0.5) / (frequency as f64 + 0.5)).ln()
}

pub(super) struct Score {
    pub turn: usize,
    pub score: f64,
    pub relevance: f64,
    pub temporal: f64,
}

/// Scores visible turns, best first; turns without any relevance are omitted.
pub(super) fn score(
    turns: &[IndexedTurn],
    updates: &[StateUpdate],
    query: &Query,
    reference: Option<Day>,
    options: &RankOptions,
) -> Vec<Score> {
    let visible: Vec<bool> = turns
        .iter()
        .map(|t| !matches!((options.as_of, t.order), (Some(limit), Some(day)) if day > limit))
        .collect();
    let total = visible.iter().filter(|&&v| v).count();
    let seen = || {
        turns
            .iter()
            .zip(&visible)
            .filter(|(_, &v)| v)
            .map(|(t, _)| t)
    };

    let term_weights: BTreeMap<&str, f64> = query
        .features
        .terms
        .iter()
        .map(|term| {
            let frequency = seen().filter(|t| t.features.terms.contains(term)).count();
            (term.as_str(), idf(total, frequency))
        })
        .collect();
    let concept_weights: Vec<(u32, f64)> = (0..CONCEPTS.len())
        .map(|index| 1_u32 << index)
        .filter(|bit| query.features.concepts & bit != 0)
        .map(|bit| {
            let frequency = seen().filter(|t| t.features.concepts & bit != 0).count();
            (bit, CONCEPT_WEIGHT * idf(total, frequency))
        })
        .collect();

    let direct: Vec<f64> = turns
        .iter()
        .zip(&visible)
        .map(|(turn, &visible)| {
            if !visible {
                return 0.0;
            }
            let mut sum = 0.0;
            for (term, weight) in &term_weights {
                if turn.features.terms.contains(*term) {
                    sum += weight;
                }
            }
            for (bit, weight) in &concept_weights {
                if turn.features.concepts & bit != 0 {
                    sum += weight;
                }
            }
            if turn.slots & query.slots != 0 {
                sum += SLOT_BOOST;
            }
            if query.in_window(turn.order, &turn.dates) {
                sum += DATE_BOOST;
            }
            if sum > 0.0 && query.names(&turn.speaker) {
                sum += SLOT_BOOST / 2.0;
            }
            sum
        })
        .collect();

    // Exchange partners share part of each other's evidence.
    let mut relevance = direct.clone();
    for (index, turn) in turns.iter().enumerate() {
        if visible[index] {
            let neighbor = [turn.previous, turn.next]
                .into_iter()
                .flatten()
                .filter(|&n| visible[n])
                .map(|n| direct[n])
                .fold(0.0, f64::max);
            relevance[index] += ADJACENT_SHARE * neighbor;
        }
    }

    // Versions of one state resonate with each other.
    let mut standing = vec![1.0_f64; turns.len()];
    for update in updates {
        let strongest = update
            .versions
            .iter()
            .map(|v| direct[v.turn])
            .fold(0.0, f64::max);
        let asked = query.slots & update.slot.mask() != 0;
        for (position, version) in update.versions.iter().enumerate() {
            relevance[version.turn] += CHAIN_SHARE * (strongest - direct[version.turn]);
            if asked {
                let current = position + 1 == update.versions.len();
                standing[version.turn] = match (current, query.asks_past) {
                    (true, false) => CURRENT_BOOST,
                    (false, false) => SUPERSEDED_DAMPING,
                    (false, true) => CURRENT_BOOST,
                    (true, true) => 1.0,
                };
            }
        }
    }

    let weight = if query.asks_past || !query.windows.is_empty() {
        0.0
    } else if query.asks_present {
        options.recency_weight.max(PRESENT_RECENCY_WEIGHT)
    } else {
        options.recency_weight
    };
    let weight = if weight.is_finite() {
        weight.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let half_life = f64::from(options.half_life_days.max(1));

    let mut scores: Vec<Score> = turns
        .iter()
        .enumerate()
        .filter(|&(index, _)| visible[index] && relevance[index] > 0.0)
        .map(|(index, turn)| {
            // Rational decay keeps scores reproducible across math libraries.
            let decay = match (reference, turn.order) {
                (Some(now), Some(day)) => {
                    half_life / (half_life + now.saturating_sub(day).max(0) as f64)
                }
                _ => 0.0,
            };
            let temporal = 1.0 - weight + weight * decay;
            Score {
                turn: index,
                score: relevance[index] * standing[index] * temporal,
                relevance: relevance[index],
                temporal,
            }
        })
        .collect();
    scores.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| turns[b.turn].order.cmp(&turns[a.turn].order))
            .then_with(|| a.turn.cmp(&b.turn))
    });
    scores
}

/// Selects the update chains relevant to a query, most relevant first.
pub(super) fn relevant_updates<'a>(
    updates: &'a [StateUpdate],
    query: &Query,
) -> Vec<&'a StateUpdate> {
    let named = updates.iter().any(|u| query.names(&u.speaker));
    let mut selected: Vec<(bool, usize, &StateUpdate)> = updates
        .iter()
        .filter(|u| !named || query.names(&u.speaker))
        .filter_map(|update| {
            let asked = query.slots & update.slot.mask() != 0;
            let mentioned = update
                .versions
                .iter()
                .any(|v| !features(&v.value).terms.is_disjoint(&query.features.terms));
            let latest = update.current()?.turn;
            (asked || mentioned).then_some((asked, latest, update))
        })
        .collect();
    selected.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    selected.into_iter().map(|(_, _, u)| u).collect()
}
