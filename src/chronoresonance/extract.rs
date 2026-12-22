//! Rule-based extraction of first-person EN/JA state statements.

use super::date::{mentions, CalendarDate};
use crate::fact::Day;

/// Longest state value kept, in characters.
const MAX_VALUE_CHARS: usize = 100;

/// Kind of world state a statement describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Slot {
    /// Place of residence.
    Location,
    /// Job or employer.
    Occupation,
    /// Studies and degrees.
    Education,
    /// Marital or partner status.
    Relationship,
    /// Family members and pets.
    FamilyPets,
    /// Likes, dislikes, and hobbies.
    Preference,
    /// Owned items and consumed media.
    Possession,
    /// Events and milestones.
    Event,
}

impl Slot {
    /// Returns the stable lowercase name used in state-update lines.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Location => "location",
            Self::Occupation => "occupation",
            Self::Education => "education",
            Self::Relationship => "relationship",
            Self::FamilyPets => "family_pets",
            Self::Preference => "preference",
            Self::Possession => "possession",
            Self::Event => "event",
        }
    }

    /// Reports whether a newer value replaces the older one.
    ///
    /// Other slots accumulate and never form update chains.
    pub const fn is_single_valued(self) -> bool {
        matches!(self, Self::Location | Self::Occupation | Self::Relationship)
    }

    pub(super) const fn mask(self) -> u16 {
        1 << self as u16
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Proposition {
    pub slot: Slot,
    pub value: String,
    /// Describes a past state, which must not replace a current one.
    pub historical: bool,
    pub event: Option<CalendarDate>,
}

/// Collapses control and line-separator characters into single spaces.
pub(super) fn single_line(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut pending_space = false;
    for ch in text.chars() {
        if ch.is_control() || ch.is_whitespace() || matches!(ch, '\u{2028}' | '\u{2029}') {
            pending_space = !out.is_empty();
        } else {
            if pending_space {
                out.push(' ');
                pending_space = false;
            }
            out.push(ch);
        }
    }
    out
}

// Order matters: specific markers precede the generic ones they overlap.
const ENGLISH_RULES: &[(Slot, &str, bool)] = &[
    (Slot::Location, "used to live in ", true),
    (Slot::Location, "was living in ", true),
    (Slot::Location, "lived in ", true),
    (Slot::Location, "have been living in ", false),
    (Slot::Location, "have lived in ", false),
    (Slot::Location, "living in ", false),
    (Slot::Location, "live in ", false),
    (Slot::Location, "based in ", false),
    (Slot::Location, "moved to ", false),
    (Slot::Location, "relocated to ", false),
    (Slot::Occupation, "used to work as ", true),
    (Slot::Occupation, "used to work at ", true),
    (Slot::Occupation, "used to work for ", true),
    (Slot::Occupation, "worked as ", true),
    (Slot::Occupation, "worked at ", true),
    (Slot::Occupation, "worked for ", true),
    (Slot::Occupation, "work as ", false),
    (Slot::Occupation, "work at ", false),
    (Slot::Occupation, "work for ", false),
    (Slot::Occupation, "working as ", false),
    (Slot::Occupation, "working at ", false),
    (Slot::Occupation, "working for ", false),
    (Slot::Occupation, "got a job as ", false),
    (Slot::Occupation, "got a job at ", false),
    (Slot::Occupation, "started working at ", false),
    (Slot::Occupation, "started working as ", false),
    (Slot::Occupation, "got hired at ", false),
    (Slot::Occupation, "employed by ", false),
    (Slot::Education, "studying ", false),
    (Slot::Education, "study ", false),
    (Slot::Education, "graduated with ", false),
    (Slot::Education, "graduated from ", false),
    (Slot::FamilyPets, "adopted ", false),
    (Slot::Preference, "really like ", false),
    (Slot::Preference, "really love ", false),
    (Slot::Preference, "like ", false),
    (Slot::Preference, "love ", false),
    (Slot::Preference, "prefer ", false),
    (Slot::Preference, "enjoy ", false),
    (Slot::Preference, "a fan of ", false),
    (Slot::Preference, "interested in ", false),
    (Slot::Preference, "into ", false),
    (Slot::Possession, "own ", false),
    (Slot::Possession, "bought ", false),
    (Slot::Possession, "purchased ", false),
    (Slot::Possession, "got a copy of ", false),
    (Slot::Possession, "finished reading ", false),
    (Slot::Possession, "read ", false),
    (Slot::Possession, "watched ", false),
    (Slot::Event, "attended ", false),
    (Slot::Event, "went to ", false),
    (Slot::Event, "visited ", false),
    (Slot::Event, "celebrated ", false),
    (Slot::Event, "won ", false),
    (Slot::Event, "completed ", false),
    (Slot::Event, "started ", false),
    (Slot::Event, "ran ", false),
    (Slot::Event, "finished ", false),
    (Slot::Event, "took part in ", false),
];

const RELATIONSHIP_STATES: &[&str] = &[
    "married",
    "got married",
    "single",
    "engaged",
    "got engaged",
    "divorced",
    "got divorced",
    "dating",
    "broke up",
];

fn trim_value(value: &str) -> &str {
    let lower = value.to_ascii_lowercase();
    let mut end = value.len();
    for phrase in [
        " and i ",
        " but i ",
        " because ",
        " which ",
        " after ",
        " since ",
        " recently",
        " right now",
        " now",
        " anymore",
        " these days",
    ] {
        if let Some(index) = lower.find(phrase) {
            end = end.min(index);
        }
    }
    // Any base resolves the span; only its position is used here.
    if let Some(mention) = mentions(value, Some(0)).first() {
        end = end.min(mention.start);
    }
    let mut value = value[..end].trim();
    for dangling in [" in", " on", " at"] {
        value = value.strip_suffix(dangling).unwrap_or(value);
    }
    value.trim_matches(|c: char| c.is_whitespace() || matches!(c, '.' | '!' | '?' | '"'))
}

fn proposition(slot: Slot, value: &str, historical: bool) -> Option<Proposition> {
    let value = single_line(value);
    let vague = ["it", "that", "this", "them", "him", "her", "one"]
        .iter()
        .any(|word| value.eq_ignore_ascii_case(word));
    if value.is_empty() || vague || value.chars().count() > MAX_VALUE_CHARS {
        return None;
    }
    Some(Proposition {
        slot,
        value,
        historical,
        event: None,
    })
}

fn english_possessive(clause: &str, lower: &str) -> Option<Proposition> {
    let body = lower.strip_prefix("my ")?;
    let (subject, value) = body
        .split_once(" is ")
        .or_else(|| body.split_once(" are "))?;
    let slot = match subject {
        "job" | "occupation" => Slot::Occupation,
        "major" | "degree" => Slot::Education,
        "hobby" | "favorite food" | "favourite food" | "favorite book" | "favorite movie"
        | "favorite sport" | "favorite music" => Slot::Preference,
        "wife" | "husband" | "daughter" | "son" | "dog" | "cat" | "pet" => Slot::FamilyPets,
        "address" | "home" | "current city" => Slot::Location,
        "birthday" | "anniversary" => Slot::Event,
        _ => return None,
    };
    // Pets and relatives keep the subject so "dog is Momo" stays unambiguous.
    let start = if slot == Slot::FamilyPets {
        3
    } else {
        clause.len() - value.len()
    };
    proposition(slot, trim_value(&clause[start..]), false)
}

/// Accepts a bare status or a partner, rejecting senses like "engaged in work".
fn relationship(state: &str, after: &str, historical: bool) -> Option<Proposition> {
    let status = state.strip_prefix("got ").unwrap_or(state);
    let rest = trim_value(after);
    let lower = rest.to_ascii_lowercase();
    let value = if rest.is_empty() || ["and ", "but "].iter().any(|p| lower.starts_with(p)) {
        status.to_owned()
    } else if ["to ", "with "].iter().any(|p| lower.starts_with(p)) {
        format!("{status} {rest}")
    } else if matches!(status, "married" | "dating") && rest.starts_with(char::is_uppercase) {
        let joiner = if status == "married" { " to" } else { "" };
        format!("{status}{joiner} {rest}")
    } else {
        return None;
    };
    proposition(Slot::Relationship, &value, historical)
}

fn english_clause(clause: &str) -> Option<Proposition> {
    let lower = clause.to_ascii_lowercase();
    if lower.starts_with("my ") {
        return english_possessive(clause, &lower);
    }
    let mut body = ["i've ", "i’ve ", "i'm ", "i’m ", "i "]
        .iter()
        .find_map(|prefix| lower.strip_prefix(prefix))?;
    let mut historical = false;
    while let Some((skipped, rest)) = [
        "am ",
        "just ",
        "recently ",
        "then ",
        "now ",
        "currently ",
        "actually ",
        "also ",
        "finally ",
        "previously ",
    ]
    .iter()
    .find_map(|prefix| body.strip_prefix(prefix).map(|rest| (*prefix, rest)))
    {
        historical |= skipped == "previously ";
        body = rest;
    }
    let tail = |length: usize| &clause[clause.len() - length..];

    if body.starts_with("moved from ") || body.starts_with("relocated from ") {
        let (_, after) = body.split_once(" to ")?;
        return proposition(Slot::Location, trim_value(tail(after.len())), historical);
    }
    if let Some(state) = RELATIONSHIP_STATES.iter().find(|state| {
        body.strip_prefix(**state)
            .is_some_and(|rest| !rest.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '-'))
    }) {
        return relationship(state, tail(body.len() - state.len()), historical);
    }
    if let Some(rest) = ["do not like ", "don't like ", "don’t like "]
        .iter()
        .find_map(|p| body.strip_prefix(p))
    {
        let value = trim_value(tail(rest.len()));
        return proposition(Slot::Preference, &format!("dislike {value}"), historical);
    }
    if let Some(rest) = body.strip_prefix("have ") {
        let kin = [
            "a dog",
            "a cat",
            "a pet",
            "two dogs",
            "two cats",
            "a daughter",
            "a son",
            "two children",
            "three children",
        ];
        if kin.iter().any(|k| rest.starts_with(k)) {
            return proposition(Slot::FamilyPets, trim_value(tail(rest.len())), historical);
        }
        if let Some(copy) = rest.strip_prefix("a copy of ") {
            return proposition(Slot::Possession, trim_value(tail(copy.len())), historical);
        }
    }
    for &(slot, marker, past) in ENGLISH_RULES {
        let Some(rest) = body.strip_prefix(marker) else {
            continue;
        };
        if rest.starts_with("to know") || rest.starts_with("to ask") {
            return None;
        }
        let mut value = tail(rest.len());
        if slot == Slot::Location && marker.ends_with(" to ") {
            if let Some(index) = rest.find(" from ") {
                value = &value[..index];
            }
        }
        return proposition(slot, trim_value(value), historical || past);
    }
    None
}

// Third field: the statement describes a past state.
const JA_RULES: &[(Slot, &str, bool)] = &[
    (Slot::Location, "に引っ越してきました", false),
    (Slot::Location, "に引っ越してきた", false),
    (Slot::Location, "に引っ越しました", false),
    (Slot::Location, "に引っ越した", false),
    (Slot::Location, "へ引っ越しました", false),
    (Slot::Location, "へ引っ越した", false),
    (Slot::Location, "に移住しました", false),
    (Slot::Location, "に移住した", false),
    (Slot::Location, "に住んでいました", true),
    (Slot::Location, "に住んでいた", true),
    (Slot::Location, "に住んでいます", false),
    (Slot::Location, "に住んでいる", false),
    (Slot::Location, "に住んでます", false),
    (Slot::Location, "に住む", false),
    (Slot::Location, "在住", false),
    (Slot::Occupation, "で働いていました", true),
    (Slot::Occupation, "で働いていた", true),
    (Slot::Occupation, "で働いています", false),
    (Slot::Occupation, "で働いている", false),
    (Slot::Occupation, "に就職しました", false),
    (Slot::Occupation, "に就職した", false),
    (Slot::Occupation, "に転職しました", false),
    (Slot::Occupation, "に転職した", false),
    (Slot::Occupation, "に勤務", false),
    (Slot::Education, "を卒業しました", false),
    (Slot::Education, "を卒業した", false),
    (Slot::Education, "を専攻", false),
    (Slot::FamilyPets, "を飼っています", false),
    (Slot::FamilyPets, "を飼っている", false),
    (Slot::FamilyPets, "を飼い始め", false),
    (Slot::FamilyPets, "を飼った", false),
    (Slot::FamilyPets, "を迎えた", false),
    (Slot::Preference, "が大好き", false),
    (Slot::Preference, "が好き", false),
    (Slot::Preference, "が苦手", false),
    (Slot::Preference, "が嫌い", false),
    (Slot::Preference, "を好む", false),
    (Slot::Preference, "を楽しんで", false),
    (Slot::Possession, "を購入した", false),
    (Slot::Possession, "を買いました", false),
    (Slot::Possession, "を買った", false),
    (Slot::Possession, "を持っています", false),
    (Slot::Possession, "を持っている", false),
    (Slot::Possession, "を読んだ", false),
    (Slot::Possession, "を見た", false),
    (Slot::Possession, "を観た", false),
    (Slot::Event, "に参加しました", false),
    (Slot::Event, "に参加した", false),
    (Slot::Event, "を訪れた", false),
    (Slot::Event, "に行きました", false),
    (Slot::Event, "に行った", false),
    (Slot::Event, "を始めた", false),
    (Slot::Event, "を達成した", false),
    (Slot::Event, "を受賞した", false),
];

// Markers whose preceding text names the partner; the status is kept in the value.
const JA_PARTNER_RULES: &[(&str, &str)] = &[
    ("と結婚しました", "と結婚"),
    ("と結婚した", "と結婚"),
    ("と婚約した", "と婚約"),
    ("と別れた", "と破局"),
];

const JA_SPEAKERS: &[&str] = &[
    "私は",
    "私が",
    "私の",
    "わたしは",
    "わたしの",
    "僕は",
    "僕が",
    "僕の",
    "ぼくは",
    "ぼくの",
    "俺は",
    "俺が",
    "俺の",
    "自分は",
    "自分が",
    "自分の",
];

fn japanese_third_person(candidate: &str) -> bool {
    candidate.contains(['は', 'が'])
        || candidate.starts_with('彼')
        || ["母も", "父も", "友達も", "兄も", "弟も", "姉も", "妹も"]
            .iter()
            .any(|p| candidate.starts_with(p))
}

// Endings that assert the statement; anything else may be a negation, question,
// wish, plan, or relative clause about someone else.
const JA_ENDINGS: &[&str] = &[
    "よ",
    "ね",
    "の",
    "ので",
    "んで",
    "んだ",
    "けど",
    "し",
    "が",
    "です",
    "だ",
    "わ",
    "ぞ",
    "います",
    "いる",
    "いました",
    "た",
    "ます",
    "ました",
];

fn japanese_asserted(tail: &str) -> bool {
    let tail = tail.trim_end();
    tail.is_empty()
        || JA_ENDINGS.iter().any(|ending| {
            tail.strip_prefix(ending).is_some_and(|rest| {
                // A bare "の" or "た" must close the clause, not modify a noun.
                !matches!(*ending, "の" | "た") || rest.is_empty()
            })
        })
}

fn japanese_clause(clause: &str) -> Option<Proposition> {
    let speaker = JA_SPEAKERS
        .iter()
        .find_map(|p| clause.strip_prefix(p).map(|rest| (*p, rest)));
    // "私の…" may introduce someone else, so only noun frames apply to it.
    let possessive = speaker.is_some_and(|(prefix, _)| prefix.ends_with('の'));
    let mut clause = speaker.map_or(clause, |(_, rest)| rest);
    if let Some(mention) = mentions(clause, Some(0)).first() {
        if mention.start == 0 {
            clause = &clause[mention.end..];
            for particle in ["から", "に", "は", "、", " "] {
                clause = clause.strip_prefix(particle).unwrap_or(clause);
            }
        }
    }
    let mut historical = false;
    while let Some((prefix, rest)) = [
        "以前は",
        "昔は",
        "かつては",
        "今は",
        "現在は",
        "最近は",
        "最近",
    ]
    .iter()
    .find_map(|p| clause.strip_prefix(p).map(|rest| (*p, rest)))
    {
        historical |= matches!(prefix, "以前は" | "昔は" | "かつては");
        clause = rest.trim_start_matches('、');
    }
    for (prefix, slot) in [
        ("趣味は", Slot::Preference),
        ("好きな食べ物は", Slot::Preference),
        ("仕事は", Slot::Occupation),
        ("職業は", Slot::Occupation),
        ("勤務先は", Slot::Occupation),
        ("住まいは", Slot::Location),
        ("住所は", Slot::Location),
        ("誕生日は", Slot::Event),
        ("ペットは", Slot::FamilyPets),
    ] {
        if let Some(value) = clause.strip_prefix(prefix) {
            if value.ends_with('か') {
                return None;
            }
            let value = ["でした", "です", "だ"]
                .iter()
                .find_map(|s| value.strip_suffix(s))
                .unwrap_or(value);
            return proposition(slot, value, historical);
        }
    }
    for status in ["独身です", "離婚しました", "離婚した"] {
        if let Some(tail) = clause.strip_prefix(status) {
            if japanese_asserted(tail) {
                let value = if status.starts_with('独') {
                    "独身"
                } else {
                    "離婚"
                };
                return proposition(Slot::Relationship, value, historical);
            }
        }
    }
    if possessive {
        return None;
    }
    for &(marker, status) in JA_PARTNER_RULES {
        if let Some((partner, tail)) = clause.split_once(marker) {
            if !japanese_asserted(tail) || japanese_third_person(partner) || partner.is_empty() {
                return None;
            }
            return proposition(
                Slot::Relationship,
                &format!("{partner}{status}"),
                historical,
            );
        }
    }
    for &(slot, marker, past) in JA_RULES {
        let Some((candidate, tail)) = clause.split_once(marker) else {
            continue;
        };
        if !japanese_asserted(tail) || japanese_third_person(candidate) {
            continue;
        }
        let candidate = if slot == Slot::Location {
            candidate.rsplit("から").next().unwrap_or(candidate)
        } else {
            candidate
        };
        return if matches!(marker, "が嫌い" | "が苦手") {
            proposition(slot, &format!("{candidate}{marker}"), historical || past)
        } else {
            proposition(slot, candidate, historical || past)
        };
    }
    None
}

/// Splits text into sentences; `.` ends one only before whitespace or the end.
fn sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((index, ch)) = chars.next() {
        let terminal = match ch {
            '.' => chars.peek().is_none_or(|&(_, next)| next.is_whitespace()),
            '!' | '?' | '。' | '！' | '？' | '\n' | '\r' | ';' | '；' => true,
            _ => false,
        };
        if terminal {
            let end = index + ch.len_utf8();
            out.push(&text[start..end]);
            start = end;
        }
    }
    out.push(&text[start..]);
    out
}

fn clauses(sentence: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for part in sentence.split([',', '、', '→', '⇒']) {
        let lower = part.to_ascii_lowercase();
        let mut start = 0;
        let mut cuts: Vec<(usize, usize)> = [" and i", " but i"]
            .iter()
            .flat_map(|joiner| {
                lower
                    .match_indices(joiner)
                    .filter(|(at, _)| {
                        !lower[at + joiner.len()..].starts_with(|c: char| c.is_ascii_alphanumeric())
                    })
                    .map(|(at, _)| (at, at + 5))
            })
            .collect();
        cuts.sort_unstable();
        for (end, next) in cuts {
            out.push(&part[start..end]);
            start = next;
        }
        out.push(&part[start..]);
    }
    out
}

/// Extracts first-person propositions; `base` anchors relative dates.
pub(super) fn extract(text: &str, base: Option<Day>) -> Vec<Proposition> {
    let mut out: Vec<Proposition> = Vec::new();
    for sentence in sentences(text) {
        let sentence = sentence.trim();
        if sentence.ends_with(['?', '？']) {
            continue;
        }
        let sentence = sentence.trim_end_matches(['.', '!', '。', '！', ';', '；']);
        for clause in clauses(sentence) {
            let mut clause = clause.trim();
            while let Some(rest) = [
                "but ", "and ", "But ", "And ", "now ", "Now ", "then ", "Then ", "also ", "Also ",
                "so ", "So ",
            ]
            .iter()
            .find_map(|p| clause.strip_prefix(p))
            {
                clause = rest;
            }
            let found = english_clause(clause).or_else(|| {
                if clause.is_ascii() {
                    None
                } else {
                    japanese_clause(clause)
                }
            });
            if let Some(mut fact) = found {
                fact.event = mentions(clause, base).first().map(|m| m.date);
                if !out.contains(&fact) {
                    out.push(fact);
                }
            }
        }
    }
    out
}
