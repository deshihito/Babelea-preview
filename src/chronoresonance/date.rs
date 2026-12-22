//! Calendar mentions, their precision, and natural EN/JA date rendering.

use std::fmt;

use crate::fact::Day;
use crate::resolve::{civil_from_days, days_from_civil, find_dates, shift_months, shift_years};

const MONTH_NAMES: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// How precisely a date expression pins down a point in time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DatePrecision {
    /// A single calendar day.
    Day,
    /// The week starting on the stored Monday.
    Week,
    /// A calendar month.
    Month,
    /// A calendar year.
    Year,
}

/// A resolved calendar date that never claims more precision than its source.
///
/// [`fmt::Display`] renders English (`10 May 2023`); [`CalendarDate::japanese`]
/// renders Japanese (`2023年5月10日`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CalendarDate {
    /// First day covered, in days since 1970-01-01.
    pub day: Day,
    /// Granularity of the date.
    pub precision: DatePrecision,
}

impl CalendarDate {
    /// Creates a day-precision date.
    pub fn on(day: Day) -> Self {
        Self {
            day,
            precision: DatePrecision::Day,
        }
    }

    /// Returns the Japanese rendering of this date.
    pub fn japanese(&self) -> String {
        let (y, m, d) = civil_from_days(self.day);
        match self.precision {
            DatePrecision::Day => format!("{y}年{m}月{d}日"),
            DatePrecision::Week => format!("{y}年{m}月{d}日の週"),
            DatePrecision::Month => format!("{y}年{m}月"),
            DatePrecision::Year => format!("{y}年"),
        }
    }

    /// Returns the inclusive first and last day covered.
    pub(crate) fn range(&self) -> (Day, Day) {
        let (y, m, _) = civil_from_days(self.day);
        let end = match self.precision {
            DatePrecision::Day => self.day,
            DatePrecision::Week => self.day + 6,
            DatePrecision::Month => shift_months(days_from_civil(y, m, 1), 1) - 1,
            DatePrecision::Year => days_from_civil(y, 12, 31),
        };
        (self.day, end)
    }
}

impl fmt::Display for CalendarDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (y, m, d) = civil_from_days(self.day);
        let month = MONTH_NAMES[(m - 1) as usize];
        match self.precision {
            DatePrecision::Day => write!(f, "{d} {month} {y}"),
            DatePrecision::Week => write!(f, "week of {d} {month} {y}"),
            DatePrecision::Month => write!(f, "{month} {y}"),
            DatePrecision::Year => write!(f, "{y}"),
        }
    }
}

/// Days accepted from callers: years 1 through 9999.
pub(crate) fn in_supported_range(day: Day) -> bool {
    (days_from_civil(1, 1, 1)..=days_from_civil(9999, 12, 31)).contains(&day)
}

/// A date expression located by byte span.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mention {
    pub start: usize,
    pub end: usize,
    pub date: CalendarDate,
    pub relative: bool,
}

#[derive(Clone, Copy)]
enum Unit {
    Day,
    Week,
    Month,
    Year,
}

fn offset(base: Day, amount: i64, unit: Unit) -> Option<CalendarDate> {
    let (day, precision) = match unit {
        Unit::Day => (base + amount.clamp(-100_000, 100_000), DatePrecision::Day),
        Unit::Week => {
            let shifted = base + amount.clamp(-10_000, 10_000) * 7;
            // 1970-01-01 was a Thursday.
            (shifted - (shifted + 3).rem_euclid(7), DatePrecision::Week)
        }
        Unit::Month => {
            let (y, m, _) = civil_from_days(shift_months(base, amount.clamp(-2_400, 2_400)));
            (days_from_civil(y, m, 1), DatePrecision::Month)
        }
        Unit::Year => {
            let (y, _, _) = civil_from_days(shift_years(base, amount.clamp(-200, 200)));
            (days_from_civil(y, 1, 1), DatePrecision::Year)
        }
    };
    in_supported_range(day).then_some(CalendarDate { day, precision })
}

// Longer phrases precede the shorter phrases they contain.
const JA_PHRASES: &[(&str, i64, Unit)] = &[
    ("一昨昨日", -3, Unit::Day),
    ("明明後日", 3, Unit::Day),
    ("一昨日", -2, Unit::Day),
    ("おととい", -2, Unit::Day),
    ("明後日", 2, Unit::Day),
    ("昨日", -1, Unit::Day),
    ("きのう", -1, Unit::Day),
    ("今日", 0, Unit::Day),
    ("明日", 1, Unit::Day),
    ("先々週", -2, Unit::Week),
    ("先週", -1, Unit::Week),
    ("今週", 0, Unit::Week),
    ("来週", 1, Unit::Week),
    ("先々月", -2, Unit::Month),
    ("先月", -1, Unit::Month),
    ("今月", 0, Unit::Month),
    ("来月", 1, Unit::Month),
    ("一昨年", -2, Unit::Year),
    ("再来年", 2, Unit::Year),
    ("去年", -1, Unit::Year),
    ("昨年", -1, Unit::Year),
    ("今年", 0, Unit::Year),
    ("来年", 1, Unit::Year),
];

const JA_UNITS: &[(&str, Unit)] = &[
    ("日", Unit::Day),
    ("週間", Unit::Week),
    ("週", Unit::Week),
    ("ヶ月", Unit::Month),
    ("か月", Unit::Month),
    ("カ月", Unit::Month),
    ("ヵ月", Unit::Month),
    ("年", Unit::Year),
];

const EN_PHRASES: &[(&str, i64, Unit)] = &[
    ("yesterday", -1, Unit::Day),
    ("last night", -1, Unit::Day),
    ("today", 0, Unit::Day),
    ("tomorrow", 1, Unit::Day),
    ("last week", -1, Unit::Week),
    ("this week", 0, Unit::Week),
    ("next week", 1, Unit::Week),
    ("last month", -1, Unit::Month),
    ("this month", 0, Unit::Month),
    ("next month", 1, Unit::Month),
    ("last year", -1, Unit::Year),
    ("this year", 0, Unit::Year),
    ("next year", 1, Unit::Year),
];

const EN_COUNTS: [&str; 12] = [
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
    "twelve",
];

fn japanese_at(rest: &str, base: Day) -> Option<(usize, CalendarDate)> {
    for &(phrase, amount, unit) in JA_PHRASES {
        if rest.starts_with(phrase) {
            return Some((phrase.len(), offset(base, amount, unit)?));
        }
    }
    let mut number = 0_i64;
    let mut length = 0;
    for ch in rest.chars().take(6) {
        let digit = match ch {
            '0'..='9' => ch as i64 - '0' as i64,
            '０'..='９' => ch as i64 - '０' as i64,
            _ => break,
        };
        number = number * 10 + digit;
        length += ch.len_utf8();
    }
    if length == 0 {
        return None;
    }
    let tail = &rest[length..];
    for &(word, unit) in JA_UNITS {
        let Some(after) = tail.strip_prefix(word) else {
            continue;
        };
        let (sign, marker) = if after.starts_with('前') {
            (-1, '前')
        } else if after.starts_with('後') {
            (1, '後')
        } else {
            continue;
        };
        let end = length + word.len() + marker.len_utf8();
        return Some((end, offset(base, sign * number, unit)?));
    }
    None
}

fn boundary_after(lower: &str, end: usize) -> bool {
    !lower
        .as_bytes()
        .get(end)
        .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
}

fn english_at(rest: &str, base: Day) -> Option<(usize, CalendarDate)> {
    for &(phrase, amount, unit) in EN_PHRASES {
        if rest.starts_with(phrase) && boundary_after(rest, phrase.len()) {
            return Some((phrase.len(), offset(base, amount, unit)?));
        }
    }
    let word_end = rest.find(|c: char| !c.is_ascii_alphanumeric())?;
    let word = &rest[..word_end];
    let number = match word {
        "a" | "an" => 1,
        _ => match EN_COUNTS.iter().position(|w| *w == word) {
            Some(index) => index as i64 + 1,
            None if word.len() <= 5 => word.parse::<i64>().ok()?,
            None => return None,
        },
    };
    let tail = rest[word_end..].strip_prefix(' ')?;
    for (name, unit) in [
        ("day", Unit::Day),
        ("week", Unit::Week),
        ("month", Unit::Month),
        ("year", Unit::Year),
    ] {
        let Some(after) = tail.strip_prefix(name) else {
            continue;
        };
        let after = after.strip_prefix('s').unwrap_or(after);
        if let Some(remainder) = after.strip_prefix(" ago") {
            let end = rest.len() - remainder.len();
            if boundary_after(rest, end) {
                return Some((end, offset(base, -number, unit)?));
            }
        }
    }
    None
}

fn leading_digits(text: &str) -> (i64, usize, usize) {
    let (mut value, mut length, mut count) = (0_i64, 0, 0);
    for ch in text.chars().take(5) {
        let digit = match ch {
            '0'..='9' => ch as i64 - '0' as i64,
            '０'..='９' => ch as i64 - '０' as i64,
            _ => break,
        };
        value = value * 10 + digit;
        length += ch.len_utf8();
        count += 1;
    }
    (value, length, count)
}

/// Matches month- or year-only forms, which have no single day.
fn partial_at(rest: &str) -> Option<(usize, usize, CalendarDate)> {
    let date = |year: i64, month: Option<u32>| {
        let day = days_from_civil(year, month.unwrap_or(1), 1);
        let precision = if month.is_some() {
            DatePrecision::Month
        } else {
            DatePrecision::Year
        };
        in_supported_range(day).then_some(CalendarDate { day, precision })
    };
    let (year, length, count) = leading_digits(rest);
    if count == 4 {
        let after = rest[length..].strip_prefix('年')?;
        let year_end = length + '年'.len_utf8();
        let (month, month_length, _) = leading_digits(after);
        if (1..=12).contains(&month) && after[month_length..].starts_with('月') {
            let end = year_end + month_length + '月'.len_utf8();
            return Some((0, end, date(year, Some(month as u32))?));
        }
        return Some((0, year_end, date(year, None)?));
    }
    // `in 2024` spans only the year so callers can drop the preposition.
    if let Some(after) = rest.strip_prefix("in ") {
        let (year, length, count) = leading_digits(after);
        if count == 4 && (1900..2100).contains(&year) && boundary_after(after, length) {
            return Some((3, 3 + length, date(year, None)?));
        }
        return None;
    }
    // Bounded scan: the longest month name is nine letters.
    let space = rest.bytes().take(10).position(|b| b == b' ')?;
    let (name, tail) = (rest.get(..space)?, &rest[space + 1..]);
    let month = MONTH_NAMES
        .iter()
        .position(|m| m.eq_ignore_ascii_case(name))? as u32
        + 1;
    let (year, length, count) = leading_digits(tail);
    if count != 4 || !boundary_after(tail, length) {
        return None;
    }
    Some((0, name.len() + 1 + length, date(year, Some(month))?))
}

fn overlaps(found: &[Mention], start: usize, end: usize) -> bool {
    found.iter().any(|m| start < m.end && m.start < end)
}

/// Finds non-overlapping date expressions in text order.
///
/// Relative expressions are skipped when `base` is unknown.
pub(crate) fn mentions(text: &str, base: Option<Day>) -> Vec<Mention> {
    // ASCII lowercasing preserves byte offsets.
    let lower = text.to_ascii_lowercase();
    let mut relative = Vec::new();
    let mut skip_until = 0;
    let mut previous: Option<char> = None;
    for (start, ch) in lower.char_indices() {
        let joined = previous.is_some_and(|p| p.is_ascii_alphanumeric() || p == '_');
        let after_digit =
            previous.is_some_and(|p| p.is_ascii_digit() || ('０'..='９').contains(&p));
        previous = Some(ch);
        if start < skip_until {
            continue;
        }
        let rest = &lower[start..];
        let found = if ch.is_ascii() {
            if joined {
                None
            } else {
                english_at(rest, base.unwrap_or(0)).or_else(|| japanese_at(rest, base.unwrap_or(0)))
            }
        } else if after_digit {
            None
        } else {
            japanese_at(rest, base.unwrap_or(0))
        };
        if let Some((length, date)) = found {
            skip_until = start + length;
            relative.push(Mention {
                start,
                end: start + length,
                date,
                relative: true,
            });
        }
    }

    let mut all: Vec<Mention> = find_dates(text, base.unwrap_or(0))
        .into_iter()
        .filter(|m| !overlaps(&relative, m.start, m.end))
        // Only digit-bearing expressions that are not offsets are absolute.
        .filter(|m| {
            let head = &text[m.start..m.end];
            head.starts_with(|c: char| c.is_ascii_alphanumeric())
                && head.contains(|c: char| c.is_ascii_digit())
                && !head.ends_with('前')
                && !head.ends_with('後')
                && in_supported_range(m.day)
        })
        .map(|m| Mention {
            start: m.start,
            end: m.end,
            date: CalendarDate::on(m.day),
            relative: false,
        })
        .collect();
    let mut previous: Option<char> = None;
    for (start, ch) in lower.char_indices() {
        let joined = previous.is_some_and(|p| p.is_ascii_alphanumeric() || p == '_');
        previous = Some(ch);
        if joined && ch.is_ascii() {
            continue;
        }
        if let Some((from, to, date)) = partial_at(&lower[start..]) {
            let (from, to) = (start + from, start + to);
            if !overlaps(&all, from, to) && !overlaps(&relative, from, to) {
                all.push(Mention {
                    start: from,
                    end: to,
                    date,
                    relative: false,
                });
            }
        }
    }
    if base.is_some() {
        all.extend(relative);
    }
    all.sort_unstable_by_key(|m| m.start);
    all
}
