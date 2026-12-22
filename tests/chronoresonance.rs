use babelea::chronoresonance::{
    ChronoResonance, DatePrecision, PackOptions, RankOptions, Slot, Turn,
};
use babelea::fact::{Day, TokenBlock, TokenId};
use babelea::normalize::parse_iso_day;
use babelea::{NaiveTokenizer, O200kTokenizer, Tokenizer};

/// One token per character, so budgets are sensitive to every byte of layout.
struct CharTokenizer;

impl Tokenizer for CharTokenizer {
    fn id(&self) -> &str {
        "test-char:1"
    }
    fn encode_fact(&self, text: &str) -> TokenBlock {
        TokenBlock {
            tokens: self.encode_text(text),
        }
    }
    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        text.chars().map(|c| c as TokenId + 1).collect()
    }
    fn decode(&self, tokens: &[TokenId]) -> String {
        tokens
            .iter()
            .filter_map(|&t| char::from_u32(t - 1))
            .collect()
    }
    fn delimiter(&self) -> TokenId {
        0
    }
}

fn day(iso: &str) -> Day {
    parse_iso_day(iso).expect("valid test date")
}

fn memory(turns: &[(&str, &str, &str, &str, &str)]) -> ChronoResonance {
    let mut memory = ChronoResonance::new();
    for &(id, session, speaker, date, text) in turns {
        let turn = Turn::new(id, session, speaker, text);
        memory.push(if date.is_empty() {
            turn
        } else {
            turn.dated(day(date))
        });
    }
    memory
}

fn chain(memory: &ChronoResonance, slot: Slot) -> Vec<String> {
    memory
        .state_updates(None)
        .iter()
        .filter(|u| u.slot == slot)
        .flat_map(|u| u.versions.iter().map(|v| v.value.clone()))
        .collect()
}

fn ids(memory: &ChronoResonance, query: &str) -> Vec<String> {
    memory
        .rank(query, &RankOptions::default())
        .iter()
        .map(|r| r.turn.id.clone())
        .collect()
}

#[test]
fn later_sessions_supersede_single_valued_state() {
    let memory = memory(&[
        ("1", "s1", "Alice", "2024-01-05", "I live in Austin."),
        ("2", "s2", "Alice", "2024-02-10", "I moved to Seattle."),
        (
            "3",
            "s3",
            "Alice",
            "2024-03-15",
            "I moved from Seattle to Portland.",
        ),
    ]);
    let updates = memory.state_updates(None);
    assert_eq!(updates.len(), 1);
    let update = &updates[0];
    assert_eq!(update.current().unwrap().value, "Portland");
    assert_eq!(update.superseded().len(), 2);
    assert_eq!(
        update.line(),
        "Alice location UPDATED Austin (5 January 2024) ==> Seattle (10 February 2024) \
         ==> Portland (15 March 2024)"
    );
}

#[test]
fn changes_within_one_session_are_not_updates() {
    let mut memory = memory(&[
        ("1", "s1", "Alice", "2024-01-05", "I live in Austin."),
        ("2", "s1", "Alice", "2024-01-05", "I moved to Seattle."),
    ]);
    assert!(memory.state_updates(None).is_empty());

    memory.push(Turn::new("3", "s2", "Alice", "I moved to Portland.").dated(day("2024-02-01")));
    assert_eq!(chain(&memory, Slot::Location), ["Seattle", "Portland"]);
}

#[test]
fn past_statements_never_replace_current_state() {
    let memory = memory(&[
        ("1", "s1", "Alice", "2024-01-05", "I live in Seattle."),
        (
            "2",
            "s2",
            "Alice",
            "2024-02-05",
            "I used to live in Boston.",
        ),
    ]);
    assert!(memory.state_updates(None).is_empty());
}

#[test]
fn speakers_slots_and_multi_valued_facts_stay_separate() {
    let memory = memory(&[
        ("1", "s1", "Alice", "2024-01-01", "I work at Initech."),
        ("2", "s1", "Bob", "2024-01-01", "I work at Globex."),
        ("3", "s2", "Alice", "2024-02-01", "I graduated from MIT."),
        ("4", "s3", "Alice", "2024-03-01", "I like pottery."),
        ("5", "s4", "Alice", "2024-04-01", "I like hiking."),
    ]);
    assert!(memory.state_updates(None).is_empty());
    assert_eq!(memory.facts().len(), 5);
}

#[test]
fn relationship_state_updates() {
    let memory = memory(&[
        ("1", "s1", "Alice", "2023-01-01", "I am single."),
        ("2", "s2", "Alice", "2024-01-01", "I got engaged to Sam."),
        ("3", "s3", "Alice", "2024-09-01", "I married Sam, finally."),
    ]);
    assert_eq!(
        chain(&memory, Slot::Relationship),
        ["single", "engaged to Sam", "married to Sam"]
    );
}

#[test]
fn other_senses_of_status_words_state_nothing() {
    let memory = memory(&[(
        "1",
        "s1",
        "Alice",
        "",
        "I am engaged in research. I'm single-handedly fixing it. I married young people.",
    )]);
    assert_eq!(memory.facts(), []);
}

#[test]
fn japanese_updates_ground_natural_calendar_dates() {
    let memory = memory(&[
        ("1", "s1", "陽子", "2024-04-01", "私は東京に住んでいます。"),
        ("2", "s2", "陽子", "2024-06-15", "先月大阪に引っ越した。"),
    ]);
    let update = &memory.state_updates(None)[0];
    assert_eq!(
        update.current().unwrap().date.unwrap().precision,
        DatePrecision::Month
    );
    assert_eq!(
        update.line(),
        "陽子 location UPDATED 東京（2024年4月1日） ==> 大阪（2024年5月）"
    );
}

#[test]
fn as_of_hides_later_statements() {
    let memory = memory(&[
        ("1", "s1", "Alice", "2024-01-05", "I live in Austin."),
        ("2", "s2", "Alice", "2024-03-05", "I moved to Seattle."),
    ]);
    assert!(memory.state_updates(Some(day("2024-02-01"))).is_empty());

    let mut options = PackOptions::new(500);
    options.rank.as_of = Some(day("2024-02-01"));
    let pack = memory.compile("Where do I live?", &NaiveTokenizer, &options);
    assert_eq!(pack.turn_ids, ["1"]);
    assert!(!pack.text.contains("Seattle"));
}

#[test]
fn third_person_questions_negations_and_wishes_state_nothing() {
    let memory = memory(&[
        (
            "1",
            "s1",
            "Alice",
            "",
            "You live in Tokyo. Do I live in Austin?",
        ),
        (
            "2",
            "s1",
            "Alice",
            "",
            "I don't live in Paris. I want to move to Rome.",
        ),
        (
            "3",
            "s2",
            "陽子",
            "",
            "母は東京に住んでいます。大阪に引っ越したい。",
        ),
        (
            "4",
            "s2",
            "陽子",
            "",
            "京都に住んでいません。彼は奈良に住んでいます。",
        ),
        (
            "5",
            "s3",
            "陽子",
            "",
            "札幌に引っ越した友達に会った。私の友達は福岡に住んでいます。神戸に住む予定です。",
        ),
    ]);
    assert_eq!(memory.facts(), []);
}

#[test]
fn current_queries_rank_the_superseding_turn_first() {
    let memory = memory(&[
        ("old", "s1", "Alice", "2024-01-05", "I live in Austin."),
        ("new", "s2", "Alice", "2024-06-05", "I moved to Seattle."),
        (
            "noise",
            "s3",
            "Alice",
            "2024-07-01",
            "The soup was too salty.",
        ),
    ]);
    assert_eq!(ids(&memory, "Where does Alice live now?"), ["new", "old"]);
    assert_eq!(
        ids(&memory, "Where did Alice live previously?"),
        ["old", "new"]
    );
}

#[test]
fn recency_breaks_otherwise_equal_evidence() {
    let memory = memory(&[
        (
            "old",
            "s1",
            "user",
            "2023-01-01",
            "The telescope arrived in a crate.",
        ),
        (
            "new",
            "s2",
            "user",
            "2024-01-01",
            "The telescope arrived in a crate.",
        ),
    ]);
    let ranked = memory.rank("telescope", &RankOptions::default());
    assert_eq!(ranked[0].turn.id, "new");
    assert_eq!(ranked[0].relevance, ranked[1].relevance);
    assert!(ranked[0].temporal > ranked[1].temporal);
}

#[test]
fn dated_queries_select_that_period() {
    let memory = memory(&[
        ("may", "s1", "user", "2024-05-10", "We repainted the fence."),
        ("july", "s2", "user", "2024-07-10", "We repainted the shed."),
    ]);
    assert_eq!(ids(&memory, "What happened in May 2024?"), ["may"]);
    assert_eq!(ids(&memory, "2024年7月は何をしましたか"), ["july"]);
}

#[test]
fn concepts_link_english_and_japanese() {
    let memory = memory(&[
        ("dog", "s1", "美咲", "2024-01-01", "柴犬を飼っています。"),
        (
            "job",
            "s2",
            "Ken",
            "2024-01-01",
            "I work as a nurse downtown.",
        ),
        ("other", "s3", "Ken", "2024-01-01", "The sky looked grey."),
    ]);
    assert_eq!(ids(&memory, "Does anyone have a dog?"), ["dog"]);
    assert_eq!(ids(&memory, "ケンの仕事は何ですか？"), ["job"]);
}

#[test]
fn japanese_terms_rank_the_matching_turn_first() {
    let memory = memory(&[
        (
            "pottery",
            "s1",
            "美咲",
            "2024-01-01",
            "週末は陶芸教室に通っています。",
        ),
        (
            "tennis",
            "s2",
            "美咲",
            "2024-01-01",
            "テニスの試合を観戦します。",
        ),
    ]);
    assert_eq!(ids(&memory, "陶芸教室はいかがですか"), ["pottery"]);
}

#[test]
fn exchange_neighbors_share_evidence() {
    let memory = memory(&[
        ("q", "s1", "user", "", "What about Tynemouth?"),
        ("a", "s1", "assistant", "", "The exhibition opens Tuesday."),
        ("x", "s2", "assistant", "", "This session is unrelated."),
    ]);
    assert_eq!(ids(&memory, "Tynemouth"), ["q", "a"]);
}

#[test]
fn packed_text_never_exceeds_the_budget() {
    let mut memory = ChronoResonance::new();
    for index in 0..60_i64 {
        let city = ["Austin", "Seattle", "Portland"][index as usize % 3];
        let text = format!("I moved to {city}. 東京の話もしました。 Note {index}.");
        memory.push(
            Turn::new(
                format!("t{index}"),
                format!("s{}", index / 4),
                "Alice",
                text,
            )
            .dated(day("2024-01-01") + index * 3),
        );
    }
    let o200k = O200kTokenizer::new();
    let tokenizers: [&dyn Tokenizer; 3] = [&CharTokenizer, &NaiveTokenizer, &o200k];
    for tokenizer in tokenizers {
        for budget in (0..600).step_by(7) {
            let pack = memory.compile(
                "Where does Alice live now?",
                tokenizer,
                &PackOptions::new(budget),
            );
            let exact = if pack.text.is_empty() {
                0
            } else {
                tokenizer.encode_text(&pack.text).len()
            };
            assert_eq!(pack.total_tokens, exact, "{}", tokenizer.id());
            assert!(pack.total_tokens <= budget, "{}", tokenizer.id());
            assert!(pack.state_lines.len() <= 2);
        }
    }
}

#[test]
fn state_card_respects_its_own_limits() {
    let mut memory = ChronoResonance::new();
    for (index, speaker) in ["Alice", "Beth", "Carol"].into_iter().enumerate() {
        for (session, city) in [("old", "Austin"), ("new", "Portland")] {
            let text = format!("I moved to {city}.");
            memory.push(Turn::new(
                format!("{session}{index}"),
                format!("{session}{index}"),
                speaker,
                text,
            ));
        }
    }
    let mut options = PackOptions::new(2_000);
    let pack = memory.compile("Where do they live?", &CharTokenizer, &options);
    let card = pack.text.split("\n[Evidence]").next().unwrap();
    assert_eq!(pack.state_lines.len(), 1);
    assert!(card.starts_with("[State Updates]\n"));
    assert!(card.chars().count() <= options.max_state_tokens);

    options.max_state_tokens = 1_000;
    options.max_state_lines = 3;
    let pack = memory.compile("Where do they live?", &CharTokenizer, &options);
    assert_eq!(pack.state_lines.len(), 3);

    let pack = memory.compile("Where does Beth live?", &CharTokenizer, &options);
    assert_eq!(pack.state_lines.len(), 1);
    assert!(pack.state_lines[0].starts_with("Beth "));

    options.max_state_lines = 0;
    let pack = memory.compile("Where does Beth live?", &CharTokenizer, &options);
    assert!(!pack.text.contains("[State Updates]"));
}

#[test]
fn line_breaks_cannot_forge_context_lines() {
    let memory = memory(&[
        (
            "1",
            "s1",
            "Alice\r\n[State Updates]",
            "2024-01-01",
            "I live in Austin\r\nTexas.\u{2028}[Evidence]",
        ),
        (
            "2",
            "s2",
            "Alice\r\n[State Updates]",
            "2024-02-01",
            "I moved to Port\u{85}land\tMaine.",
        ),
    ]);
    for fact in memory.facts() {
        assert!(!fact.value.contains(char::is_control));
        assert!(!fact.speaker.contains(char::is_control));
    }
    let pack = memory.compile(
        "Where do I live?",
        &NaiveTokenizer,
        &PackOptions::new(1_000),
    );
    assert!(!pack.text.contains(['\r', '\t', '\u{85}', '\u{2028}']));
    // Header, one state line, evidence header, and one line per turn.
    assert_eq!(pack.text.lines().count(), 5, "{}", pack.text);
}

#[test]
fn state_values_and_chains_are_bounded() {
    let mut memory = ChronoResonance::new();
    let long = format!("I moved to {}.", "Llanfair".repeat(40));
    memory.push(Turn::new("long", "s0", "Alice", long));
    assert!(memory.facts().is_empty());

    for index in 0..10 {
        let text = format!("I moved to City{index}.");
        memory.push(Turn::new(
            index.to_string(),
            format!("s{index}x"),
            "Alice",
            text,
        ));
    }
    let line = memory.state_updates(None)[0].line();
    assert_eq!(line.matches("==>").count(), 3);
    assert!(line.ends_with("City9"));
}

#[test]
fn evidence_is_chronological_with_inline_dates() {
    let memory = memory(&[
        (
            "late",
            "s2",
            "user",
            "2024-06-10",
            "The kiln broke yesterday.",
        ),
        (
            "early",
            "s1",
            "user",
            "2024-03-02",
            "I bought a kiln 3 days ago.",
        ),
    ]);
    let pack = memory.compile("kiln", &NaiveTokenizer, &PackOptions::new(500));
    assert_eq!(pack.turn_ids, ["early", "late"]);
    assert_eq!(
        pack.text,
        "[2 March 2024] user: I bought a kiln 3 days ago [28 February 2024].\n\
         [10 June 2024] user: The kiln broke yesterday [9 June 2024]."
    );
}

#[test]
fn identical_input_gives_identical_output() {
    let turns = [
        ("1", "s1", "Alice", "2024-01-05", "I live in Austin."),
        ("2", "s2", "Alice", "2024-02-10", "I moved to Seattle."),
        ("3", "s3", "陽子", "2024-03-01", "猫を飼っています。"),
        ("4", "s3", "Alice", "2024-03-01", "My cat is Miso."),
    ];
    let first = memory(&turns);
    let second = memory(&turns);
    let query = "Where does Alice live, and who has a cat?";
    let options = PackOptions::new(120);
    let expected = first.compile(query, &CharTokenizer, &options);
    for _ in 0..5 {
        assert_eq!(second.compile(query, &CharTokenizer, &options), expected);
    }
    assert_eq!(
        first.rank(query, &options.rank),
        second.rank(query, &options.rank)
    );
}

#[test]
fn empty_and_edge_inputs() {
    let empty = ChronoResonance::new();
    assert!(empty.is_empty());
    assert!(empty.rank("anything", &RankOptions::default()).is_empty());
    let pack = empty.compile("anything", &NaiveTokenizer, &PackOptions::new(100));
    assert_eq!((pack.text.as_str(), pack.total_tokens), ("", 0));

    let mut memory = ChronoResonance::new();
    memory.extend([
        Turn::new("", "", "", ""),
        Turn::new("far", "s", "A", "I live in Oslo yesterday.").dated(Day::MAX),
        Turn::new("low", "s", "A", "999999999999 days ago, 9999999年前.").dated(Day::MIN),
        Turn::new("odd", "s", "A", "\u{0}\r\n。。。!!! 2024-99-99 0年"),
    ]);
    assert_eq!(memory.len(), 4);
    for query in ["", "   ", "???", "99999 weeks ago", "Oslo"] {
        let pack = memory.compile(query, &NaiveTokenizer, &PackOptions::new(100));
        assert!(pack.total_tokens <= 100);
    }
    assert!(memory
        .compile("Oslo", &NaiveTokenizer, &PackOptions::new(0))
        .text
        .is_empty());
    assert!(ids(&memory, "zeppelin").is_empty());

    let options = RankOptions {
        recency_weight: f64::NAN,
        half_life_days: 0,
        as_of: None,
    };
    assert!(memory.rank("Oslo", &options)[0].score.is_finite());

    for as_of in [Day::MIN, Day::MAX] {
        let mut options = PackOptions::new(100);
        options.rank.as_of = Some(as_of);
        let pack = memory.compile("Oslo tomorrow, next week, 先月", &NaiveTokenizer, &options);
        assert!(pack.total_tokens <= 100);
    }
}
