//! SpanMDL contracts: verbatim spans, exact budgets, clean abstention,
//! dialogue and calendar awareness, and determinism.

use babelea::fact::{Day, TokenBlock, TokenId};
use babelea::normalize::parse_iso_day;
use babelea::spanmdl::{
    Granularity, SpanIndex, SpanPack, SpanQuery, SpanRecord, SpanRole, Verdict,
};
use babelea::{NaiveTokenizer, O200kTokenizer, Tokenizer};

/// One token per char, which makes budgets sensitive to every byte of CJK.
struct CharTokenizer;

impl Tokenizer for CharTokenizer {
    fn id(&self) -> &str {
        "char:0"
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
            .filter_map(|&t| char::from_u32(t.checked_sub(1)?))
            .collect()
    }
    fn delimiter(&self) -> TokenId {
        0
    }
}

fn day(iso: &str) -> Day {
    parse_iso_day(iso).unwrap()
}

fn index(texts: &[&str]) -> SpanIndex {
    texts
        .iter()
        .enumerate()
        .map(|(i, text)| SpanRecord::new(format!("r{i}"), *text))
        .collect()
}

fn search(index: &SpanIndex, query: &str, budget: usize) -> SpanPack {
    let pack = index.search(&CharTokenizer, &SpanQuery::new(query, budget));
    assert_contract(index, &pack, &CharTokenizer);
    pack
}

/// Checks the invariants that every pack must satisfy.
fn assert_contract<T: Tokenizer>(index: &SpanIndex, pack: &SpanPack, tokenizer: &T) {
    assert!(pack.total_tokens() <= pack.budget_tokens);
    let mut expected = Vec::new();
    for (i, span) in pack.spans.iter().enumerate() {
        let record = index.record(span.record_index).unwrap();
        assert_eq!(record.text[span.bytes.clone()], span.text);
        assert_eq!(record.id, span.record_id);
        assert!(!span.text.is_empty());
        if i > 0 {
            let last = &pack.spans[i - 1];
            let ordered = last.record_index < span.record_index
                || (last.record_index == span.record_index && last.bytes.end <= span.bytes.start);
            assert!(ordered, "spans overlap or are out of order");
            expected.push(tokenizer.delimiter());
        }
        expected.extend(tokenizer.encode_fact(&span.rendered).tokens);
    }
    assert_eq!(pack.tokens, expected);
    let coverage = &pack.coverage;
    assert!((0.0..=1.0).contains(&coverage.confidence));
    assert!(coverage.explained_bits <= coverage.total_bits + 1e-6);
    if coverage.verdict == Verdict::Abstain {
        assert!(pack.is_empty() && pack.tokens.is_empty());
    }
}

fn top(pack: &SpanPack) -> &str {
    pack.spans
        .iter()
        .max_by(|a, b| a.gain_bits.total_cmp(&b.gain_bits))
        .map_or("", |span| &span.text)
}

const MIXED: [&str; 8] = [
    "The billing service runs in Frankfurt. Its on-call rotation starts on Monday.",
    "The staging database listens on port 9317. Backups are written every night.",
    "fn parse_alpha_vector(input: &str) -> Result<AlphaVector, ParseError> { todo!() }",
    "本番環境は東京リージョンで稼働しています。障害時は大阪に切り替えます。",
    "田中さんは毎週金曜日にサーバーのメンテナンスを担当しています。",
    "検索エンジンの名前はクロノレゾナンスです。長い対話の記録に向いています。",
    "Release notes are drafted by Priya and reviewed by the platform team.",
    "The cafeteria serves lentil soup on Wednesdays.",
];

#[test]
fn english_queries_reach_the_answer_sentence() {
    let index = index(&MIXED);
    for (query, answer) in [
        ("Which port does the staging database use?", "port 9317"),
        ("Where does the billing service run?", "Frankfurt"),
        ("Who reviews the release notes?", "platform team"),
    ] {
        let pack = search(&index, query, 80);
        assert_ne!(pack.coverage.verdict, Verdict::Abstain, "{query}");
        assert!(top(&pack).contains(answer), "{query}: {:?}", pack.spans);
    }
}

#[test]
fn japanese_queries_need_no_segmentation() {
    let index = index(&MIXED);
    for (query, answer) in [
        ("本番環境はどのリージョンですか？", "東京リージョン"),
        ("サーバーのメンテナンスの担当は誰？", "田中さん"),
        ("検索エンジンの名前は？", "クロノレゾナンス"),
    ] {
        let pack = search(&index, query, 40);
        assert_ne!(pack.coverage.verdict, Verdict::Abstain, "{query}");
        assert!(top(&pack).contains(answer), "{query}: {:?}", pack.spans);
    }
}

#[test]
fn identifiers_match_across_case_width_and_separators() {
    let index = index(&MIXED);
    for query in [
        "alpha vector",
        "AlphaVector",
        "ＡｌｐｈａＶｅｃｔｏｒ",
        "PARSE_ALPHA_VECTOR",
    ] {
        let pack = search(&index, query, 120);
        assert!(top(&pack).contains("parse_alpha_vector"), "{query}");
    }
}

#[test]
fn rarer_evidence_gains_more_bits() {
    let mut texts: Vec<String> = (0..30)
        .map(|i| format!("deploy log entry {i} finished without incident"))
        .collect();
    texts.push("deploy of zircon-gateway was rolled back".into());
    let index: SpanIndex = texts
        .iter()
        .enumerate()
        .map(|(i, text)| SpanRecord::new(format!("r{i}"), text.as_str()))
        .collect();
    let pack = search(&index, "what happened to the zircon-gateway deploy", 400);
    assert!(top(&pack).contains("rolled back"));
    let noise = pack.spans.iter().filter(|s| s.text.contains("deploy log"));
    for span in noise {
        let best = pack.spans.iter().map(|s| s.gain_bits).fold(0.0, f64::max);
        assert!(span.gain_bits < best / 2.0);
    }
}

#[test]
fn repeated_statements_are_packed_once() {
    let index = index(&[
        "The vault key rotates every 90 days.",
        "the vault key  rotates every 90 days",
        "The vault key rotates every 90 days.",
        "The vault key is stored in the Osaka safe.",
    ]);
    let pack = search(&index, "How often does the vault key rotate?", 400);
    let repeats = pack
        .spans
        .iter()
        .filter(|s| s.text.contains("90 days"))
        .count();
    assert_eq!(repeats, 1, "{:?}", pack.spans);
    assert!(pack.spans.iter().any(|s| s.text.contains("Osaka")));
}

#[test]
fn changed_values_are_not_treated_as_repeats() {
    let index = index(&[
        "The relay port is 80.",
        "The relay port is 8080.",
        "The relay port is not 80.",
    ]);
    let pack = search(&index, "What is the relay port?", 400);
    assert_eq!(pack.spans.len(), 3, "{:?}", pack.spans);
}

#[test]
fn complementary_evidence_outranks_repetition() {
    let index = index(&[
        "Marisol repaired the kiln thermostat in the pottery studio.",
        "Marisol repaired the kiln thermostat in the pottery studio again.",
        "The invoice for the glaze shipment totals 412 dollars.",
    ]);
    let query = "Who repaired the kiln thermostat and what is the glaze shipment invoice?";
    let pack = search(&index, query, 400);
    let gain = |needle: &str| {
        let span = pack.spans.iter().find(|s| s.text.ends_with(needle));
        span.map_or(0.0, |s| s.gain_bits)
    };
    assert!(
        gain("412 dollars.") > 2.0 * gain("studio again."),
        "{pack:?}"
    );
    assert!(gain("pottery studio.") > 2.0 * gain("studio again."));
}

#[test]
fn unrelated_queries_pass_through_empty() {
    let index = index(&MIXED);
    for query in [
        "Who is Xylophonezebra?",
        "What is the capital of France?",
        "How do I bake sourdough bread at home?",
        "Explain the quantum hypervisor ontology",
        "フランスの首都はどこですか？",
        "美味しいカレーの作り方を教えてください",
    ] {
        let pack = search(&index, query, 500);
        assert_eq!(
            pack.coverage.verdict,
            Verdict::Abstain,
            "{query}: {:?}",
            pack.coverage
        );
        assert!(!pack.coverage.missing.is_empty(), "{query}");
        for part in &pack.coverage.missing {
            assert!(query.contains(part.as_str()));
        }
    }
}

#[test]
fn evidence_about_another_entity_does_not_answer() {
    let index = index(&["The serial number of the bronze ledger is NX-4411."]);
    let known = search(
        &index,
        "What is the serial number of the bronze ledger?",
        200,
    );
    assert_eq!(known.coverage.verdict, Verdict::Grounded);
    let unknown = search(&index, "What is the serial number of the Quetzalith?", 200);
    assert_eq!(unknown.coverage.verdict, Verdict::Abstain);
    assert!(unknown.coverage.missing.contains(&"Quetzalith".to_string()));
}

fn dialogue() -> SpanIndex {
    [
        (
            "s1",
            "2026-12-01",
            "Alice: Where did you go for the pottery retreat?",
        ),
        ("s1", "2026-12-01", "Bob: Shigaraki! We stayed four nights."),
        (
            "s1",
            "2026-12-01",
            "Alice: Sounds lovely, I should join next time.",
        ),
        (
            "s2",
            "2026-12-09",
            "Alice: I adopted a greyhound yesterday.",
        ),
        (
            "s2",
            "2026-12-09",
            "Bob: Congratulations! What is the name?",
        ),
        ("s3", "2026-12-15", "Bob: 昨日、新しい自転車を買いました。"),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (session, date, text))| {
        SpanRecord::new(format!("t{i}"), text)
            .with_source("chat")
            .with_session(session)
            .with_day(day(date))
    })
    .collect()
}

#[test]
fn replies_without_query_text_arrive_as_neighbors() {
    let index = dialogue();
    let mut query = SpanQuery::new("Where was the pottery retreat?", 200);
    let pack = index.search(&CharTokenizer, &query);
    assert_contract(&index, &pack, &CharTokenizer);
    let reply = pack.spans.iter().find(|s| s.record_id == "t1").unwrap();
    assert_eq!(reply.role, SpanRole::Neighbor);
    assert!(reply.text.contains("Shigaraki"));

    query.neighbor_turns = false;
    let pack = index.search(&CharTokenizer, &query);
    assert!(pack.spans.iter().all(|s| s.role == SpanRole::Direct));
}

#[test]
fn neighbors_stay_inside_their_session_and_source() {
    let index: SpanIndex = [
        ("a", "s", "the copper telescope arrived"),
        ("b", "s", "other channel chatter"),
        ("a", "s", "great, put it on the roof"),
        ("a", "t", "unrelated session opener"),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (source, session, text))| {
        SpanRecord::new(format!("{i}"), text)
            .with_source(source)
            .with_session(session)
    })
    .collect();
    let pack = search(&index, "copper telescope", 500);
    let ids: Vec<&str> = pack.spans.iter().map(|s| s.record_id.as_str()).collect();
    assert_eq!(ids, ["0", "2"]);
}

#[test]
fn calendar_days_match_records_and_resolved_mentions() {
    let index = dialogue();
    // The turn of the 9th says "yesterday", which is the 8th.
    let pack = search(&index, "What happened on 2026-12-08?", 200);
    assert!(top(&pack).contains("greyhound"), "{:?}", pack);

    let query =
        SpanQuery::new("What did we talk about yesterday?", 200).with_as_of(day("2026-12-16"));
    let pack = index.search(&CharTokenizer, &query);
    assert_contract(&index, &pack, &CharTokenizer);
    assert_eq!(pack.spans.last().unwrap().record_id, "t5");
    assert!(pack.spans.iter().all(|s| s.record_id != "t3"));
}

#[test]
fn relative_dates_are_grounded_only_in_the_rendering() {
    let index = dialogue();
    let mut query = SpanQuery::new("新しい自転車", 200);
    let pack = index.search(&CharTokenizer, &query);
    assert_contract(&index, &pack, &CharTokenizer);
    let span = pack.spans.iter().find(|s| s.record_id == "t5").unwrap();
    assert!(!span.text.contains("2026-12-14"));
    assert!(span.rendered.ends_with("[2026-12-14]"));

    query.ground_dates = false;
    let pack = index.search(&CharTokenizer, &query);
    assert!(pack.spans.iter().all(|s| s.rendered == s.text));
}

#[test]
fn spans_widen_with_the_budget() {
    let text = "# Ops\n\nIntro line about nothing.\n\n\
                Deploys are slow, and the canary threshold is 17 percent, which surprised us. \
                It was raised in spring.\nA second line follows.\n\nClosing words.";
    let index = index(&[text]);
    let mut last = 0;
    let mut seen = Vec::new();
    for budget in [30, 45, 90, 110, 140, 400] {
        let pack = search(&index, "canary threshold", budget);
        assert_eq!(pack.spans.len(), 1, "budget {budget}");
        let span = &pack.spans[0];
        assert!(span.text.contains("canary threshold"));
        assert!(span.text.len() >= last, "budget {budget}");
        last = span.text.len();
        seen.push(span.granularity);
    }
    assert!(seen.is_sorted(), "{seen:?}");
    assert_eq!(seen.first(), Some(&Granularity::Window));
    assert_eq!(seen.last(), Some(&Granularity::Record));
}

#[test]
fn long_records_yield_separate_distant_spans() {
    let filler = "Nothing of note occurred during this quiet interval. ".repeat(120);
    let text = format!(
        "The heliograph was installed in March. {filler}The heliograph mirror cracked in August."
    );
    let index = index(&[&text, "unrelated note"]);
    let pack = search(&index, "heliograph", 160);
    assert_eq!(pack.spans.len(), 2, "{:?}", pack.spans);
    assert!(pack.spans[0].text.contains("March"));
    assert!(pack.spans[1].text.contains("August"));
}

#[test]
fn budget_is_exact_for_every_tokenizer() {
    let mut index = dialogue();
    index.extend(MIXED.iter().map(|text| SpanRecord::new("m", *text)));
    fn sweep<T: Tokenizer>(index: &SpanIndex, tokenizer: &T) {
        for query in [
            "pottery retreat greyhound port 9317",
            "本番環境のリージョンとサーバーのメンテナンス",
            "staging database 自転車",
        ] {
            for budget in 0..120 {
                let pack = index.search(tokenizer, &SpanQuery::new(query, budget));
                assert_contract(index, &pack, tokenizer);
            }
            let pack = index.search(tokenizer, &SpanQuery::new(query, 2_000));
            assert!(!pack.is_empty(), "{query}");
        }
    }
    sweep(&index, &CharTokenizer);
    sweep(&index, &NaiveTokenizer);
    sweep(&index, &O200kTokenizer::new());
}

#[test]
fn results_are_deterministic_across_rebuilds() {
    let build = || {
        let mut index = dialogue();
        index.extend(MIXED.iter().map(|text| SpanRecord::new("m", *text)));
        index
    };
    let (first, second) = (build(), build());
    for query in [
        "staging port and billing service",
        "東京リージョンの障害",
        "nothing here",
    ] {
        let query = SpanQuery::new(query, 150);
        let expected = first.search(&CharTokenizer, &query);
        assert_eq!(first.search(&CharTokenizer, &query), expected);
        assert_eq!(second.search(&CharTokenizer, &query), expected);
    }
}

#[test]
fn empty_and_degenerate_inputs_abstain() {
    let empty = SpanIndex::new();
    assert!(empty.is_empty());
    assert_eq!(
        search(&empty, "anything", 100).coverage.verdict,
        Verdict::Abstain
    );

    let index = index(&["", "   \n ", "。", "real content about walruses"]);
    assert_eq!(index.len(), 4);
    for query in ["", " ", "?", "a", "。。。", "\u{0}", "🦭"] {
        let pack = search(&index, query, 100);
        assert_eq!(pack.coverage.verdict, Verdict::Abstain, "{query:?}");
    }
    // A zero budget empties the pack but not the verdict.
    let pack = search(&index, "walruses", 0);
    assert_eq!(pack.coverage.verdict, Verdict::Grounded);
    assert!(pack.is_empty());
}

#[test]
fn arbitrary_unicode_never_breaks_the_contract() {
    let alphabet: Vec<char> = "ab9 .,\n:_-「」。、東京都のアイウーｱＡ１İßﬁé🦭\u{200d}\u{301}\r\t"
        .chars()
        .collect();
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = |bound: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % bound as u64) as usize
    };
    for round in 0..150 {
        let mut text = |longest: usize| -> String {
            (0..random(longest))
                .map(|_| alphabet[random(alphabet.len())])
                .collect()
        };
        let records: Vec<String> = (0..6).map(|_| text(90)).collect();
        let mut query = text(40);
        if round % 2 == 0 {
            query = records[0].chars().skip(5).take(20).collect::<String>() + &query;
        }
        let index: SpanIndex = records
            .iter()
            .enumerate()
            .map(|(i, text)| {
                SpanRecord::new(format!("{i}"), text.as_str())
                    .with_session("s")
                    .with_day(20_000 + i as Day)
            })
            .collect();
        search(&index, &query, round);
    }
}
