//! Babelea CLI.
//!
//! Subcommands:
//! - `babelea run <file> <query> [--budget N] [--show-pack]`
//! - `babelea export <input.bfacts|input.txt> <out.bpack> [--pack NAME]`
//! - `babelea inspect <file.bpack>`
//! - `babelea query-pack <file.bpack> <query> [--top-k N] [--budget N] [--facet NAME] [--tombstone FILE] [--dedup] [--multihop] [--reason] [--profile FILE] [--show-pack]`
//! - `babelea serve <file.bpack> [--tombstone FILE] [--wal FILE] [--auto-compact N] [--mem-repo DIR] [--mount [domain:]name=FILE]`
//! - `babelea pipe <file.bpack> [--budget N] [--top-k N] [--bsrc FILE] [--gate] [--dedup] [--multihop] [--reason] [--emit-slots] [--profile FILE]`
//! - `babelea sync <dir> <file.bpack> [--manifest FILE]`
//! - `babelea tune <file.bpack> --queries <bench.jsonl> [--budget N] [--rounds R] [-o|--out tuning.json]`
//! - `babelea bench [<file.bpack>...] [--synthetic N] [--queries FILE] [--iters N] [--budget N] [--top-k N] [--profile FILE]`
//! - `babelea mem-ingest <repo_dir> [<input_file_or_text>] [--today YYYY-MM-DD] [--subject S] [--core] [--pin]`
//! - `babelea mem-decay <repo_dir> [--today YYYY-MM-DD]`
//! - `babelea mem-index <repo_dir>`
//! - `babelea diff <old.bpack> <new.bpack> [--json]`
//! - `babelea merge <base.bpack> <ours.bpack> <theirs.bpack> -o <out.bpack> [--json]`
//! - `babelea what-if <file.bpack> --change <expr|signature> [--json]`
//! - `babelea verify-proof <proof.bproof> --bsrc <file.bsrc> [--bpack <file.bpack>] [--tombstone FILE] [--json]`
//! - `babelea sigma-bench [--seed N] [--json]`
//! - `babelea compact-dag <file.bpack> [-o <out.dag.json|out.bpack>] [--tau-soft N] [--tau-hard N] [--bsrc FILE] [--tombstone FILE] [--json]`
//! - `babelea expand-node <file.bpack> [<node_or_fact_id>] [--node ID] [--span OFFSET:LEN] [--bsrc FILE] [--tombstone FILE] [--tau-soft N] [--tau-hard N] [--bproof FILE] [--issue-proof] [--proof-out FILE] [--max-bytes N] [--json]`
//! - `babelea draft-bench [<file.bpack>] [--pack FILE] [--synthetic N] [--prefix t1,t2,...] [--mtp t1,t2[:score]] [--iters N] [--max-depth D] [--max-branch B] [--max-nodes M] [--json]`
//! - `babelea uketori <bench|demo|hook> [--json]`

use babelea::atomize::SentenceAtomizer;
use babelea::bpack::{decode_bsrc_payload_bytes, write_bpack, write_bpack_bytes_atomic, Bpack, BsrcStore, BuildOptions, Tombstone};
use babelea::code::what_if::{
    analyze_counterfactual_what_if_with_tokenizer, CounterfactualWorkspace, HypotheticalChange,
    WhatIfConfig,
};
use babelea::code::{
    atomize_source_auto, call_edges_to_raw_facts, extract_call_edges, SyncManifest,
};
use babelea::fact::{Day, TokenId};
use babelea::federated::epistemic_diff::{diff_bpacks, diff_bpacks_with_tokenizer};
use babelea::federated::epistemic_merge::{
    three_way_merge_epistemic, three_way_merge_epistemic_with_tokenizer, EpistemicBranchInput,
};
use babelea::index::Index;
use babelea::ingest::{ingest, ingest_raw_facts, RawFact};
use babelea::ingest::Atomizer;
use babelea::neveremem::{
    apply_deterministic_decay, build_repository_index, ingest_raw_text_to_repo,
    inject_within_budget_with_tokenizer, load_memory_repo, refresh_repository_index_after_decay,
    IngestOptions,
};
use babelea::normalize::canonical_iso_date;
use babelea::overlay::OverlayEngine;
use babelea::pack::{
    assess_hit_confidence, gate_pack_text, pack, PackConfig, INSUFFICIENT_EVIDENCE_SENTINEL,
};
use babelea::reasoning::{
    extract_phonetic_tokens, reason_over_pack, search_bpack_extended, PackReasoningResult,
    PhoneticBpackIndex,
};
use babelea::retrieve::candidates_for_query;
use babelea::serialize::{serialize, split_pack_tokens_into_slots};
use babelea::serve::bproof::{
    hex_encode_32, verify_bproof_offline, BproofCertificate, BproofVerifyContext,
};
use babelea::serve::sigma_bench::run_sigma_benchmark_suite_with_tokenizer;
use babelea::serve::sigma_rpc::DEFAULT_SIGMA_BENCH_SEED;
use babelea::serve::{parse_json, serve_stdio, JsonVal};
use babelea::store::Store;
use babelea::text_norm::{DedupSignature, DEFAULT_DEDUP_THRESHOLD};
use babelea::fact::TokenBlock;
use babelea::tokenizer::{BvocabTokenizer, NaiveTokenizer, O200kTokenizer, PluggableBpeTokenizer, Tokenizer};

/// CLI default tokenizer: prefers zero-dependency `.bvocab` (via `$BABELEA_BVOCAB_PATH`
/// or standard search paths), then `O200kTokenizer`, with graceful `NaiveTokenizer` fallback.
enum CliTokenizer {
    Bvocab(Box<BvocabTokenizer>),
    O200k(O200kTokenizer),
    Naive(NaiveTokenizer),
}

impl CliTokenizer {
    fn fallback_label(&self) -> &'static str {
        match self {
            Self::Naive(_) => " (fallback)",
            _ => "",
        }
    }
}

impl Tokenizer for CliTokenizer {
    fn id(&self) -> &str {
        match self {
            Self::Bvocab(t) => t.id(),
            Self::O200k(t) => t.id(),
            Self::Naive(t) => t.id(),
        }
    }

    fn encode_fact(&self, text: &str) -> TokenBlock {
        match self {
            Self::Bvocab(t) => t.encode_fact(text),
            Self::O200k(t) => t.encode_fact(text),
            Self::Naive(t) => t.encode_fact(text),
        }
    }

    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        match self {
            Self::Bvocab(t) => t.encode_text(text),
            Self::O200k(t) => t.encode_text(text),
            Self::Naive(t) => t.encode_text(text),
        }
    }

    fn decode(&self, tokens: &[TokenId]) -> String {
        match self {
            Self::Bvocab(t) => t.decode(tokens),
            Self::O200k(t) => t.decode(tokens),
            Self::Naive(t) => t.decode(tokens),
        }
    }

    fn delimiter(&self) -> TokenId {
        match self {
            Self::Bvocab(t) => t.delimiter(),
            Self::O200k(t) => t.delimiter(),
            Self::Naive(t) => t.delimiter(),
        }
    }
}

fn resolve_cli_tokenizer() -> CliTokenizer {
    match BvocabTokenizer::load_from_env() {
        Ok(Some(tok)) => return CliTokenizer::Bvocab(Box::new(tok)),
        Ok(None) => {}
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(1);
        }
    }
    #[cfg(not(feature = "tiktoken"))]
    if let Some(tok) = BvocabTokenizer::discover_o200k() {
        return CliTokenizer::Bvocab(Box::new(tok));
    }
    if let Some(tok) = O200kTokenizer::try_new() {
        return CliTokenizer::O200k(tok);
    }
    eprintln!("warning: o200k_base failed to load; falling back to NaiveTokenizer");
    CliTokenizer::Naive(NaiveTokenizer)
}

fn ensure_pack_tokenizer_matches<T: Tokenizer>(pack: &Bpack, tok: &T, pack_path: &str) {
    if pack.num_facts() > 0 && !pack.verify_tokenizer(tok) {
        eprintln!(
            "error: tokenizer '{}' does not match pack '{pack_path}' header hash; set {} to the matching .bvocab file, build with `--features tiktoken`, or rebuild the pack",
            tok.id(),
            babelea::tokenizer::BVOCAB_ENV_VAR
        );
        std::process::exit(1);
    }
}
use babelea::tune::{
    build_synthetic_bpack, load_qa_tune_jsonl, pack_bpack_with_profile, run_bpack_benchmark,
    tune_bpack_profile, BpackTuningProfile,
};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn today() -> Day {
    (SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
        / 86_400) as Day
}

fn expand_tilde_path(raw: &str) -> String {
    if raw == "~" {
        if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            return Path::new(&home).to_string_lossy().into_owned();
        }
    } else if let Some(rest) = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\")) {
        if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            return Path::new(&home).join(rest).to_string_lossy().into_owned();
        }
    }
    raw.to_string()
}

fn unescape_tsv(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn run<T: Tokenizer>(tok: &T, path: &str, query: &str, budget: usize, show_pack: bool, note: &str) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("cannot read {path}: {e}");
        std::process::exit(1);
    });
    let mut store = Store::new();
    let mut index = Index::new();
    let ids = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        tok,
        &text,
        path,
        today(),
    );

    let query_tokens = tok.encode_text(query);
    let (scored, _seeds) = candidates_for_query(&store, &index, tok, query, &[], 64);
    let cfg = PackConfig {
        budget_tokens: budget,
        ..PackConfig::default()
    };
    let packed = pack(&store, &index, tok, &query_tokens, &scored, &cfg);
    let tokens = serialize(&store, &packed, tok.delimiter());

    println!("tokenizer: {}{}", tok.id(), note);
    println!("facts: {}", ids.len());
    println!("pack facts: {}", packed.facts.len());
    println!("pack tokens: {} (budget {})", tokens.len(), budget);
    if show_pack {
        println!("pack text:");
        println!("{}", tok.decode(&tokens));
    }
}

fn export_pack<T: Tokenizer>(
    tok: &T,
    input_path: &str,
    out_path: &str,
    default_pack: &str,
    note: &str,
) {
    let t0 = Instant::now();
    let text = std::fs::read_to_string(input_path).unwrap_or_else(|e| {
        eprintln!("cannot read {input_path}: {e}");
        std::process::exit(1);
    });
    let mut store = Store::new();
    let mut index = Index::new();
    let rec_day = today();

    if input_path.ends_with(".bfacts") || input_path.ends_with(".tsv") {
        let mut by_pack: BTreeMap<String, Vec<RawFact>> = BTreeMap::new();
        for (line_no, line) in text.lines().enumerate() {
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 5 {
                eprintln!(
                    "warning: skipping malformed line {} (<5 columns)",
                    line_no + 1
                );
                continue;
            }
            let pack_name = if cols[0].is_empty() {
                default_pack.to_string()
            } else {
                unescape_tsv(cols[0])
            };
            let title = if cols[1].is_empty() {
                None
            } else {
                Some(unescape_tsv(cols[1]))
            };
            let span_start = cols[2].parse::<usize>().unwrap_or(0);
            let span_end = cols[3].parse::<usize>().unwrap_or(0);
            let statement = unescape_tsv(cols[4]);
            let mut aliases = Vec::new();
            if cols.len() >= 6 && !cols[5].is_empty() {
                for pair in cols[5].split("||") {
                    if let Some((surf, alias)) = pair.split_once("::") {
                        let s = unescape_tsv(surf);
                        let a = unescape_tsv(alias);
                        if !s.is_empty() && !a.is_empty() {
                            aliases.push((s, a));
                        }
                    }
                }
            }
            by_pack.entry(pack_name).or_default().push(RawFact {
                statement,
                source_span: (span_start, span_end),
                aliases,
                title,
                ..Default::default()
            });
        }
        for (pack_name, raws) in by_pack {
            ingest_raw_facts(&mut store, &mut index, tok, &raws, &pack_name, rec_day);
        }
    } else {
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            tok,
            &text,
            default_pack,
            rec_day,
        );
    }

    let written = write_bpack(
        Path::new(out_path),
        &store,
        &index,
        tok,
        &BuildOptions::default(),
    )
    .unwrap_or_else(|e| {
        eprintln!("cannot write {out_path}: {e}");
        std::process::exit(1);
    });

    println!("tokenizer: {}{}", tok.id(), note);
    println!("facts compiled: {}", store.len());
    println!("output: {} ({} bytes)", out_path, written);
    println!("elapsed_ms: {:.2}", t0.elapsed().as_secs_f64() * 1000.0);
}

fn inspect_pack(path: &str) {
    let t0 = Instant::now();
    let pack = Bpack::open(Path::new(path)).unwrap_or_else(|e| {
        eprintln!("cannot open {path}: {e}");
        std::process::exit(1);
    });
    let h = pack.header();
    println!("file: {path}");
    println!("open_us: {}", t0.elapsed().as_micros());
    println!("version: {}", h.version);
    println!("tokenizer_hash: 0x{:016x}", h.tokenizer_hash);
    println!("num_facts: {}", h.num_facts);
    println!("num_entities: {}", h.num_entities);
    println!("doc_count: {}", h.doc_count);
    println!("checksum: 0x{:016x}", h.checksum);
    println!("facets ({}):", pack.facet_names().len());
    for (bit, name) in pack.facet_names() {
        println!("  bit {bit:2} (0x{:016x}): {name}", 1u64 << (*bit & 63));
    }
}

fn pack_hits_with_dedup<T: Tokenizer>(
    pack: &Bpack,
    tok: &T,
    hits: &[babelea::bpack::BpackHit],
    budget: usize,
) -> (Vec<u32>, Vec<TokenId>) {
    let delim = tok.delimiter();
    let mut selected = Vec::new();
    let mut out_tokens = Vec::new();
    let mut dedup_pool: Vec<DedupSignature> = Vec::new();
    for h in hits {
        let toks = pack.fact_tokens(h.dense_id);
        if toks.is_empty() {
            continue;
        }
        let delim_cost = if selected.is_empty() { 0 } else { 1 };
        if out_tokens.len() + delim_cost + toks.len() > budget {
            continue;
        }
        let decoded = tok.decode(&toks);
        let sig = DedupSignature::from_text(&decoded);
        if sig.is_near_duplicate_of(&dedup_pool, DEFAULT_DEDUP_THRESHOLD) {
            continue;
        }
        dedup_pool.push(sig);
        if delim_cost == 1 {
            out_tokens.push(delim);
        }
        out_tokens.extend_from_slice(&toks);
        selected.push(h.dense_id);
    }
    (selected, out_tokens)
}

#[allow(clippy::too_many_arguments)]
fn query_pack<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    query: &str,
    top_k: usize,
    budget: usize,
    facet: Option<&str>,
    tomb_path: Option<&str>,
    dedup: bool,
    multihop: bool,
    reason: bool,
    profile_path: Option<&str>,
    show_pack: bool,
    note: &str,
) {
    let t_open = Instant::now();
    let pack = Bpack::open(Path::new(pack_path)).unwrap_or_else(|e| {
        eprintln!("cannot open {pack_path}: {e}");
        std::process::exit(1);
    });
    let open_us = t_open.elapsed().as_micros();

    ensure_pack_tokenizer_matches(&pack, tok, pack_path);

    let facet_filter = facet.map(|name| {
        pack.facet_mask_for_pack(name).unwrap_or_else(|| {
            eprintln!("unknown facet '{name}'");
            std::process::exit(2);
        })
    });
    let tomb = tomb_path.map(|tp| {
        Tombstone::load_from_path(Path::new(tp)).unwrap_or_else(|e| {
            eprintln!("cannot load tombstone {tp}: {e}");
            std::process::exit(1);
        })
    });
    let profile = profile_path.map(|pp| {
        BpackTuningProfile::load_json(Path::new(pp)).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        })
    });

    let t_q = Instant::now();
    let (hits_len, packed_count, packed_tokens, stats_opt) = if let Some(prof) = &profile {
        let out = pack_bpack_with_profile(
            &pack,
            tok,
            query,
            budget,
            facet_filter,
            tomb.as_ref(),
            None,
            prof,
            false,
        );
        let slot_cnt = split_pack_tokens_into_slots(tok, &out.tokens).len();
        (out.hit_count, slot_cnt, out.tokens, None)
    } else {
        let need_phon = !extract_phonetic_tokens(query).is_empty() || multihop || reason;
        let phon_idx = if need_phon {
            Some(PhoneticBpackIndex::build(&pack, tok))
        } else {
            None
        };
        let (hits, stats) = search_bpack_extended(
            &pack,
            tok,
            phon_idx.as_ref(),
            query,
            facet_filter,
            tomb.as_ref(),
            top_k,
            multihop || reason,
        );
        let (selected, packed_tokens) = if dedup {
            pack_hits_with_dedup(&pack, tok, &hits, budget)
        } else {
            pack.pack_tokens_within_budget(&hits, tok.delimiter(), budget)
        };
        (hits.len(), selected.len(), packed_tokens, Some(stats))
    };
    let query_us = t_q.elapsed().as_micros();

    println!("tokenizer: {}{}", tok.id(), note);
    println!("mmap_open_us: {open_us}");
    println!("query_us: {query_us}");
    if let Some(stats) = stats_opt {
        println!(
            "wand_stats: docs_scored={} blocks_skipped={} blocks_decoded={}",
            stats.docs_scored, stats.blocks_skipped, stats.blocks_decoded
        );
    }
    println!("hits: {}, packed: {}", hits_len, packed_count);
    println!("pack_tokens: {} (budget {})", packed_tokens.len(), budget);
    if reason {
        let slots = split_pack_tokens_into_slots(tok, &packed_tokens);
        if slots.is_empty() {
            println!("passthrough: true");
            println!("reasoning_abstain: false");
        } else {
            let r = reason_over_pack(query, &slots);
            println!("passthrough: false");
            println!("reasoning_abstain: {}", r.abstain);
            if let Some(ar) = r.abstain_reason {
                println!("abstain_reason: {ar}");
            }
            if let Some(syn) = r.best_synthesis {
                println!("synthesized: {syn}");
            }
        }
    }
    if show_pack {
        println!("pack text:");
        println!("{}", tok.decode(&packed_tokens));
    }
}

fn parse_mount_spec(spec: &str) -> (String, babelea::federated::PackDomain, String) {
    use babelea::federated::PackDomain;
    let Some((lhs, path)) = spec.split_once('=') else {
        eprintln!("invalid --mount '{spec}' (expected [domain:]name=path.bpack)");
        std::process::exit(2);
    };
    let expanded = expand_tilde_path(path);
    if let Some((dom_s, name)) = lhs.split_once(':') {
        let dom = match dom_s.to_ascii_lowercase().as_str() {
            "code" => PackDomain::Code,
            "memory" | "mem" => PackDomain::Memory,
            "knowledge" | "know" => PackDomain::Knowledge,
            _ => PackDomain::General,
        };
        (name.to_string(), dom, expanded)
    } else {
        (lhs.to_string(), PackDomain::General, expanded)
    }
}


fn eval_smoke_pack<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    cases_path: &str,
    peer_mounts: &[String],
    budget_tokens: usize,
    top_k: usize,
) {
    let mut engine = OverlayEngine::open(Path::new(pack_path), None).unwrap_or_else(|e| {
        eprintln!("error: failed to open {pack_path}: {e}");
        std::process::exit(1);
    });
    for mspec in peer_mounts {
        let (mname, mdom, mpath) = parse_mount_spec(mspec);
        let expanded = expand_tilde_path(&mpath);
        let peer_eng = OverlayEngine::open(Path::new(&expanded), None).unwrap_or_else(|e| {
            eprintln!("error: failed to open mount {mname}={expanded}: {e}");
            std::process::exit(1);
        });
        engine.add_peer_mount(mname, mdom, peer_eng);
    }

    let raw = std::fs::read_to_string(cases_path).unwrap_or_else(|e| {
        eprintln!("error: failed to read cases file {cases_path}: {e}");
        std::process::exit(1);
    });

    let mut total = 0usize;
    let mut passed = 0usize;
    for (line_idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        total += 1;
        let val = match babelea::serve::parse_json(trimmed) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("FAIL line {}: invalid JSON: {e}", line_idx + 1);
                continue;
            }
        };
        let Some(query) = val.get("query").and_then(|v| v.as_str()) else {
            eprintln!("FAIL line {}: missing string field 'query'", line_idx + 1);
            continue;
        };
        let mode = val
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("query");
        let expect_top = val.get("expect_top_contains").and_then(|v| v.as_str());
        let forbid_top = val.get("forbid_top_contains").and_then(|v| v.as_str());
        let expect_pt = val.get("expect_passthrough").and_then(|v| v.as_bool());
        if expect_top.is_none() && forbid_top.is_none() && expect_pt.is_none() {
            eprintln!(
                "FAIL line {} ({query:?}): no assertion fields specified (set expect_top_contains, forbid_top_contains, or expect_passthrough)",
                line_idx + 1
            );
            continue;
        }
        let max_waves = val
            .get("max_waves")
            .and_then(|v| v.as_usize())
            .unwrap_or(3);

        let (passthrough, top_text) = match mode {
            "stigmergy" => {
                let res = engine.stigmergic_pack(tok, query, &[], budget_tokens, top_k, max_waves);
                let top = res
                    .slots
                    .first()
                    .cloned()
                    .unwrap_or_else(|| res.intrinsic_premise.clone());
                (res.passthrough, top)
            }
            "query" => {
                let (hits, _) = engine.search(tok, query, &[], None, top_k);
                let top = hits
                    .first()
                    .map(|h| engine.hit_text(tok, h))
                    .unwrap_or_default();
                (hits.is_empty(), top)
            }
            other => {
                eprintln!(
                    "FAIL line {} ({query:?}): unsupported mode {other:?} (expected 'query' or 'stigmergy')",
                    line_idx + 1
                );
                continue;
            }
        };

        let mut errs: Vec<String> = Vec::new();
        if let Some(exp_pt) = expect_pt {
            if passthrough != exp_pt {
                errs.push(format!(
                    "expected passthrough={exp_pt}, got passthrough={passthrough} (top={top_text:?})"
                ));
            }
        }
        if let Some(needle) = expect_top {
            if !top_text.contains(needle) {
                errs.push(format!(
                    "expected top to contain {needle:?}, got {top_text:?}"
                ));
            }
        }
        if let Some(needle) = forbid_top {
            if top_text.contains(needle) {
                errs.push(format!(
                    "forbidden substring {needle:?} found in top {top_text:?}"
                ));
            }
        }

        if errs.is_empty() {
            passed += 1;
        } else {
            eprintln!("FAIL line {} ({query:?}): {}", line_idx + 1, errs.join("; "));
        }
    }

    if total == 0 {
        eprintln!("error: no smoke cases found in {cases_path}");
        std::process::exit(1);
    }
    if passed == total {
        println!("eval-smoke: PASS ({passed}/{total})");
    } else {
        eprintln!("eval-smoke: FAIL ({passed}/{total})");
        std::process::exit(1);
    }
}

fn serve_pack<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    tomb_path: Option<&str>,
    wal_path: Option<&str>,
    auto_compact: Option<usize>,
    mem_repo: Option<&str>,
    peer_mounts: &[String],
) {
    let mut engine = OverlayEngine::open_or_create_with_wal(
        Path::new(pack_path),
        tomb_path.map(Path::new),
        wal_path.map(Path::new),
        tok,
    )
    .unwrap_or_else(|e| {
        eprintln!("cannot open or initialize {pack_path}: {e}");
        std::process::exit(1);
    });
    if let Some(threshold) = auto_compact {
        engine.set_auto_compact(threshold, Path::new(pack_path).to_path_buf());
    }
    if let Some(mr) = mem_repo {
        engine.set_mem_repo(Path::new(mr).to_path_buf());
    }
    for mspec in peer_mounts {
        let (mname, mdom, mpath) = parse_mount_spec(mspec);
        let peer_eng = OverlayEngine::open(Path::new(&mpath), None).unwrap_or_else(|e| {
            eprintln!("cannot open peer mount {mpath}: {e}");
            std::process::exit(1);
        });
        engine.add_peer_mount(mname, mdom, peer_eng);
    }
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    if let Err(e) = serve_stdio(&mut engine, tok, stdin.lock(), stdout.lock()) {
        eprintln!("serve error: {e}");
        std::process::exit(1);
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[allow(clippy::too_many_arguments)]
fn format_pipe_jsonl_record(
    id_str: &str,
    query: &str,
    final_text: &str,
    token_len: usize,
    hits_len: usize,
    passthrough: bool,
    confidence: &str,
    coverage: f64,
    latency_us: u128,
    slots: Option<&[String]>,
    reasoning: Option<&PackReasoningResult>,
) -> String {
    let mut rec = format!(
        "{{\"id\":{},\"query\":{},\"passthrough\":{},\"pack\":{},\"tokens\":{},\"hits\":{},\"confidence\":{},\"coverage\":{:.3},\"latency_us\":{}",
        json_escape(id_str),
        json_escape(query),
        passthrough,
        json_escape(final_text),
        token_len,
        hits_len,
        json_escape(confidence),
        coverage,
        latency_us
    );
    if let Some(sl) = slots {
        rec.push_str(",\"slots\":[");
        for (i, item) in sl.iter().enumerate() {
            if i > 0 {
                rec.push(',');
            }
            rec.push_str(&json_escape(item));
        }
        rec.push(']');
    }
    if let Some(r) = reasoning {
        let eff_abstain = if passthrough {
            false
        } else {
            r.abstain || confidence == "insufficient"
        };
        rec.push_str(&format!(",\"abstain\":{eff_abstain}"));
        if !eff_abstain {
            rec.push_str(",\"abstain_reason\":null");
        } else {
            match r.abstain_reason {
                Some(ar) => rec.push_str(&format!(",\"abstain_reason\":{}", json_escape(ar))),
                None if confidence == "insufficient" => {
                    rec.push_str(",\"abstain_reason\":\"insufficient_pack_confidence\"");
                }
                None => rec.push_str(",\"abstain_reason\":null"),
            }
        }
        match &r.best_synthesis {
            Some(syn) if !eff_abstain && !passthrough => {
                rec.push_str(&format!(",\"synthesized\":{}", json_escape(syn)));
            }
            _ => rec.push_str(",\"synthesized\":null"),
        }
    }
    rec.push('}');
    rec
}

/// U7 + PR #6 backport: High-throughput single-process JSONL batch stream (`babelea pipe`)
/// with native `"query"` passthrough, optional `--emit-slots`, `--dedup`, and `--profile`.
#[allow(clippy::too_many_arguments)]
fn pipe_pack<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    default_budget: usize,
    default_top_k: usize,
    bsrc_path: Option<&str>,
    gate_insufficient: bool,
    dedup: bool,
    default_multihop: bool,
    default_reason: bool,
    emit_slots: bool,
    profile_path: Option<&str>,
) {
    use std::io::{BufRead, Write};
    let pack = Bpack::open(Path::new(pack_path)).unwrap_or_else(|e| {
        eprintln!("cannot open {pack_path}: {e}");
        std::process::exit(1);
    });
    ensure_pack_tokenizer_matches(&pack, tok, pack_path);
    let bsrc = bsrc_path.map(|p| {
        BsrcStore::open(Path::new(p)).unwrap_or_else(|e| {
            eprintln!("cannot open .bsrc {p}: {e}");
            std::process::exit(1);
        })
    });
    let profile = profile_path.map(|pp| {
        BpackTuningProfile::load_json(Path::new(pp)).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        })
    });
    let phon_idx = PhoneticBpackIndex::build(&pack, tok);

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());

    for (line_idx, line_res) in stdin.lock().lines().enumerate() {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (id_str, query, budget, top_k, facet_mask, line_multihop, line_reason) =
            if trimmed.starts_with('{') {
                match parse_json(trimmed) {
                    Ok(v) => {
                        let id = v
                            .get("id")
                            .and_then(|x| {
                                x.as_str()
                                    .map(str::to_string)
                                    .or_else(|| x.as_u64().map(|n| n.to_string()))
                            })
                            .unwrap_or_else(|| line_idx.to_string());
                        let q = v
                            .get("query")
                            .and_then(|x| x.as_str())
                            .unwrap_or("")
                            .to_string();
                        let b = v
                            .get("budget")
                            .and_then(|x| x.as_usize())
                            .unwrap_or(default_budget);
                        let k = v
                            .get("top_k")
                            .and_then(|x| x.as_usize())
                            .unwrap_or(default_top_k);
                        // Fail-closed facet resolution: non-empty unknown or non-string facet => Some(0).
                        let fm = match v.get("facet") {
                            None | Some(babelea::serve::JsonVal::Null) => None,
                            Some(babelea::serve::JsonVal::Str(f)) if f.is_empty() => None,
                            Some(babelea::serve::JsonVal::Str(f)) => {
                                Some(pack.facet_mask_for_pack(f).unwrap_or(0))
                            }
                            Some(_) => Some(0),
                        };
                        let r = v
                            .get("reason")
                            .and_then(|x| x.as_bool())
                            .unwrap_or(default_reason);
                        let mh = v
                            .get("multihop")
                            .and_then(|x| x.as_bool())
                            .unwrap_or(default_multihop || r);
                        (id, q, b, k, fm, mh, r)
                    }
                    Err(_) => (
                        line_idx.to_string(),
                        trimmed.to_string(),
                        default_budget,
                        default_top_k,
                        None,
                        default_multihop || default_reason,
                        default_reason,
                    ),
                }
            } else {
                (
                    line_idx.to_string(),
                    trimmed.to_string(),
                    default_budget,
                    default_top_k,
                    None,
                    default_multihop || default_reason,
                    default_reason,
                )
            };

        let t0 = Instant::now();

        let (packed_tokens, final_text, hits_len, conf_str, coverage, gated) =
            if let Some(prof) = &profile {
                let mut eff_prof = prof.clone();
                if top_k != default_top_k {
                    eff_prof.top_k = top_k;
                }
                let res = pack_bpack_with_profile(
                    &pack,
                    tok,
                    &query,
                    budget,
                    facet_mask,
                    None,
                    bsrc.as_ref(),
                    &eff_prof,
                    gate_insufficient,
                );
                let c_str = res.confidence.level.as_str();
                let cov = res.confidence.query_coverage;
                (
                    res.tokens,
                    res.text,
                    res.hit_count,
                    c_str,
                    cov,
                    gate_insufficient && res.gated,
                )
            } else {
                let (hits, _stats) = search_bpack_extended(
                    &pack,
                    tok,
                    Some(&phon_idx),
                    &query,
                    facet_mask,
                    None,
                    top_k,
                    line_multihop,
                );

                let packed_tokens = if bsrc.is_some() {
                    pack.pack_with_verbatim_promotion(tok, &hits, budget, bsrc.as_ref(), 1)
                } else if dedup {
                    pack_hits_with_dedup(&pack, tok, &hits, budget).1
                } else {
                    pack.pack_tokens_within_budget(&hits, tok.delimiter(), budget)
                        .1
                };

                let scored_items: Vec<(f64, Vec<u32>)> = hits
                    .iter()
                    .take(8)
                    .map(|h| (h.score, pack.fact_tokens(h.dense_id)))
                    .collect();
                let conf = assess_hit_confidence(tok, &query, &scored_items);
                let raw_text = tok.decode(&packed_tokens);
                let is_gated =
                    gate_insufficient && conf.level == babelea::pack::PackConfidence::Insufficient;
                let final_text = if gate_insufficient {
                    gate_pack_text(&conf, &raw_text)
                } else {
                    raw_text
                };
                (
                    packed_tokens,
                    final_text,
                    hits.len(),
                    conf.level.as_str(),
                    conf.query_coverage,
                    is_gated,
                )
            };
        let latency_us = t0.elapsed().as_micros();

        let raw_slots = if emit_slots || line_reason {
            split_pack_tokens_into_slots(tok, &packed_tokens)
        } else {
            Vec::new()
        };
        let reasoning_opt = if line_reason {
            Some(reason_over_pack(&query, &raw_slots))
        } else {
            None
        };
        let eff_gated = gated
            || (gate_insufficient && reasoning_opt.as_ref().is_some_and(|r| r.abstain));
        let eff_final_text = if eff_gated {
            INSUFFICIENT_EVIDENCE_SENTINEL.to_string()
        } else {
            final_text
        };
        let slot_vec = if emit_slots {
            if eff_gated {
                Some(Vec::new())
            } else {
                Some(raw_slots)
            }
        } else {
            None
        };

        let passthrough = !eff_gated && packed_tokens.is_empty();
        let rec = format_pipe_jsonl_record(
            &id_str,
            &query,
            &eff_final_text,
            packed_tokens.len(),
            hits_len,
            passthrough,
            conf_str,
            coverage,
            latency_us,
            slot_vec.as_deref(),
            reasoning_opt.as_ref(),
        );
        if let Err(e) = writeln!(out, "{rec}").and_then(|_| out.flush()) {
            if e.kind() == std::io::ErrorKind::BrokenPipe {
                break;
            }
            eprintln!("pipe write error: {e}");
            std::process::exit(1);
        }
    }
}

fn collect_file_symbols_for_sync(rel: &str, content: &str, out: &mut std::collections::HashSet<String>) {
    for raw_line in content.lines() {
        let trimmed = raw_line.trim();
        let name = if rel.ends_with(".rs") {
            trimmed.find("fn ").map(|pos| {
                trimmed[pos + 3..]
                    .trim_start()
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect::<String>()
            })
        } else if rel.ends_with(".py") {
            trimmed.find("def ").map(|pos| {
                trimmed[pos + 4..]
                    .trim_start()
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect::<String>()
            })
        } else if rel.ends_with(".ts")
            || rel.ends_with(".tsx")
            || rel.ends_with(".js")
            || rel.ends_with(".jsx")
        {
            trimmed.find("function ").map(|pos| {
                trimmed[pos + 9..]
                    .trim_start()
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect::<String>()
            })
        } else if rel.ends_with(".go") {
            trimmed.strip_prefix("func ").map(|rest| {
                let r = rest.trim_start();
                let after = if r.starts_with('(') {
                    r.find(')').map(|i| r[i + 1..].trim_start()).unwrap_or(r)
                } else {
                    r
                };
                after
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect::<String>()
            })
        } else {
            None
        };
        if let Some(ident) = name {
            if ident.len() >= 2 {
                out.insert(ident);
            }
        }
    }
}

/// U8: Incremental directory sync with cross-language AST + Call-Graph extraction (`babelea sync`).
fn sync_dir_inner<T: Tokenizer>(
    tok: &T,
    dir_path: &str,
    pack_path: &str,
    manifest_path: &str,
    trust_tier: babelea::ingest::biba_manifest::TrustTier,
) -> Result<(usize, usize, usize, usize), String> {
    let root = Path::new(dir_path);
    let manifest_p = Path::new(manifest_path);
    let old_manifest = match SyncManifest::load(manifest_p) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => SyncManifest::default(),
        Err(e) => return Err(format!("cannot load manifest {manifest_path}: {e}")),
    };
    let pack_p = Path::new(pack_path);
    let initial = !pack_p.exists();
    let mut known = std::collections::HashSet::new();
    // Bound retained source bytes independently of repository size.
    const SOURCE_CACHE_BYTES: usize = 8 * 1024 * 1024;
    let mut remaining = SOURCE_CACHE_BYTES;
    let mut sources = std::collections::HashMap::new();
    let (diff, new_manifest) = old_manifest
        .diff_directory_with_contents(root, |rel, bytes| {
            // A fresh build always needs symbols. Scan them while the bytes
            // are hot, even for files too large to retain. Invalid UTF-8 is
            // reported by load_facts before the pack is written.
            if initial {
                if let Ok(text) = std::str::from_utf8(&bytes) {
                    collect_file_symbols_for_sync(rel, text, &mut known);
                }
            }
            if !bytes.is_empty() && bytes.capacity() <= remaining {
                remaining -= bytes.capacity();
                sources.insert(rel.to_owned(), bytes);
            }
        })
        .map_err(|e| format!("cannot scan {dir_path}: {e}"))?;

    let rec_day = today();
    if !initial {
        // A no-op or deletion-only sync needs no call graph. Otherwise
        // collect symbols from unchanged files too, without hashing twice.
        if diff.added.is_empty() && diff.modified.is_empty() {
            sources.clear();
        } else {
            for (rel, hash) in &new_manifest.files {
                let uncached;
                let text = if let Some(bytes) = sources.get(rel) {
                    std::str::from_utf8(bytes).map_err(|e| format!("cannot read {rel}: {e}"))?
                } else {
                    uncached = std::fs::read_to_string(root.join(rel))
                        .map_err(|e| format!("cannot read {rel}: {e}"))?;
                    &uncached
                };
                collect_file_symbols_for_sync(rel, text, &mut known);
                if old_manifest.files.get(rel) == Some(hash) {
                    sources.remove(rel);
                }
            }
        }
    }

    let mut load_facts = |rel: &str| -> std::io::Result<Vec<RawFact>> {
        let Some(&expected_hash) = new_manifest.files.get(rel) else {
            return Ok(Vec::new()); // Deleted file.
        };
        let content = if let Some(bytes) = sources.remove(rel) {
            String::from_utf8(bytes).map_err(|e| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{rel}: {e}"))
            })?
        } else {
            let text = std::fs::read_to_string(root.join(rel))?;
            if babelea::fact::fnv1a(text.as_bytes()) != expected_hash {
                return Err(std::io::Error::other(format!("{rel} changed during sync")));
            }
            text
        };
        let mut raws = atomize_source_auto(rel, &content);
        let edges = extract_call_edges(rel, &content, &known);
        raws.extend(call_edges_to_raw_facts(&edges));
        if raws.is_empty() {
            raws = SentenceAtomizer.atomize(&content);
        }
        if trust_tier <= babelea::ingest::biba_manifest::TrustTier::L0Staging {
            raws.retain_mut(
                |raw| match babelea::ingest::ingest_gate::quarantine_untrusted_statement(
                    &raw.statement,
                ) {
                    babelea::ingest::ingest_gate::QuarantineVerdict::CleanData(clean) => {
                        raw.statement = clean;
                        true
                    }
                    babelea::ingest::ingest_gate::QuarantineVerdict::QuarantinedDirective {
                        ..
                    } => false,
                },
            );
        }
        for raw in &mut raws {
            if raw.title.is_none() {
                raw.title = Some(rel.to_owned());
            }
        }
        Ok(raws)
    };

    if initial {
        let mut store = Store::new();
        let mut index = Index::new();
        for rel in new_manifest.files.keys() {
            let raws = load_facts(rel).map_err(|e| format!("cannot read {rel}: {e}"))?;
            ingest_raw_facts(&mut store, &mut index, tok, &raws, rel, rec_day);
        }
        write_bpack(pack_p, &store, &index, tok, &BuildOptions::default())
            .map_err(|e| format!("cannot write {pack_path}: {e}"))?;
        OverlayEngine::open(pack_p, None)
            .and_then(|mut eng| eng.set_base_trust_tier(trust_tier))
            .map_err(|e| format!("cannot record the trust tier of {pack_path}: {e}"))?;
    } else if !diff.added.is_empty() || !diff.modified.is_empty() || !diff.deleted.is_empty() {
        let auto_tomb = pack_p.with_extension("btomb");
        let auto_wal = pack_p.with_extension("bwal");
        let tomb_opt = if auto_tomb.exists() {
            Some(auto_tomb.as_path())
        } else {
            None
        };
        let wal_opt = if auto_wal.exists() {
            Some(auto_wal.as_path())
        } else {
            None
        };
        let mut eng = OverlayEngine::open_with_wal(pack_p, tomb_opt, wal_opt, tok)
            .map_err(|e| format!("cannot open {pack_path}: {e}"))?;
        let paths: Vec<_> = diff
            .deleted
            .iter()
            .chain(&diff.added)
            .chain(&diff.modified)
            .map(String::as_str)
            .collect();
        eng.refresh_source_files_with_tier(tok, &paths, trust_tier, load_facts)
            .map_err(|e| format!("cannot refresh source files: {e}"))?;
        eng.compact_to_path(tok, pack_p)
            .map_err(|e| format!("cannot compact {pack_path}: {e}"))?;
    }

    new_manifest
        .save(manifest_p)
        .map_err(|e| format!("cannot save manifest {manifest_path}: {e}"))?;
    Ok((
        diff.added.len(),
        diff.modified.len(),
        diff.deleted.len(),
        new_manifest.files.len(),
    ))
}

fn sync_dir<T: Tokenizer>(
    tok: &T,
    dir_path: &str,
    pack_path: &str,
    manifest_path: &str,
    trust_tier: babelea::ingest::biba_manifest::TrustTier,
) {
    let t0 = Instant::now();
    let (added, modified, deleted, total_files) =
        sync_dir_inner(tok, dir_path, pack_path, manifest_path, trust_tier).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        });
    println!(
        "sync complete: added={added} modified={modified} deleted={deleted} total_files={total_files} trust_tier={} elapsed_ms={:.2}",
        trust_tier.as_str(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
}

fn run_tune_cmd<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    queries_path: &str,
    budget: usize,
    rounds: usize,
    out_path: Option<&str>,
) {
    let t0 = Instant::now();
    let pack = Bpack::open(Path::new(pack_path)).unwrap_or_else(|e| {
        eprintln!("cannot open {pack_path}: {e}");
        std::process::exit(1);
    });
    ensure_pack_tokenizer_matches(&pack, tok, pack_path);
    let cases = load_qa_tune_jsonl(Path::new(queries_path)).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    });
    let rep = tune_bpack_profile(
        &pack,
        tok,
        &cases,
        budget,
        BpackTuningProfile::default(),
        rounds,
    );
    if let Some(op) = out_path {
        rep.best_profile
            .save_json(Path::new(op))
            .unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1);
            });
        println!("saved_profile: {op}");
    }
    println!(
        "tune_complete: cases={} initial_score={:.4} final_score={:.4} elapsed_ms={:.2}",
        rep.cases,
        rep.initial_score,
        rep.final_score,
        t0.elapsed().as_secs_f64() * 1000.0
    );
    print!("{}", rep.best_profile.to_json_pretty());
}

fn load_bench_queries(path: &Path) -> Vec<String> {
    let raw = std::fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("cannot read {}: {e}", path.display());
        std::process::exit(1);
    });
    let mut out = Vec::new();
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if t.starts_with('{') {
            if let Ok(v) = parse_json(t) {
                if let Some(q) = v.get("query").and_then(|x| x.as_str()) {
                    if !q.trim().is_empty() {
                        out.push(q.trim().to_string());
                    }
                }
            }
        } else {
            out.push(t.to_string());
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_bench_cmd<T: Tokenizer + Sync>(
    tok: &T,
    pack_paths: &[String],
    synthetic_facts: Option<usize>,
    queries_path: Option<&str>,
    iters: usize,
    budget: usize,
    top_k: usize,
    profile_path: Option<&str>,
) {
    let packs: Vec<Bpack> = if !pack_paths.is_empty() {
        pack_paths
            .iter()
            .map(|p| {
                Bpack::open(Path::new(p)).unwrap_or_else(|e| {
                    eprintln!("cannot open {p}: {e}");
                    std::process::exit(1);
                })
            })
            .collect()
    } else {
        let n = synthetic_facts.unwrap_or(1_000);
        vec![build_synthetic_bpack(tok, n)]
    };

    let queries = queries_path
        .map(|p| load_bench_queries(Path::new(p)))
        .unwrap_or_default();
    let profile = profile_path.map(|pp| {
        BpackTuningProfile::load_json(Path::new(pp)).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        })
    });
    if profile.is_some() && packs.len() > 1 {
        let ignored = ignored_profile_flags("bench", false, false, false, true);
        if !ignored.is_empty() {
            eprintln!(
                "warning: bench with {} shards ignores: {}",
                packs.len(),
                ignored.join(", ")
            );
        }
    }

    let rep = run_bpack_benchmark(
        packs,
        tok,
        &queries,
        iters,
        budget,
        top_k,
        profile.as_ref(),
    );
    println!(
        "babelea bench: shards={} total_facts={} queries={} budget={} top_k={}",
        rep.shards, rep.total_facts, rep.queries_executed, rep.budget_tokens, rep.top_k
    );
    println!(
        "throughput: {:.1} queries/sec (elapsed {:.2} ms)",
        rep.qps, rep.elapsed_ms
    );
    println!(
        "latency_us: mean={:.1} p50={} p95={} p99={}",
        rep.mean_us, rep.p50_us, rep.p95_us, rep.p99_us
    );
    println!(
        "efficiency: avg_packed_tokens={:.1} wand_block_skip={:.1}%",
        rep.avg_packed_tokens,
        rep.wand_skip_ratio * 100.0
    );
}

fn extract_text_from_json_content(val: &babelea::serve::JsonVal) -> Option<String> {
    if let Some(s) = val.as_str() {
        let t = s.trim();
        return if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        };
    }
    if let Some(arr) = val.as_arr() {
        let mut parts = Vec::new();
        for item in arr {
            if let Some(s) = item.as_str() {
                if !s.trim().is_empty() {
                    parts.push(s.trim().to_string());
                }
            } else if item.get("type").and_then(|x| x.as_str()) == Some("text")
                || item.get("text").is_some()
            {
                if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                    if !t.trim().is_empty() {
                        parts.push(t.trim().to_string());
                    }
                }
            }
        }
        if !parts.is_empty() {
            return Some(parts.join("\n"));
        }
    }
    None
}

/// Largest hook payload, and largest part of a transcript, that is read into memory.
const MAX_HOOK_INPUT_BYTES: u64 = 16 * 1024 * 1024;

fn read_hook_stdin(input: impl std::io::Read) -> std::io::Result<String> {
    use std::io::Read;
    let mut buf = Vec::new();
    input.take(MAX_HOOK_INPUT_BYTES + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > MAX_HOOK_INPUT_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("hook input is larger than {MAX_HOOK_INPUT_BYTES} bytes"),
        ));
    }
    String::from_utf8(buf).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

/// The whole lines within the last `max` bytes of `path`.
fn read_file_tail(path: &Path, max: u64) -> std::io::Result<String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "not a regular file"));
    }
    let skipped = meta.len().saturating_sub(max);
    file.seek(SeekFrom::Start(skipped))?;
    let mut buf = Vec::new();
    file.take(max).read_to_end(&mut buf)?;
    if skipped > 0 {
        let first_line = buf.iter().position(|&b| b == b'\n').map_or(buf.len(), |n| n + 1);
        buf.drain(..first_line);
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn extract_from_transcript_jsonl(path: &str) -> Option<String> {
    let expanded = expand_tilde_path(path);
    let raw = read_file_tail(Path::new(&expanded), MAX_HOOK_INPUT_BYTES).ok()?;
    let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    let mut parts = Vec::new();
    for line in lines.iter().rev().take(16).rev() {
        let Ok(v) = parse_json(line) else { continue };
        let msg = v.get("message").unwrap_or(&v);
        if let Some(content) = msg.get("content").and_then(extract_text_from_json_content) {
            parts.push(content);
        } else if let Some(text) = v.get("text").and_then(|x| x.as_str()) {
            let t = text.trim();
            if !t.is_empty() {
                parts.push(t.to_string());
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

fn extract_hook_payload(raw_stdin: &str) -> (String, Option<String>) {
    let trimmed = raw_stdin.trim();
    if trimmed.is_empty() {
        return (String::new(), None);
    }
    if trimmed.starts_with('{') {
        if let Ok(v) = parse_json(trimmed) {
            let sid = v
                .get("session_id")
                .or_else(|| v.get("sessionId"))
                .and_then(|x| x.as_str())
                .map(str::to_string);
            for key in [
                "prompt",
                "user_prompt",
                "query",
                "message",
                "text",
                "content",
                "last_assistant_message",
            ] {
                if let Some(mut out) = v.get(key).and_then(extract_text_from_json_content) {
                    for rkey in [
                        "response",
                        "assistant_response",
                        "assistant",
                        "output",
                        "last_assistant_message",
                    ] {
                        if rkey == key {
                            continue;
                        }
                        if let Some(r) = v.get(rkey).and_then(extract_text_from_json_content) {
                            out.push('\n');
                            out.push_str(&r);
                            break;
                        }
                    }
                    return (out, sid);
                }
            }
            if let Some(msgs) = v.get("messages").and_then(|x| x.as_arr()) {
                let mut parts = Vec::new();
                for m in msgs.iter().rev().take(6).rev() {
                    if let Some(c) = m.get("content").and_then(extract_text_from_json_content) {
                        parts.push(c);
                    }
                }
                if !parts.is_empty() {
                    return (parts.join("\n"), sid);
                }
            }
            if let Some(tp) = v.get("transcript_path").and_then(|x| x.as_str()) {
                if let Some(txt) = extract_from_transcript_jsonl(tp) {
                    return (txt, sid);
                }
            }
            // Valid JSON hook envelope with no extractable text: do NOT ingest raw JSON metadata.
            return (String::new(), sid);
        }
    }
    (trimmed.to_string(), None)
}

fn kv_session_ledger_path(pack_path: &Path, session_id: &str) -> std::path::PathBuf {
    let parent = pack_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let fname = pack_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("pack");
    let key = format!("{fname}:{session_id}");
    let h = babelea::fact::fnv1a(key.as_bytes());
    parent
        .join(".babelea_kv_sessions")
        .join(format!("{h:016x}.kvledger"))
}

#[allow(clippy::too_many_arguments)]
fn run_hook_prefetch<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    explicit_query: Option<&str>,
    tomb_path: Option<&str>,
    wal_path: Option<&str>,
    mem_repo: Option<&str>,
    peer_mounts: &[String],
    session_id_opt: Option<&str>,
    budget: usize,
    delta_budget_opt: Option<usize>,
    no_kv_delta: bool,
    json_out: bool,
) {
    let (query, stdin_sid) = if let Some(q) = explicit_query {
        (q.trim().to_string(), None)
    } else {
        match read_hook_stdin(std::io::stdin()) {
            Ok(buf) => extract_hook_payload(&buf),
            Err(e) => {
                eprintln!("cannot read stdin: {e}");
                return;
            }
        }
    };
    if query.is_empty() || budget == 0 {
        return;
    }
    let has_explicit_session = session_id_opt.is_some() || stdin_sid.is_some();
    let session_id = session_id_opt
        .or(stdin_sid.as_deref())
        .unwrap_or("agent-hook");

    let mut engine = OverlayEngine::open_or_create_with_wal(
        Path::new(pack_path),
        tomb_path.map(Path::new),
        wal_path.map(Path::new),
        tok,
    )
    .unwrap_or_else(|e| {
        eprintln!("cannot open {pack_path}: {e}");
        std::process::exit(1);
    });
    for mspec in peer_mounts {
        let (mname, mdom, mpath) = parse_mount_spec(mspec);
        if Path::new(&mpath).exists() {
            if let Ok(peer_eng) = OverlayEngine::open(Path::new(&mpath), None) {
                engine.add_peer_mount(mname, mdom, peer_eng);
            }
        }
    }

    let mut out_parts: Vec<String> = Vec::new();
    let nv_budget = if mem_repo.is_some() { budget / 3 } else { 0 };
    let mut nv_used = 0usize;

    if let Some(mr) = mem_repo {
        let mr_path = Path::new(mr);
        if nv_budget > 0 && mr_path.exists() {
            if let Ok(entries) = load_memory_repo(mr_path) {
                let inj = inject_within_budget_with_tokenizer(
                    tok,
                    &entries,
                    &query,
                    nv_budget,
                    None,
                    None,
                );
                let grounded: Vec<String> = inj
                    .items
                    .iter()
                    .filter(|it| babelea::reasoning::fact_has_content_match(&query, it))
                    .map(|it| babelea::reasoning::clean_premise_sentence(it))
                    .filter(|it| !it.is_empty())
                    .collect();
                if !grounded.is_empty() {
                    if !inj.core_fused.trim().is_empty() {
                        let cf = babelea::reasoning::clean_premise_sentence(&inj.core_fused);
                        if !cf.is_empty() {
                            out_parts.push(cf);
                        }
                    }
                    out_parts.push(babelea::reasoning::join_premise_sentences(&grounded));
                    nv_used = inj.used_tokens.min(nv_budget);
                }
            }
        }
    }

    let pack_budget = budget.saturating_sub(nv_used);
    if pack_budget > 0 && has_explicit_session && peer_mounts.is_empty() && !no_kv_delta {
        let ledger_path = kv_session_ledger_path(Path::new(pack_path), session_id);
        let mut ledger = babelea::repack::kv_delta::KvMonotonicSessionLedger::load_from_path(
            &ledger_path,
        )
        .unwrap_or_default();
        let eff_delta_budget = delta_budget_opt
            .unwrap_or_else(|| pack_budget.min(64))
            .min(pack_budget);
        let kv = engine.kv_delta_session_turn_with_ledger(
            tok,
            &mut ledger,
            session_id,
            &query,
            pack_budget,
            eff_delta_budget,
            None,
            24,
        );
        if kv.turn > 0 {
            if let Err(e) = ledger.save_atomic(&ledger_path) {
                eprintln!("warning: cannot persist kv session ledger: {e}");
            }
        }
        eprintln!(
            "[babelea-kv] session={} turn={} prefix_retention={:.1}% prefix_tokens={} delta_tokens={} suppressed_dup_tokens={} total_suppressed_dup_tokens={}",
            kv.session_id,
            kv.turn,
            kv.prefix_retention_ratio * 100.0,
            kv.prefix_tokens,
            kv.delta_tokens,
            kv.suppressed_duplicate_tokens,
            kv.total_suppressed_duplicate_tokens,
        );
        let delivered = kv.delivered_text.trim().to_string();
        if !delivered.is_empty() {
            out_parts.push(delivered);
        }
        if json_out {
            let mut m = std::collections::BTreeMap::new();
            m.insert("kv_delta_mode".to_string(), babelea::serve::JsonVal::Bool(true));
            m.insert("session_id".to_string(), babelea::serve::JsonVal::Str(kv.session_id));
            m.insert("turn".to_string(), babelea::serve::JsonVal::UInt(kv.turn as u64));
            m.insert("passthrough".to_string(), babelea::serve::JsonVal::Bool(kv.passthrough));
            m.insert(
                "prefix_byte_identical".to_string(),
                babelea::serve::JsonVal::Bool(kv.prefix_byte_identical),
            );
            m.insert(
                "prefix_retention_ratio".to_string(),
                babelea::serve::JsonVal::Num((kv.prefix_retention_ratio * 10000.0).round() / 10000.0),
            );
            m.insert("prefix_text".to_string(), babelea::serve::JsonVal::Str(kv.prefix_text));
            m.insert(
                "prefix_tokens".to_string(),
                babelea::serve::JsonVal::Num(kv.prefix_tokens as f64),
            );
            m.insert(
                "tail_delta_text".to_string(),
                babelea::serve::JsonVal::Str(kv.tail_delta_text),
            );
            m.insert(
                "delta_tokens".to_string(),
                babelea::serve::JsonVal::Num(kv.delta_tokens as f64),
            );
            m.insert(
                "suppressed_duplicate_tokens".to_string(),
                babelea::serve::JsonVal::Num(kv.suppressed_duplicate_tokens as f64),
            );
            m.insert(
                "suppressed_duplicate_facts".to_string(),
                babelea::serve::JsonVal::Num(kv.suppressed_duplicate_facts as f64),
            );
            m.insert(
                "total_suppressed_duplicate_tokens".to_string(),
                babelea::serve::JsonVal::Num(kv.total_suppressed_duplicate_tokens as f64),
            );
            m.insert("text".to_string(), babelea::serve::JsonVal::Str(out_parts.join(" ")));
            println!("{}", babelea::serve::JsonVal::Obj(m).to_json_string());
            return;
        }
    } else if pack_budget > 0 {
        if !peer_mounts.is_empty() {
            let stig = engine.stigmergic_pack(tok, &query, &[], pack_budget, 24, 3);
            if !stig.passthrough && !stig.intrinsic_premise.trim().is_empty() {
                out_parts.push(stig.intrinsic_premise.trim().to_string());
            }
        } else {
            let turn = engine.session_turn(tok, session_id, &query, pack_budget, 0.55, 24);
            if !turn.passthrough && !turn.premise.premise_text.trim().is_empty() {
                out_parts.push(turn.premise.premise_text.trim().to_string());
            }
        }
    }

    if json_out {
        let mut m = std::collections::BTreeMap::new();
        m.insert("kv_delta_mode".to_string(), babelea::serve::JsonVal::Bool(false));
        m.insert("text".to_string(), babelea::serve::JsonVal::Str(out_parts.join(" ")));
        println!("{}", babelea::serve::JsonVal::Obj(m).to_json_string());
    } else if !out_parts.is_empty() {
        println!("{}", out_parts.join(" "));
    }
}

#[allow(clippy::too_many_arguments)]
fn run_hook_ingest_inner<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    explicit_text: Option<&str>,
    tomb_path: Option<&str>,
    wal_path: Option<&str>,
    mem_repo: Option<&str>,
    session_id_opt: Option<&str>,
    pack_name: &str,
    auto_compact: Option<usize>,
    trust_tier: babelea::ingest::biba_manifest::TrustTier,
) -> Result<(), String> {
    let (raw_text, stdin_sid) = if let Some(t) = explicit_text {
        (t.trim().to_string(), None)
    } else {
        let buf =
            read_hook_stdin(std::io::stdin()).map_err(|e| format!("cannot read stdin: {e}"))?;
        extract_hook_payload(&buf)
    };
    if raw_text.is_empty() {
        return Ok(());
    }
    let session_id = session_id_opt
        .or(stdin_sid.as_deref())
        .unwrap_or("agent-hook");

    let pack_p = Path::new(pack_path);
    let mut engine = OverlayEngine::open_or_create_with_wal(
        pack_p,
        tomb_path.map(Path::new),
        wal_path.map(Path::new),
        tok,
    )
    .map_err(|e| format!("cannot open {pack_path}: {e}"))?;
    if let Some(threshold) = auto_compact {
        engine.set_auto_compact(threshold, pack_p.to_path_buf());
    }

    let rec_day = today();
    let turn_id = format!(
        "t{}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    );

    let sanitized_input = if trust_tier <= babelea::ingest::biba_manifest::TrustTier::L0Staging
        && raw_text.contains('<')
        && raw_text.contains('>')
    {
        babelea::ingest::ingest_gate::extract_clean_body_from_html(&raw_text)
    } else {
        raw_text.clone()
    };

    let mut quarantined_directives = 0usize;
    let mut protected_conflicts = 0usize;
    let mut admitted_facts = 0usize;
    let mut superseded_facts = 0usize;
    let mut clean_memory_sentences: Vec<String> = Vec::new();
    for raw in SentenceAtomizer.atomize(&sanitized_input) {
        let st = raw.statement.trim();
        if st.chars().count() >= 6 && !st.ends_with('?') && !st.ends_with('？') {
            let rep = engine
                .upsert_fact_with_biba_policy(tok, st, pack_name, None, Vec::new(), trust_tier)
                .map_err(|e| format!("cannot upsert fact into {pack_path}: {e}"))?;
            superseded_facts += rep.superseded_ids.len();
            if rep.quarantined_directive {
                quarantined_directives += 1;
            } else if rep.disputed_fork && rep.fact_ids.is_empty() {
                protected_conflicts += rep.protected_ids.len().max(1);
            } else {
                if rep.disputed_fork {
                    protected_conflicts += rep.protected_ids.len().max(1);
                }
                admitted_facts += rep.fact_ids.len();
                clean_memory_sentences.push(st.to_string());
            }
        } else if !st.is_empty() {
            if trust_tier <= babelea::ingest::biba_manifest::TrustTier::L0Staging {
                if let babelea::ingest::ingest_gate::QuarantineVerdict::CleanData(clean) =
                    babelea::ingest::ingest_gate::quarantine_untrusted_statement(st)
                {
                    if !clean.is_empty() {
                        clean_memory_sentences.push(clean);
                    }
                } else {
                    quarantined_directives += 1;
                }
            } else {
                clean_memory_sentences.push(st.to_string());
            }
        }
    }
    if quarantined_directives > 0 || protected_conflicts > 0 {
        eprintln!(
            "[babelea-biba] trust_tier={} admitted={} quarantined_directives={} protected_conflicts={}",
            trust_tier.as_str(),
            admitted_facts,
            quarantined_directives,
            protected_conflicts,
        );
    }

    // Only persist non-quarantined, non-rejected sentences into episodic MemoryIndex / Neveremem
    // so quarantined prompt-injection directives can NEVER be re-injected by `hook prefetch`.
    let clean_memory_text = clean_memory_sentences.join(" ");
    if !clean_memory_text.is_empty() {
        engine
            .append_memory_turn(tok, session_id, &turn_id, rec_day, &clean_memory_text)
            .map_err(|e| format!("cannot append memory turn to {pack_path}: {e}"))?;
    }

    let changed = admitted_facts + superseded_facts > 0 || !clean_memory_text.is_empty();
    if wal_path.is_none() && changed {
        engine
            .compact_to_path(tok, pack_p)
            .map_err(|e| format!("cannot persist {pack_path}: {e}"))?;
    }

    if let Some(mr) = mem_repo {
        if !clean_memory_text.is_empty() {
            let opts = IngestOptions {
                today_iso: canonical_iso_date(rec_day),
                subject_override: None,
                salience_override: None,
                audience: None,
                force_core: false,
                pin: false,
                untrusted: trust_tier <= babelea::ingest::biba_manifest::TrustTier::L0Staging,
            };
            ingest_raw_text_to_repo(Path::new(mr), &clean_memory_text, &opts)
                .map_err(|e| format!("cannot ingest into memory repo {mr}: {e}"))?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_hook_ingest<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    explicit_text: Option<&str>,
    tomb_path: Option<&str>,
    wal_path: Option<&str>,
    mem_repo: Option<&str>,
    session_id_opt: Option<&str>,
    pack_name: &str,
    auto_compact: Option<usize>,
    trust_tier: babelea::ingest::biba_manifest::TrustTier,
) {
    if let Err(e) = run_hook_ingest_inner(
        tok,
        pack_path,
        explicit_text,
        tomb_path,
        wal_path,
        mem_repo,
        session_id_opt,
        pack_name,
        auto_compact,
        trust_tier,
    ) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

enum CliPackTokenizer {
    O200k(O200kTokenizer),
    Cl100k(Box<PluggableBpeTokenizer>),
    NoDecode,
}

fn resolve_cli_pack_tokenizer(packs: &[(&str, &Bpack)]) -> Result<CliPackTokenizer, String> {
    let mut ref_pack: Option<(&str, &Bpack)> = None;
    for &(label, pack) in packs {
        if pack.num_facts() == 0 {
            continue;
        }
        match ref_pack {
            None => ref_pack = Some((label, pack)),
            Some((prev_label, prev_pack)) => {
                if prev_pack.header().tokenizer_hash != pack.header().tokenizer_hash {
                    return Err(format!(
                        "tokenizer mismatch between {prev_label} (hash=0x{:016x}) and {label} (hash=0x{:016x}); all inputs must use the same tokenizer",
                        prev_pack.header().tokenizer_hash,
                        pack.header().tokenizer_hash
                    ));
                }
            }
        }
    }
    let Some((_, sample)) = ref_pack.or_else(|| packs.first().copied()) else {
        return Ok(CliPackTokenizer::NoDecode);
    };
    if sample.verify_tokenizer(&NaiveTokenizer) {
        return Ok(CliPackTokenizer::NoDecode);
    }
    if let Some(tok) = O200kTokenizer::try_new() {
        if sample.verify_tokenizer(&tok) {
            return Ok(CliPackTokenizer::O200k(tok));
        }
    }
    if let Ok(tok) = PluggableBpeTokenizer::cl100k_base() {
        if sample.verify_tokenizer(&tok) {
            return Ok(CliPackTokenizer::Cl100k(Box::new(tok)));
        }
    }
    Ok(CliPackTokenizer::NoDecode)
}

fn packs_share_any_pack_name(a: &Bpack, b: &Bpack) -> bool {
    a.facet_names()
        .iter()
        .any(|(_, name_a)| b.facet_names().iter().any(|(_, name_b)| name_a == name_b))
}

fn check_shared_pack_names_diff(
    old_path: &str,
    old_pack: &Bpack,
    new_path: &str,
    new_pack: &Bpack,
    allow_disjoint: bool,
) -> Result<(), String> {
    if allow_disjoint || old_pack.num_facts() == 0 || new_pack.num_facts() == 0 {
        return Ok(());
    }
    if !packs_share_any_pack_name(old_pack, new_pack) {
        return Err(format!(
            "input packs {old_path} and {new_path} share no pack names; FactId matching requires a consistent --pack NAME across revisions (or pass --allow-disjoint-packs to compare intentionally disjoint packs)"
        ));
    }
    Ok(())
}

fn check_shared_pack_names_merge(
    base_path: &str,
    base_pack: &Bpack,
    ours_path: &str,
    ours_pack: &Bpack,
    theirs_path: &str,
    theirs_pack: &Bpack,
    allow_disjoint: bool,
) -> Result<(), String> {
    if allow_disjoint || base_pack.num_facts() == 0 {
        return Ok(());
    }
    let ours_ok = ours_pack.num_facts() == 0 || packs_share_any_pack_name(base_pack, ours_pack);
    let theirs_ok =
        theirs_pack.num_facts() == 0 || packs_share_any_pack_name(base_pack, theirs_pack);
    if !ours_ok || !theirs_ok {
        return Err(format!(
            "merge inputs ({base_path}, {ours_path}, {theirs_path}) do not share a common pack name with base; re-export revisions with the same --pack NAME so deletions correlate properly (or pass --allow-disjoint-packs to merge disjoint packs)"
        ));
    }
    Ok(())
}

fn run_diff_cmd(old_path: &str, new_path: &str, as_json: bool, allow_disjoint: bool) {
    let old_pack = Bpack::open(Path::new(old_path)).unwrap_or_else(|e| {
        eprintln!("cannot open {old_path}: {e}");
        std::process::exit(1);
    });
    let new_pack = Bpack::open(Path::new(new_path)).unwrap_or_else(|e| {
        eprintln!("cannot open {new_path}: {e}");
        std::process::exit(1);
    });
    if let Err(e) =
        check_shared_pack_names_diff(old_path, &old_pack, new_path, &new_pack, allow_disjoint)
    {
        eprintln!("diff error: {e}");
        std::process::exit(1);
    }
    let tok = resolve_cli_pack_tokenizer(&[(old_path, &old_pack), (new_path, &new_pack)])
        .unwrap_or_else(|e| {
            eprintln!("diff error: {e}");
            std::process::exit(1);
        });
    let report = match tok {
        CliPackTokenizer::O200k(t) => {
            diff_bpacks_with_tokenizer(&old_pack, None, &new_pack, None, &t)
        }
        CliPackTokenizer::Cl100k(t) => {
            diff_bpacks_with_tokenizer(&old_pack, None, &new_pack, None, t.as_ref())
        }
        CliPackTokenizer::NoDecode => diff_bpacks(&old_pack, None, &new_pack, None),
    };
    if as_json {
        println!("{}", report.to_json());
    } else {
        print!("{}", report.to_markdown());
    }
}

fn run_merge_cmd(
    base_path: &str,
    ours_path: &str,
    theirs_path: &str,
    out_path: &str,
    as_json: bool,
    allow_disjoint: bool,
) {
    let base_pack = Bpack::open(Path::new(base_path)).unwrap_or_else(|e| {
        eprintln!("cannot open {base_path}: {e}");
        std::process::exit(1);
    });
    let ours_pack = Bpack::open(Path::new(ours_path)).unwrap_or_else(|e| {
        eprintln!("cannot open {ours_path}: {e}");
        std::process::exit(1);
    });
    let theirs_pack = Bpack::open(Path::new(theirs_path)).unwrap_or_else(|e| {
        eprintln!("cannot open {theirs_path}: {e}");
        std::process::exit(1);
    });
    if let Err(e) = check_shared_pack_names_merge(
        base_path,
        &base_pack,
        ours_path,
        &ours_pack,
        theirs_path,
        &theirs_pack,
        allow_disjoint,
    ) {
        eprintln!("merge error: {e}");
        std::process::exit(1);
    }
    let tok = resolve_cli_pack_tokenizer(&[
        (base_path, &base_pack),
        (ours_path, &ours_pack),
        (theirs_path, &theirs_pack),
    ])
    .unwrap_or_else(|e| {
        eprintln!("merge error: {e}");
        std::process::exit(1);
    });
    let base_in = EpistemicBranchInput::new(&base_pack);
    let ours_in = EpistemicBranchInput::new(&ours_pack);
    let theirs_in = EpistemicBranchInput::new(&theirs_pack);
    let opts = BuildOptions::default();

    let merged = match tok {
        CliPackTokenizer::O200k(t) => three_way_merge_epistemic_with_tokenizer(
            base_in,
            ours_in,
            theirs_in,
            Some(&t),
            &opts,
        ),
        CliPackTokenizer::Cl100k(t) => three_way_merge_epistemic_with_tokenizer(
            base_in,
            ours_in,
            theirs_in,
            Some(t.as_ref()),
            &opts,
        ),
        CliPackTokenizer::NoDecode => three_way_merge_epistemic(base_in, ours_in, theirs_in, &opts),
    }
    .unwrap_or_else(|e| {
        eprintln!("merge failed: {e}");
        std::process::exit(1);
    });

    write_bpack_bytes_atomic(Path::new(out_path), &merged.merged_bpack_bytes).unwrap_or_else(|e| {
        eprintln!("cannot write {out_path}: {e}");
        std::process::exit(1);
    });

    if as_json {
        println!("{}", merged.to_json());
    } else {
        print!("{}", merged.to_markdown());
        println!(
            "output: {} ({} bytes)",
            out_path,
            merged.merged_bpack_bytes.len()
        );
    }
}

fn run_what_if_cmd(pack_path: &str, change_raw: &str, budget: usize, as_json: bool) {
    let pack = Bpack::open(Path::new(pack_path)).unwrap_or_else(|e| {
        eprintln!("cannot open {pack_path}: {e}");
        std::process::exit(1);
    });
    let hypothetical_id = pack.num_facts().saturating_add(1);
    let change = HypotheticalChange::parse_cli_change(hypothetical_id, change_raw);
    let cfg = WhatIfConfig {
        budget_tokens: budget,
        ..WhatIfConfig::default()
    };

    let tok = resolve_cli_pack_tokenizer(&[(pack_path, &pack)]).unwrap_or_else(|e| {
        eprintln!("what-if error: {e}");
        std::process::exit(1);
    });
    let (ws_truncated, ws_loaded, ws_dropped, report) = match tok {
        CliPackTokenizer::O200k(t) => {
            let ws =
                CounterfactualWorkspace::from_bpack_for_change_with_tokenizer(&pack, &t, &change);
            let r = analyze_counterfactual_what_if_with_tokenizer(&ws, &change, &cfg, &t);
            (
                ws.is_relevant_subgraph_truncated(),
                ws.symbol_count(),
                ws.dropped_symbol_count(),
                r,
            )
        }
        CliPackTokenizer::Cl100k(t) => {
            let ws = CounterfactualWorkspace::from_bpack_for_change_with_tokenizer(
                &pack,
                t.as_ref(),
                &change,
            );
            let r = analyze_counterfactual_what_if_with_tokenizer(&ws, &change, &cfg, t.as_ref());
            (
                ws.is_relevant_subgraph_truncated(),
                ws.symbol_count(),
                ws.dropped_symbol_count(),
                r,
            )
        }
        CliPackTokenizer::NoDecode => {
            let ws = CounterfactualWorkspace::from_bpack_for_change_with_tokenizer(
                &pack,
                &NaiveTokenizer,
                &change,
            );
            let r =
                analyze_counterfactual_what_if_with_tokenizer(&ws, &change, &cfg, &NaiveTokenizer);
            (
                ws.is_relevant_subgraph_truncated(),
                ws.symbol_count(),
                ws.dropped_symbol_count(),
                r,
            )
        }
    };
    if ws_truncated {
        eprintln!(
            "what-if error: pack symbol graph exceeds the 512-symbol bitset capacity (loaded={ws_loaded}, dropped={ws_dropped}); narrow the pack or split by module"
        );
        std::process::exit(1);
    }

    if as_json {
        println!("{}", report.to_json());
    } else {
        print!("{}", report.to_markdown());
    }
}

fn parse_seed_u64(raw: &str) -> Result<u64, std::num::ParseIntError> {
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
    } else {
        raw.parse::<u64>()
    }
}

fn parse_hex_32(raw: &str, flag: &str) -> Result<[u8; 32], String> {
    let trimmed = raw
        .strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .unwrap_or(raw);
    if trimmed.len() != 64 {
        return Err(format!(
            "{flag} must be a 64-character hex digest (got {} chars)",
            trimmed.len()
        ));
    }
    let mut out = [0u8; 32];
    for (idx, chunk) in trimmed.as_bytes().chunks_exact(2).enumerate() {
        let hex_pair =
            std::str::from_utf8(chunk).map_err(|_| format!("{flag} contains non-UTF-8 hex"))?;
        out[idx] = u8::from_str_radix(hex_pair, 16)
            .map_err(|_| format!("{flag} contains invalid hex at byte {idx}"))?;
    }
    Ok(out)
}

#[derive(Default)]
struct VerifyProofCliOpts<'a> {
    bpack_path: Option<&'a str>,
    tomb_path: Option<&'a str>,
    expected_commitment_digest: Option<[u8; 32]>,
    expected_merkle_root: Option<[u8; 32]>,
    expected_manifest_gen: Option<u64>,
    required_as_of_day: Option<i32>,
    full_source_audit: bool,
    as_json: bool,
}

fn run_verify_proof_cmd(proof_path: &str, bsrc_path: &str, opts: &VerifyProofCliOpts<'_>) {
    let proof_bytes = std::fs::read(Path::new(proof_path)).unwrap_or_else(|e| {
        eprintln!("cannot read {proof_path}: {e}");
        std::process::exit(1);
    });
    let raw_bsrc_bytes = std::fs::read(Path::new(bsrc_path)).unwrap_or_else(|e| {
        eprintln!("cannot read {bsrc_path}: {e}");
        std::process::exit(1);
    });
    let bsrc_bytes = decode_bsrc_payload_bytes(raw_bsrc_bytes).unwrap_or_else(|e| {
        eprintln!("corrupt .bsrc {bsrc_path}: {e}");
        std::process::exit(1);
    });

    let cert = match BproofCertificate::from_bytes(&proof_bytes) {
        Ok(c) => c,
        Err(e) => {
            if opts.as_json {
                let mut m = BTreeMap::new();
                m.insert("valid".to_string(), JsonVal::Bool(false));
                m.insert(
                    "reject_reason".to_string(),
                    JsonVal::Str("invalid_certificate_format".to_string()),
                );
                m.insert("reject_detail".to_string(), JsonVal::Str(format!("{e:?}")));
                m.insert("verified_spans".to_string(), JsonVal::UInt(0));
                m.insert("elapsed_us".to_string(), JsonVal::Num(0.0));
                println!("{}", JsonVal::Obj(m).to_json_string());
            } else {
                println!("valid: false");
                println!("reject_reason: invalid_certificate_format");
                println!("reject_detail: {e:?}");
            }
            std::process::exit(1);
        }
    };

    // Opened without a lock file, so that artifacts on read-only mounts verify.
    let engine = opts.bpack_path.map(|bp| {
        let tomb_path = opts.tomb_path.map(std::path::PathBuf::from).or_else(|| {
            [
                std::path::PathBuf::from(format!("{bp}.btomb")),
                Path::new(bp).with_extension("btomb"),
            ]
            .into_iter()
            .find(|p| p.is_file())
        });
        if let Some(tp) = &tomb_path {
            if let Err(e) = Tombstone::load_from_path(tp) {
                eprintln!("cannot read tombstone {}: {e}", tp.display());
                std::process::exit(1);
            }
        }
        OverlayEngine::open_read_only(Path::new(bp), tomb_path.as_deref()).unwrap_or_else(|e| {
            eprintln!("cannot open {bp}: {e}");
            std::process::exit(1);
        })
    });

    let ctx = BproofVerifyContext {
        expected_merkle_root: opts.expected_merkle_root,
        expected_commitment_digest: opts.expected_commitment_digest,
        expected_manifest_gen: opts.expected_manifest_gen,
        required_as_of_day: opts.required_as_of_day,
        engine: engine.as_ref(),
        enforce_valid_window: true,
        full_source_audit: opts.full_source_audit,
        ..BproofVerifyContext::default()
    };
    let report = verify_bproof_offline(&cert, &bsrc_bytes, &ctx);
    let commit_hex = hex_encode_32(&cert.commitment_digest());

    if opts.as_json {
        let mut m = BTreeMap::new();
        m.insert("valid".to_string(), JsonVal::Bool(report.valid));
        m.insert(
            "reject_reason".to_string(),
            match &report.reject_reason {
                Some(r) => JsonVal::Str(r.code().to_string()),
                None => JsonVal::Null,
            },
        );
        m.insert(
            "reject_detail".to_string(),
            match &report.reject_reason {
                Some(r) => JsonVal::Str(format!("{r:?}")),
                None => JsonVal::Null,
            },
        );
        m.insert(
            "verified_spans".to_string(),
            JsonVal::UInt(report.verified_spans as u64),
        );
        m.insert("elapsed_us".to_string(), JsonVal::Num(report.elapsed_us()));
        m.insert(
            "merkle_root".to_string(),
            JsonVal::Str(hex_encode_32(&cert.header.bsrc_merkle_root)),
        );
        m.insert(
            "commitment_digest".to_string(),
            JsonVal::Str(commit_hex),
        );
        m.insert(
            "num_pages".to_string(),
            JsonVal::UInt(cert.header.bsrc_num_pages as u64),
        );
        println!("{}", JsonVal::Obj(m).to_json_string());
    } else {
        println!("valid: {}", report.valid);
        println!("verified_spans: {}", report.verified_spans);
        println!("elapsed_us: {:.3}", report.elapsed_us());
        println!(
            "merkle_root: {}",
            hex_encode_32(&cert.header.bsrc_merkle_root)
        );
        println!("commitment_digest: {commit_hex}");
        if let Some(reason) = &report.reject_reason {
            println!("reject_reason: {}", reason.code());
            println!("reject_detail: {reason:?}");
        }
    }

    if !report.valid {
        std::process::exit(1);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn derive_sibling_bsrc_path(pack_path: &std::path::Path) -> std::path::PathBuf {
    let mut p = pack_path.to_path_buf();
    p.set_extension("bsrc");
    p
}

#[cfg(not(target_arch = "wasm32"))]
fn load_optional_bsrc_decoded(bsrc_path: &std::path::Path) -> Result<Option<(Vec<u8>, bool)>, String> {
    if !bsrc_path.is_file() {
        return Ok(None);
    }
    let raw = std::fs::read(bsrc_path)
        .map_err(|e| format!("failed to read .bsrc '{}': {e}", bsrc_path.display()))?;
    let view = babelea::bsrc_compress::UnifiedBsrcView::from_bytes(raw)
        .map_err(|e| format!("invalid .bsrc container '{}': {e}", bsrc_path.display()))?;
    let is_comp = view.is_compressed();
    let decoded = view
        .read_all()
        .map_err(|e| format!("failed to decode .bsrc '{}': {e}", bsrc_path.display()))?;
    Ok(Some((decoded, is_comp)))
}

#[cfg(not(target_arch = "wasm32"))]
fn merge_cli_tombstone_into(dst: &mut Tombstone, src: &Tombstone, num_facts: u32) {
    let lim = src.num_facts.min(num_facts);
    for d in 0..lim {
        if src.is_dead(d) {
            dst.mark_dead(d);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn load_cli_pack_tombstone(
    pack_path: &std::path::Path,
    explicit_tomb: Option<&std::path::Path>,
    num_facts: u32,
) -> Result<Option<Tombstone>, String> {
    use babelea::ingest::biba_manifest::BmanifestV3;
    use babelea::overlay::manifest_path_for;

    if let Some(tp) = explicit_tomb {
        let loaded = Tombstone::load_from_path(tp)
            .map_err(|e| format!("cannot read tombstone '{}': {e}", tp.display()))?;
        let mut aligned = Tombstone::new(num_facts);
        merge_cli_tombstone_into(&mut aligned, &loaded, num_facts);
        return Ok(Some(aligned));
    }

    let cand_bpack_btomb = std::path::PathBuf::from(format!("{}.btomb", pack_path.display()));
    let cand_stem_btomb = pack_path.with_extension("btomb");
    let cand_bpack_tomb = std::path::PathBuf::from(format!("{}.tomb", pack_path.display()));
    let cand_stem_tomb = pack_path.with_extension("tomb");

    let mut merged = Tombstone::new(num_facts);
    let mut found_any = false;
    // Full-filename sidecars (`<pack_path>.btomb` / `<pack_path>.tomb`) are pack-specific and take
    // authoritative precedence over stem-fallback (`<stem>.btomb` / `<stem>.tomb`) so two packs
    // sharing a stem (e.g. `notes.bpack` and `notes.bpackz`, or `export.bpack` when another pack's
    // manifest owns `export.btomb`) never cross-contaminate tombstones.
    let has_full_sidecar = cand_bpack_btomb.is_file() || cand_bpack_tomb.is_file();
    if has_full_sidecar {
        for cand in [&cand_bpack_btomb, &cand_bpack_tomb] {
            if cand.is_file() {
                let loaded = Tombstone::load_from_path(cand).map_err(|e| {
                    format!("cannot read auto-detected tombstone '{}': {e}", cand.display())
                })?;
                merge_cli_tombstone_into(&mut merged, &loaded, num_facts);
                found_any = true;
            }
        }
    } else {
        for cand in [&cand_stem_btomb, &cand_stem_tomb] {
            if cand.is_file() {
                let loaded = Tombstone::load_from_path(cand).map_err(|e| {
                    format!("cannot read auto-detected tombstone '{}': {e}", cand.display())
                })?;
                merge_cli_tombstone_into(&mut merged, &loaded, num_facts);
                found_any = true;
            }
        }
    }

    let parent_dir = pack_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let primary_mpath = manifest_path_for(pack_path);
    let mut manifest_files: Vec<std::path::PathBuf> = Vec::new();
    if primary_mpath.is_file() {
        manifest_files.push(primary_mpath);
    }
    if let Ok(rd) = std::fs::read_dir(parent_dir) {
        for dent in rd.flatten() {
            let p = dent.path();
            if p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("bmanifest"))
                && p.is_file()
                && !manifest_files.iter().any(|m| cli_paths_alias(m, &p))
            {
                manifest_files.push(p);
            }
        }
    }
    for mpath in manifest_files {
        if let Ok(manifest) = BmanifestV3::load_from_path(&mpath) {
            let mdir = mpath
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| std::path::Path::new("."));
            for entry in &manifest.entries {
                if entry.btomb_rel.is_empty() {
                    continue;
                }
                let entry_pack = mdir.join(&entry.bpack_rel);
                if cli_paths_alias(&entry_pack, pack_path) {
                    let tp = mdir.join(&entry.btomb_rel);
                    if tp.is_file() {
                        let loaded = Tombstone::load_from_path(&tp).map_err(|e| {
                            format!("cannot read manifest tombstone '{}': {e}", tp.display())
                        })?;
                        merge_cli_tombstone_into(&mut merged, &loaded, num_facts);
                        found_any = true;
                    }
                }
            }
        }
    }

    if found_any {
        Ok(Some(merged))
    } else {
        Ok(None)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn normalize_cli_path_for_alias_check(path: &std::path::Path) -> std::path::PathBuf {
    use std::path::{Component, PathBuf};

    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };

    let mut lexical = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                let can_pop = matches!(
                    lexical.components().next_back(),
                    Some(Component::Normal(_))
                );
                if can_pop {
                    lexical.pop();
                }
            }
            other => lexical.push(other.as_os_str()),
        }
    }

    let mut tail_parts: Vec<std::ffi::OsString> = Vec::new();
    let mut cursor = lexical.as_path();
    loop {
        if let Ok(canon_anc) = std::fs::canonicalize(cursor) {
            let mut rebuilt = canon_anc;
            for part in tail_parts.iter().rev() {
                rebuilt.push(part);
            }
            return rebuilt;
        }
        let Some(name) = cursor.file_name() else {
            break;
        };
        let Some(parent) = cursor.parent() else {
            break;
        };
        tail_parts.push(name.to_os_string());
        cursor = parent;
    }
    lexical
}

#[cfg(not(target_arch = "wasm32"))]
fn cli_paths_alias(a: &std::path::Path, b: &std::path::Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(ma), Ok(mb)) = (std::fs::metadata(a), std::fs::metadata(b)) {
            if ma.dev() == mb.dev() && ma.ino() == mb.ino() {
                return true;
            }
        }
        if let (Ok(sa), Ok(sb)) = (std::fs::symlink_metadata(a), std::fs::symlink_metadata(b)) {
            if sa.dev() == sb.dev() && sa.ino() == sb.ino() {
                return true;
            }
        }
    }
    if let (Ok(ca), Ok(cb)) = (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        if ca == cb {
            return true;
        }
    }
    normalize_cli_path_for_alias_check(a) == normalize_cli_path_for_alias_check(b)
}

#[cfg(not(target_arch = "wasm32"))]
fn ensure_safe_cli_regular_output_target(
    path: &std::path::Path,
    label: &str,
) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Err(format!("{label} path cannot be empty"));
    }
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(format!(
                "refusing to overwrite symlink for {label}: '{}'",
                path.display()
            ));
        }
        if meta.is_dir() {
            return Err(format!(
                "refusing to overwrite directory for {label}: '{}'",
                path.display()
            ));
        }
        if !meta.file_type().is_file() {
            return Err(format!(
                "refusing to overwrite non-regular file for {label}: '{}'",
                path.display()
            ));
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn remove_stale_cli_sidecar(path: &std::path::Path) -> Result<(), String> {
    match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!(
            "cannot inspect companion tombstone '{}': {e}",
            path.display()
        )),
        Ok(meta) => {
            if meta.file_type().is_symlink() || meta.is_dir() || !meta.file_type().is_file() {
                return Err(format!(
                    "refusing to remove non-regular companion tombstone '{}'",
                    path.display()
                ));
            }
            std::fs::remove_file(path).map_err(|e| {
                format!(
                    "failed to remove stale companion tombstone '{}': {e}",
                    path.display()
                )
            })
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct CliManifestRef {
    manifest_path: std::path::PathBuf,
    bpack_paths: Vec<std::path::PathBuf>,
    btomb_paths: Vec<std::path::PathBuf>,
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_cli_manifests_in_dir(dir: &std::path::Path) -> Vec<CliManifestRef> {
    use babelea::ingest::biba_manifest::BmanifestV3;

    let eff_dir = if dir.as_os_str().is_empty() {
        std::path::Path::new(".")
    } else {
        dir
    };
    let Ok(rd) = std::fs::read_dir(eff_dir) else {
        return Vec::new();
    };
    let mut refs = Vec::new();
    for dent in rd.flatten() {
        let mpath = dent.path();
        if !mpath
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("bmanifest"))
        {
            continue;
        }
        if !mpath.is_file() {
            continue;
        }
        let mut bpack_paths = Vec::new();
        let mut btomb_paths = Vec::new();
        if let Ok(manifest) = BmanifestV3::load_from_path(&mpath) {
            for entry in &manifest.entries {
                if !entry.bpack_rel.is_empty() {
                    bpack_paths.push(eff_dir.join(&entry.bpack_rel));
                }
                if !entry.btomb_rel.is_empty() {
                    btomb_paths.push(eff_dir.join(&entry.btomb_rel));
                }
            }
        }
        refs.push(CliManifestRef {
            manifest_path: mpath,
            bpack_paths,
            btomb_paths,
        });
    }
    refs
}

#[cfg(not(target_arch = "wasm32"))]
fn append_manifest_refs_to_protected(
    mrefs: &[CliManifestRef],
    input_pack: &std::path::Path,
    overwrite_pack_target: Option<&std::path::Path>,
    out: &mut Vec<std::path::PathBuf>,
) {
    let mut push_unique = |cand: std::path::PathBuf| {
        if !out.iter().any(|p| cli_paths_alias(p, &cand)) {
            out.push(cand);
        }
    };
    let target_own_manifest = overwrite_pack_target.map(babelea::overlay::manifest_path_for);

    for mr in mrefs {
        push_unique(mr.manifest_path.clone());
        for tp in &mr.btomb_paths {
            push_unique(tp.clone());
        }
        let manifest_owns_input = mr
            .bpack_paths
            .iter()
            .any(|bp| cli_paths_alias(bp, input_pack))
            || cli_paths_alias(
                &mr.manifest_path,
                &babelea::overlay::manifest_path_for(input_pack),
            );
        let is_target_own_manifest = target_own_manifest
            .as_ref()
            .is_some_and(|tm| cli_paths_alias(&mr.manifest_path, tm))
            && !manifest_owns_input;

        for bp in &mr.bpack_paths {
            // Allow overwriting `--out <target>.bpack` when `<target>.bmanifest` is the output's
            // own manifest (not referencing `input_pack`), whether `in_dir == out_dir` or not
            // (`#4971705241`), while still protecting `input_pack` and any other store's shards!
            if is_target_own_manifest
                && overwrite_pack_target.is_some_and(|tgt| cli_paths_alias(bp, tgt))
            {
                continue;
            }
            push_unique(bp.clone());
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_cli_pack_reserved_companion_paths(
    pack_path: &std::path::Path,
) -> [std::path::PathBuf; 5] {
    [
        babelea::overlay::manifest_path_for(pack_path),
        std::path::PathBuf::from(format!("{}.btomb", pack_path.display())),
        pack_path.with_extension("btomb"),
        std::path::PathBuf::from(format!("{}.tomb", pack_path.display())),
        pack_path.with_extension("tomb"),
    ]
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_cli_pack_protected_paths(
    pack_path: &std::path::Path,
    bsrc_path: &std::path::Path,
    tomb_override: Option<&std::path::Path>,
    extra_input: Option<&std::path::Path>,
    overwrite_pack_target: Option<&std::path::Path>,
) -> Vec<std::path::PathBuf> {
    let mut protected = vec![pack_path.to_path_buf(), bsrc_path.to_path_buf()];
    // Only add implicit input sidecars to general sidecar-collision checks when they actually
    // exist on disk so `compact-dag notes.bpack --out notes.bpackz` (without `notes.btomb`) works.
    // Direct `--out` / `--proof-out` target checks ALSO check `collect_cli_pack_reserved_companion_paths`
    // unconditionally (`#4971705075`).
    for implicit_sidecar in collect_cli_pack_reserved_companion_paths(pack_path) {
        if std::fs::symlink_metadata(&implicit_sidecar).is_ok() {
            protected.push(implicit_sidecar);
        }
    }
    if let Some(tp) = tomb_override {
        protected.push(tp.to_path_buf());
    }
    if let Some(ep) = extra_input {
        protected.push(ep.to_path_buf());
    }
    let in_dir = pack_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let in_mrefs = collect_cli_manifests_in_dir(in_dir);
    append_manifest_refs_to_protected(&in_mrefs, pack_path, overwrite_pack_target, &mut protected);
    protected
}

#[cfg(not(target_arch = "wasm32"))]
fn validate_cli_proof_out_path(
    out_p: &std::path::Path,
    protected_paths: &[std::path::PathBuf],
) -> Result<(), String> {
    ensure_safe_cli_regular_output_target(out_p, "--proof-out")?;
    let ext = out_p
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if matches!(
        ext.as_str(),
        "bpack"
            | "bpackz"
            | "bsrc"
            | "bsrcz"
            | "btomb"
            | "tomb"
            | "bmanifest"
            | "bwal"
            | "bmem"
            | "bkvl"
            | "bkvlo"
    ) {
        return Err(format!(
            "refusing --proof-out '{}' with reserved store/source extension '.{ext}'",
            out_p.display()
        ));
    }
    for prot in protected_paths {
        if cli_paths_alias(out_p, prot) {
            return Err(format!(
                "refusing --proof-out '{}' aliasing protected input '{}'",
                out_p.display(),
                prot.display()
            ));
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn write_validated_cli_proof_out(
    out_p: &std::path::Path,
    bytes: &[u8],
    protected_paths: &[std::path::PathBuf],
) -> Result<(), String> {
    validate_cli_proof_out_path(out_p, protected_paths)?;
    write_bpack_bytes_atomic(out_p, bytes)
        .map_err(|e| format!("failed to write proof '{}': {e}", out_p.display()))
}

#[cfg(not(target_arch = "wasm32"))]
fn run_compact_dag_cmd(cli_args: &[String]) {
    use babelea::bpack_compress::{compress_bpack_bytes, is_compressed_bpack, open_bpack_auto};
    use babelea::serve::bproof::compute_bsrc_merkle_root;
    use babelea::serve::infinite_rpc::{
        build_compacted_dag_table, DEFAULT_DAG_TAU_HARD, DEFAULT_DAG_TAU_SOFT,
    };
    use babelea::soa_compress::CompressedCsrDag;
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    if cli_args.is_empty() {
        usage();
    }
    let pack_path = PathBuf::from(expand_tilde_path(
        validate_positional_arg(&cli_args[0]).unwrap_or_else(|e| {
            eprintln!("error: {e}");
            usage();
        }),
    ));
    let mut out_path: Option<PathBuf> = None;
    let mut bsrc_override: Option<PathBuf> = None;
    let mut tomb_override: Option<PathBuf> = None;
    let mut tau_soft: usize = DEFAULT_DAG_TAU_SOFT;
    let mut tau_hard: usize = DEFAULT_DAG_TAU_HARD;
    let mut as_json = false;

    let mut i = 1usize;
    while i < cli_args.len() {
        match cli_args[i].as_str() {
            "-o" | "--out" => {
                out_path = Some(PathBuf::from(expand_tilde_path(require_flag_value(
                    cli_args, i,
                ))));
                i += 2;
            }
            "--bsrc" => {
                bsrc_override = Some(PathBuf::from(expand_tilde_path(require_flag_value(
                    cli_args, i,
                ))));
                i += 2;
            }
            "--tombstone" | "--btomb" => {
                tomb_override = Some(PathBuf::from(expand_tilde_path(require_flag_value(
                    cli_args, i,
                ))));
                i += 2;
            }
            "--tau-soft" => {
                tau_soft = require_flag_value(cli_args, i)
                    .parse::<usize>()
                    .unwrap_or_else(|_| usage())
                    .max(1);
                i += 2;
            }
            "--tau-hard" => {
                tau_hard = require_flag_value(cli_args, i)
                    .parse::<usize>()
                    .unwrap_or_else(|_| usage())
                    .max(1);
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            _ => usage(),
        }
    }
    if tau_hard < tau_soft {
        tau_hard = tau_soft;
    }

    let bsrc_path = bsrc_override.unwrap_or_else(|| derive_sibling_bsrc_path(&pack_path));
    let out_is_pack_target = out_path.as_deref().filter(|op| {
        op.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| {
                let low = e.to_ascii_lowercase();
                low == "bpack" || low == "bpackz"
            })
    });
    let mut protected_inputs = collect_cli_pack_protected_paths(
        &pack_path,
        &bsrc_path,
        tomb_override.as_deref(),
        None,
        out_is_pack_target,
    );
    if let Some(op) = &out_path {
        if let Err(e) = ensure_safe_cli_regular_output_target(op, "--out") {
            eprintln!("compact-dag error: {e}");
            std::process::exit(1);
        }
        let out_ext = op
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        // `#4971705075`: Never allow `--out` to target any reserved store sidecar, source, WAL,
        // memory, ledger, or proof extension (even when that sidecar does not exist on disk yet!).
        if matches!(
            out_ext.as_str(),
            "bmanifest"
                | "btomb"
                | "tomb"
                | "bsrc"
                | "bsrcz"
                | "bwal"
                | "bmem"
                | "bkvl"
                | "bkvlo"
                | "bproof"
        ) {
            eprintln!(
                "compact-dag error: refusing --out '{}' with reserved store/sidecar extension '.{out_ext}'",
                op.display()
            );
            std::process::exit(1);
        }
        for reserved_in_sidecar in collect_cli_pack_reserved_companion_paths(&pack_path) {
            if cli_paths_alias(op, &reserved_in_sidecar) {
                eprintln!(
                    "compact-dag error: refusing --out '{}' aliasing reserved companion path '{}'",
                    op.display(),
                    reserved_in_sidecar.display()
                );
                std::process::exit(1);
            }
        }

        let out_dir = op
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        let out_mrefs = collect_cli_manifests_in_dir(out_dir);
        append_manifest_refs_to_protected(
            &out_mrefs,
            &pack_path,
            out_is_pack_target,
            &mut protected_inputs,
        );

        for prot in &protected_inputs {
            if cli_paths_alias(op, prot) {
                eprintln!(
                    "compact-dag error: refusing --out '{}' aliasing protected file '{}'",
                    op.display(),
                    prot.display()
                );
                std::process::exit(1);
            }
        }
    }

    let pack = open_bpack_auto(&pack_path).unwrap_or_else(|e| {
        eprintln!(
            "compact-dag error: failed to open '{}': {e}",
            pack_path.display()
        );
        std::process::exit(1);
    });
    let tomb_opt =
        load_cli_pack_tombstone(&pack_path, tomb_override.as_deref(), pack.num_facts())
            .unwrap_or_else(|e| {
                eprintln!("compact-dag error: {e}");
                std::process::exit(1);
            });
    let bsrc_opt = load_optional_bsrc_decoded(&bsrc_path).unwrap_or_else(|e| {
        eprintln!("compact-dag error: {e}");
        std::process::exit(1);
    });
    let bsrc_merkle_root_hex = bsrc_opt
        .as_ref()
        .map(|(bytes, _)| hex_encode_32(&compute_bsrc_merkle_root(bytes)))
        .unwrap_or_default();

    let tok = resolve_cli_tokenizer();
    let dag_table = build_compacted_dag_table(
        &pack,
        tomb_opt.as_ref(),
        bsrc_opt.as_ref().map(|(b, _)| b.as_slice()),
        &tok,
        tau_soft,
        tau_hard,
    );

    let num_l1 = dag_table.groups.len();
    let total_dag_nodes = num_l1 + dag_table.leaves.len();
    let mut edges: Vec<(u32, u32, u16)> = Vec::new();
    let mut nodes_json: Vec<JsonVal> = Vec::with_capacity(num_l1);

    for group in &dag_table.groups {
        let g_idx = group.group_idx;
        let mut lines = Vec::with_capacity(group.leaf_indices.len());
        let mut child_fids = Vec::with_capacity(group.leaf_indices.len());
        for &li in &group.leaf_indices {
            let leaf = &dag_table.leaves[li];
            let leaf_node_id = (num_l1 + li) as u32;
            edges.push((g_idx as u32, leaf_node_id, 1u16));
            lines.push(leaf.skeleton.rendered.clone());
            child_fids.push(JsonVal::Str(leaf.fact_id.to_string()));
        }
        let mut nm = BTreeMap::new();
        nm.insert("node_id".to_string(), JsonVal::Str(format!("dag:{g_idx}")));
        nm.insert("level".to_string(), JsonVal::UInt(1));
        nm.insert(
            "leaf_count".to_string(),
            JsonVal::UInt(group.leaf_indices.len() as u64),
        );
        nm.insert("raw_tokens".to_string(), JsonVal::UInt(group.raw_tokens as u64));
        nm.insert(
            "compacted_tokens".to_string(),
            JsonVal::UInt(group.compacted_tokens as u64),
        );
        nm.insert(
            "first_dense_id".to_string(),
            JsonVal::UInt(u64::from(dag_table.leaves[group.leaf_indices[0]].dense_id)),
        );
        nm.insert("child_fact_ids".to_string(), JsonVal::Arr(child_fids));
        nm.insert("summary_skeleton".to_string(), JsonVal::Str(lines.join("
")));
        nodes_json.push(JsonVal::Obj(nm));
    }

    let dag = CompressedCsrDag::from_edges(total_dag_nodes, &edges).unwrap_or_else(|e| {
        eprintln!("compact-dag error: failed to build CompressedCsrDag: {e}");
        std::process::exit(1);
    });
    let csr_bytes = dag.to_bytes();

    let mut report_map = BTreeMap::new();
    report_map.insert(
        "leaf_facts".to_string(),
        JsonVal::UInt(dag_table.leaves.len() as u64),
    );
    report_map.insert("l1_summary_nodes".to_string(), JsonVal::UInt(num_l1 as u64));
    report_map.insert(
        "total_dag_nodes".to_string(),
        JsonVal::UInt(total_dag_nodes as u64),
    );
    report_map.insert("dag_edges".to_string(), JsonVal::UInt(edges.len() as u64));
    report_map.insert(
        "csr_dag_bytes".to_string(),
        JsonVal::UInt(csr_bytes.len() as u64),
    );
    report_map.insert(
        "raw_tokens".to_string(),
        JsonVal::UInt(dag_table.raw_tokens_total as u64),
    );
    report_map.insert(
        "compacted_tokens".to_string(),
        JsonVal::UInt(dag_table.compacted_tokens_total as u64),
    );
    report_map.insert("tau_soft".to_string(), JsonVal::UInt(dag_table.tau_soft as u64));
    report_map.insert("tau_hard".to_string(), JsonVal::UInt(dag_table.tau_hard as u64));
    report_map.insert(
        "bsrc_merkle_root_hex".to_string(),
        JsonVal::Str(bsrc_merkle_root_hex),
    );
    if let Some(op) = &out_path {
        report_map.insert("out_path".to_string(), JsonVal::Str(op.display().to_string()));
    }
    report_map.insert("nodes".to_string(), JsonVal::Arr(nodes_json));
    let report_val = JsonVal::Obj(report_map);

    if let Some(op) = &out_path {
        if let Err(e) = ensure_safe_cli_regular_output_target(op, "--out") {
            eprintln!("compact-dag error: {e}");
            std::process::exit(1);
        }
        let ext = op
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "bpack" || ext == "bpackz" {
            let out_bpack_btomb = PathBuf::from(format!("{}.btomb", op.display()));
            let out_stem_btomb = op.with_extension("btomb");
            let out_bpack_tomb = PathBuf::from(format!("{}.tomb", op.display()));
            let out_stem_tomb = op.with_extension("tomb");

            // Dedicated full-filename sidecars (`<op>.btomb`, `<op>.tomb`) belong strictly to `op`
            // and must never alias any protected input or manifest-referenced tombstone.
            for dedicated_sc in [&out_bpack_btomb, &out_bpack_tomb] {
                if let Err(e) =
                    ensure_safe_cli_regular_output_target(dedicated_sc, "companion tombstone")
                {
                    eprintln!("compact-dag error: {e}");
                    std::process::exit(1);
                }
                for prot in &protected_inputs {
                    if cli_paths_alias(dedicated_sc, prot) {
                        eprintln!(
                            "compact-dag error: refusing --out '{}' whose tombstone sidecar '{}' aliases protected file '{}'",
                            op.display(),
                            dedicated_sc.display(),
                            prot.display()
                        );
                        std::process::exit(1);
                    }
                }
            }

            // Stem-level sidecars (`<stem>.btomb`, `<stem>.tomb`) may be owned by an input pack
            // (`notes.bpack` when exporting `notes.bpackz`), referenced by a `.bmanifest`
            // (`source.bmanifest` referencing `export.btomb`), or shared with another existing
            // sibling pack (`export.bpackz` alongside `export.bpack`). Never delete or clobber
            // `<stem>.btomb` / `<stem>.tomb` when shared or protected!
            let sibling_bpack = op.with_extension("bpack");
            let sibling_bpackz = op.with_extension("bpackz");
            let has_other_sibling_pack = [&sibling_bpack, &sibling_bpackz].into_iter().any(|sib| {
                std::fs::symlink_metadata(sib).is_ok() && !cli_paths_alias(sib, op)
            });
            let stem_is_protected_or_shared = has_other_sibling_pack
                || protected_inputs.iter().any(|prot| {
                    cli_paths_alias(&out_stem_btomb, prot) || cli_paths_alias(&out_stem_tomb, prot)
                });

            if !stem_is_protected_or_shared {
                for stem_sc in [&out_stem_btomb, &out_stem_tomb] {
                    if let Err(e) =
                        ensure_safe_cli_regular_output_target(stem_sc, "companion tombstone")
                    {
                        eprintln!("compact-dag error: {e}");
                        std::process::exit(1);
                    }
                }
            }

            let raw_pack_bytes = std::fs::read(&pack_path).unwrap_or_else(|e| {
                eprintln!(
                    "compact-dag error: failed to read '{}': {e}",
                    pack_path.display()
                );
                std::process::exit(1);
            });
            let out_bytes = if is_compressed_bpack(&raw_pack_bytes) {
                raw_pack_bytes
            } else {
                compress_bpack_bytes(&raw_pack_bytes).unwrap_or_else(|e| {
                    eprintln!("compact-dag error: BPACKZ compression failed: {e}");
                    std::process::exit(1);
                })
            };
            write_bpack_bytes_atomic(op, &out_bytes).unwrap_or_else(|e| {
                eprintln!("compact-dag error: failed to write '{}': {e}", op.display());
                std::process::exit(1);
            });

            if !cli_paths_alias(&out_bpack_tomb, &out_bpack_btomb) {
                if let Err(e) = remove_stale_cli_sidecar(&out_bpack_tomb) {
                    eprintln!("compact-dag error: {e}");
                    std::process::exit(1);
                }
            }

            if let Some(tomb) = tomb_opt.as_ref().filter(|t| t.dead_count() > 0) {
                tomb.save_to_path(&out_bpack_btomb).unwrap_or_else(|e| {
                    eprintln!(
                        "compact-dag error: failed to write companion tombstone '{}': {e}",
                        out_bpack_btomb.display()
                    );
                    std::process::exit(1);
                });
                if !stem_is_protected_or_shared {
                    for alt in [&out_stem_btomb, &out_stem_tomb] {
                        if !cli_paths_alias(alt, &out_bpack_btomb) {
                            if let Err(e) = remove_stale_cli_sidecar(alt) {
                                eprintln!("compact-dag error: {e}");
                                std::process::exit(1);
                            }
                        }
                    }
                }
            } else if stem_is_protected_or_shared
                && (std::fs::symlink_metadata(&out_stem_btomb).is_ok()
                    || std::fs::symlink_metadata(&out_stem_tomb).is_ok())
            {
                // A shared/protected `<stem>.btomb` exists on disk for another pack, while `op`
                // itself has 0 dead facts: write an explicit 0-dead `<op>.btomb` so `op` overrides
                // the stem fallback without deleting the other pack's `<stem>.btomb`!
                let clean_tomb = Tombstone::new(pack.num_facts());
                clean_tomb.save_to_path(&out_bpack_btomb).unwrap_or_else(|e| {
                    eprintln!(
                        "compact-dag error: failed to write clean companion tombstone '{}': {e}",
                        out_bpack_btomb.display()
                    );
                    std::process::exit(1);
                });
            } else {
                if let Err(e) = remove_stale_cli_sidecar(&out_bpack_btomb) {
                    eprintln!("compact-dag error: {e}");
                    std::process::exit(1);
                }
                if !stem_is_protected_or_shared {
                    for stem_sc in [&out_stem_btomb, &out_stem_tomb] {
                        if let Err(e) = remove_stale_cli_sidecar(stem_sc) {
                            eprintln!("compact-dag error: {e}");
                            std::process::exit(1);
                        }
                    }
                }
            }
        } else {
            let mut payload = report_val.to_json_string();
            payload.push('\n');
            write_bpack_bytes_atomic(op, payload.as_bytes()).unwrap_or_else(|e| {
                eprintln!("compact-dag error: failed to write '{}': {e}", op.display());
                std::process::exit(1);
            });
        }
    }

    if as_json {
        println!("{}", report_val.to_json_string());
    } else {
        println!("leaf_facts: {}", dag_table.leaves.len());
        println!("l1_summary_nodes: {num_l1}");
        println!("csr_dag_bytes: {}", csr_bytes.len());
        println!("raw_tokens: {}", dag_table.raw_tokens_total);
        println!("compacted_tokens: {}", dag_table.compacted_tokens_total);
    }
}

#[cfg(not(target_arch = "wasm32"))]
enum CliNodeSelector {
    DagGroup(usize),
    DenseOnly(u32),
    FactOrDense {
        dense_hint: Option<u32>,
        fact_id: u64,
    },
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_cli_node_selector(raw: &str) -> Result<CliNodeSelector, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("empty node/fact selector".to_string());
    }
    if let Some(rest) = trimmed.strip_prefix("dag:") {
        let g = rest
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("invalid DAG group selector '{trimmed}'"))?;
        return Ok(CliNodeSelector::DagGroup(g));
    }
    if let Some(rest) = trimmed
        .strip_prefix("#s")
        .or_else(|| trimmed.strip_prefix("@s"))
        .or_else(|| trimmed.strip_prefix("fact:"))
    {
        let id = rest
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("invalid fact selector '{trimmed}'"))?;
        return Ok(CliNodeSelector::FactOrDense {
            dense_hint: u32::try_from(id).ok(),
            fact_id: id,
        });
    }
    if let Some(rest) = trimmed
        .strip_prefix("dense:")
        .or_else(|| trimmed.strip_prefix("node:"))
    {
        let d = rest
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("invalid dense/node selector '{trimmed}'"))?;
        return Ok(CliNodeSelector::DenseOnly(d));
    }
    let n = trimmed
        .parse::<u64>()
        .map_err(|_| format!("invalid numeric selector '{trimmed}'"))?;
    Ok(CliNodeSelector::FactOrDense {
        dense_hint: u32::try_from(n).ok(),
        fact_id: n,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn run_expand_node_cmd(cli_args: &[String]) {
    use babelea::bpack_compress::open_bpack_auto;
    use babelea::serve::bproof::{
        compute_bsrc_merkle_root, hash256, hex_encode, BproofIssueParams, BproofSpanInput,
        BsrcMerkleTree, TRUST_TIER_L1_CORROBORATED, TRUST_TIER_L2_VERIFIED,
    };
    use babelea::serve::infinite_rpc::{
        build_compacted_dag_table, verify_bproof_covers_intervals, DEFAULT_DAG_TAU_HARD,
        DEFAULT_DAG_TAU_SOFT,
    };
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    if cli_args.is_empty() {
        usage();
    }
    let pack_path = PathBuf::from(expand_tilde_path(
        validate_positional_arg(&cli_args[0]).unwrap_or_else(|e| {
            eprintln!("error: {e}");
            usage();
        }),
    ));
    let mut selector: Option<String> = None;
    let mut explicit_span: Option<(usize, usize)> = None;
    let mut bsrc_override: Option<PathBuf> = None;
    let mut tomb_override: Option<PathBuf> = None;
    let mut bproof_path: Option<PathBuf> = None;
    let mut proof_out_path: Option<PathBuf> = None;
    let mut issue_proof = false;
    let mut tau_soft: usize = DEFAULT_DAG_TAU_SOFT;
    let mut tau_hard: usize = DEFAULT_DAG_TAU_HARD;
    let mut max_bytes: usize = 256 * 1024;
    let mut as_json = false;

    let mut i = 1usize;
    if i < cli_args.len() && !cli_args[i].starts_with('-') {
        selector = Some(cli_args[i].clone());
        i += 1;
    }
    while i < cli_args.len() {
        match cli_args[i].as_str() {
            "--node" | "--fact" => {
                selector = Some(require_flag_value(cli_args, i).to_string());
                i += 2;
            }
            "--span" => {
                let raw_sp = require_flag_value(cli_args, i);
                let Some((off_s, len_s)) = raw_sp.split_once(':') else {
                    eprintln!("expand-node error: --span expects OFFSET:LEN");
                    std::process::exit(2);
                };
                let off = off_s.parse::<usize>().unwrap_or_else(|_| usage());
                let len = len_s.parse::<usize>().unwrap_or_else(|_| usage());
                if len == 0 {
                    eprintln!("expand-node error: span length must be >= 1");
                    std::process::exit(2);
                }
                explicit_span = Some((off, len));
                i += 2;
            }
            "--bsrc" => {
                bsrc_override = Some(PathBuf::from(expand_tilde_path(require_flag_value(
                    cli_args, i,
                ))));
                i += 2;
            }
            "--tombstone" | "--btomb" => {
                tomb_override = Some(PathBuf::from(expand_tilde_path(require_flag_value(
                    cli_args, i,
                ))));
                i += 2;
            }
            "--tau-soft" => {
                tau_soft = require_flag_value(cli_args, i)
                    .parse::<usize>()
                    .unwrap_or_else(|_| usage())
                    .max(1);
                i += 2;
            }
            "--tau-hard" => {
                tau_hard = require_flag_value(cli_args, i)
                    .parse::<usize>()
                    .unwrap_or_else(|_| usage())
                    .max(1);
                i += 2;
            }
            "--bproof" => {
                bproof_path = Some(PathBuf::from(expand_tilde_path(require_flag_value(
                    cli_args, i,
                ))));
                i += 2;
            }
            "--issue-proof" => {
                issue_proof = true;
                i += 1;
            }
            "--proof-out" => {
                proof_out_path = Some(PathBuf::from(expand_tilde_path(require_flag_value(
                    cli_args, i,
                ))));
                issue_proof = true;
                i += 2;
            }
            "--max-bytes" => {
                max_bytes = require_flag_value(cli_args, i)
                    .parse::<usize>()
                    .unwrap_or_else(|_| usage())
                    .max(1);
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            _ => usage(),
        }
    }
    if tau_hard < tau_soft {
        tau_hard = tau_soft;
    }

    let bsrc_path = bsrc_override.unwrap_or_else(|| derive_sibling_bsrc_path(&pack_path));
    let mut protected_inputs = collect_cli_pack_protected_paths(
        &pack_path,
        &bsrc_path,
        tomb_override.as_deref(),
        bproof_path.as_deref(),
        None,
    );
    for reserved_in_sidecar in collect_cli_pack_reserved_companion_paths(&pack_path) {
        if !protected_inputs
            .iter()
            .any(|p| cli_paths_alias(p, &reserved_in_sidecar))
        {
            protected_inputs.push(reserved_in_sidecar);
        }
    }
    if let Some(out_p) = &proof_out_path {
        if let Err(e) = validate_cli_proof_out_path(out_p, &protected_inputs) {
            eprintln!("expand-node error: {e}");
            std::process::exit(1);
        }
    }

    let pack = open_bpack_auto(&pack_path).unwrap_or_else(|e| {
        eprintln!(
            "expand-node error: failed to open '{}': {e}",
            pack_path.display()
        );
        std::process::exit(1);
    });
    let tomb_opt =
        load_cli_pack_tombstone(&pack_path, tomb_override.as_deref(), pack.num_facts())
            .unwrap_or_else(|e| {
                eprintln!("expand-node error: {e}");
                std::process::exit(1);
            });
    let (bsrc_bytes, bsrc_compressed) = match load_optional_bsrc_decoded(&bsrc_path) {
        Ok(Some(pair)) => pair,
        Ok(None) => {
            eprintln!(
                "expand-node error: .bsrc sidecar not found at '{}'",
                bsrc_path.display()
            );
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("expand-node error: {e}");
            std::process::exit(1);
        }
    };

    // Resolved `(fact_id, dense_id_opt, byte_start, byte_len)` member spans + requested `.bsrc` intervals.
    let mut member_spans: Vec<(u64, Option<u32>, usize, usize)> = Vec::new();
    let mut requested_intervals: Vec<(usize, usize)> = Vec::new();
    let mut summary_node_label: Option<String> = None;
    let mut has_explicit_fact_sel = false;

    if let Some((off, len)) = explicit_span {
        let Some(req_end) = off.checked_add(len) else {
            eprintln!("expand-node error: span byte offset overflow");
            std::process::exit(1);
        };
        if req_end > bsrc_bytes.len() {
            eprintln!(
                "expand-node error: span ({off}..{req_end}) exceeds .bsrc size {}",
                bsrc_bytes.len()
            );
            std::process::exit(1);
        }
        let mut covering = Vec::new();
        for d in 0..pack.num_facts() {
            let Some((fs, fe)) = pack.fact_span(d) else {
                continue;
            };
            if fe <= fs || !(fs < req_end && fe > off) {
                continue;
            }
            let meta = pack.fact_meta_v2(d);
            let fid = meta.map_or(u64::from(d), |m| m.fact_id_hash);
            if meta.is_some_and(|m| m.is_superseded())
                || tomb_opt.as_ref().is_some_and(|t| t.is_dead(d))
            {
                eprintln!(
                    "expand-node error: refusing expansion of span overlapping revoked/superseded fact_id {fid}"
                );
                std::process::exit(1);
            }
            covering.push((fid, d, fs, fe - fs));
        }
        if pack.num_facts() > 0 && covering.is_empty() {
            eprintln!(
                "expand-node error: refusing raw span ({off}..{req_end}) not covered by any active .bpack fact"
            );
            std::process::exit(1);
        }
        let primary_fid = covering.first().map_or(0u64, |c| c.0);
        let primary_dense = if covering.len() == 1 {
            Some(covering[0].1)
        } else {
            None
        };
        member_spans.push((primary_fid, primary_dense, off, len));
        requested_intervals.push((off, req_end));
    } else if let Some(sel_str) = &selector {
        let parsed_sel = parse_cli_node_selector(sel_str).unwrap_or_else(|e| {
            eprintln!("expand-node error: {e}");
            std::process::exit(2);
        });
        match parsed_sel {
            CliNodeSelector::DagGroup(g_idx) => {
                let tok = resolve_cli_tokenizer();
                let dag_table = build_compacted_dag_table(
                    &pack,
                    tomb_opt.as_ref(),
                    Some(&bsrc_bytes),
                    &tok,
                    tau_soft,
                    tau_hard,
                );
                let Some(group) = dag_table.groups.get(g_idx) else {
                    eprintln!(
                        "expand-node error: DAG summary group 'dag:{g_idx}' not found (compacted DAG has {} groups)",
                        dag_table.groups.len()
                    );
                    std::process::exit(1);
                };
                if group.leaf_indices.is_empty() {
                    eprintln!("expand-node error: DAG summary group 'dag:{g_idx}' is empty");
                    std::process::exit(1);
                }
                summary_node_label = Some(format!("dag:{g_idx}"));
                for &li in &group.leaf_indices {
                    let dense_id = dag_table.leaves[li].dense_id;
                    let meta = pack.fact_meta_v2(dense_id);
                    let fid = meta.map_or(u64::from(dense_id), |m| m.fact_id_hash);
                    if meta.is_some_and(|m| m.is_superseded())
                        || tomb_opt.as_ref().is_some_and(|t| t.is_dead(dense_id))
                    {
                        eprintln!(
                            "expand-node error: refusing expansion of revoked/superseded fact_id {fid}"
                        );
                        std::process::exit(1);
                    }
                    let Some((s, e)) = pack.fact_span(dense_id) else {
                        eprintln!("expand-node error: fact_id {fid} has no .bsrc byte span");
                        std::process::exit(1);
                    };
                    let blen = e.saturating_sub(s);
                    if blen == 0 || e > bsrc_bytes.len() {
                        eprintln!("expand-node error: fact_id {fid} has invalid .bsrc span ({s}..{e})");
                        std::process::exit(1);
                    }
                    member_spans.push((fid, Some(dense_id), s, blen));
                    requested_intervals.push((s, e));
                }
            }
            other => {
                has_explicit_fact_sel = true;
                let dense_id = match other {
                    CliNodeSelector::DenseOnly(d) => {
                        if d >= pack.num_facts() {
                            eprintln!("expand-node error: selector '{sel_str}' out of bounds");
                            std::process::exit(1);
                        }
                        d
                    }
                    CliNodeSelector::FactOrDense {
                        dense_hint,
                        fact_id,
                    } => {
                        if let Some(d) = pack.find_dense_id(fact_id) {
                            d
                        } else if let Some(d) = dense_hint.filter(|&d| d < pack.num_facts()) {
                            d
                        } else {
                            eprintln!(
                                "expand-node error: selector '{sel_str}' not found in '{}'",
                                pack_path.display()
                            );
                            std::process::exit(1);
                        }
                    }
                    CliNodeSelector::DagGroup(_) => unreachable!(),
                };
                let meta = pack.fact_meta_v2(dense_id);
                let fid = meta.map_or(u64::from(dense_id), |m| m.fact_id_hash);
                if meta.is_some_and(|m| m.is_superseded())
                    || tomb_opt.as_ref().is_some_and(|t| t.is_dead(dense_id))
                {
                    eprintln!(
                        "expand-node error: refusing expansion of revoked/superseded fact_id {fid}"
                    );
                    std::process::exit(1);
                }
                let Some((s, e)) = pack.fact_span(dense_id) else {
                    eprintln!("expand-node error: fact_id {fid} has no .bsrc byte span");
                    std::process::exit(1);
                };
                let blen = e.saturating_sub(s);
                if blen == 0 || e > bsrc_bytes.len() {
                    eprintln!("expand-node error: fact_id {fid} has invalid .bsrc span ({s}..{e})");
                    std::process::exit(1);
                }
                member_spans.push((fid, Some(dense_id), s, blen));
                requested_intervals.push((s, e));
            }
        }
    } else {
        eprintln!("expand-node error: specify <node_or_fact_id>, --node ID, or --span OFFSET:LEN");
        usage();
    }

    let mut pieces = Vec::with_capacity(requested_intervals.len());
    for &(s, e) in &requested_intervals {
        let Some(slice) = bsrc_bytes.get(s..e) else {
            eprintln!(
                "expand-node error: span ({s}..{e}) exceeds .bsrc size {}",
                bsrc_bytes.len()
            );
            std::process::exit(1);
        };
        let Ok(piece) = std::str::from_utf8(slice) else {
            eprintln!("expand-node error: .bsrc span ({s}..{e}) is not valid UTF-8");
            std::process::exit(1);
        };
        pieces.push(piece);
    }
    let text_owned = pieces.join("\n");
    let excerpt_byte_len = text_owned.len();
    let fact_id = member_spans[0].0;

    if excerpt_byte_len == 0 || excerpt_byte_len > max_bytes {
        eprintln!(
            "expand-node error: span byte_len {excerpt_byte_len} invalid or exceeds max_bytes {max_bytes}"
        );
        std::process::exit(1);
    }

    let merkle_root = compute_bsrc_merkle_root(&bsrc_bytes);
    let span_sha = hash256(text_owned.as_bytes());

    let mut bproof_obj: Option<JsonVal> = None;
    let mut issued_cert_hex: Option<String> = None;

    if let Some(bp) = &bproof_path {
        let raw_cert = std::fs::read(bp).unwrap_or_else(|e| {
            eprintln!("expand-node error: failed to read '{}': {e}", bp.display());
            std::process::exit(1);
        });
        let cert = BproofCertificate::from_bytes(&raw_cert).unwrap_or_else(|e| {
            eprintln!("expand-node error: invalid .bproof certificate: {e}");
            std::process::exit(1);
        });
        let mut revoked_ids = Vec::new();
        for sp in &cert.spans {
            let sp_s = sp.byte_start as usize;
            let sp_e = sp_s.saturating_add(sp.byte_len as usize);
            if sp.fact_id != 0 {
                if let Some(d) = pack.find_dense_id(sp.fact_id) {
                    let dead = pack.fact_meta_v2(d).is_some_and(|m| m.is_superseded())
                        || tomb_opt.as_ref().is_some_and(|t| t.is_dead(d));
                    if dead && !revoked_ids.contains(&sp.fact_id) {
                        revoked_ids.push(sp.fact_id);
                    }
                }
            } else {
                for d in 0..pack.num_facts() {
                    let Some((fs, fe)) = pack.fact_span(d) else {
                        continue;
                    };
                    if fe <= fs || !(fs < sp_e && fe > sp_s) {
                        continue;
                    }
                    let dead = pack.fact_meta_v2(d).is_some_and(|m| m.is_superseded())
                        || tomb_opt.as_ref().is_some_and(|t| t.is_dead(d));
                    if dead {
                        let fid = pack
                            .fact_meta_v2(d)
                            .map_or(u64::from(d), |m| m.fact_id_hash);
                        eprintln!(
                            "expand-node error: .bproof span overlaps revoked/superseded fact_id {fid}"
                        );
                        std::process::exit(1);
                    }
                }
            }
        }
        let verify_ctx = BproofVerifyContext {
            expected_merkle_root: Some(merkle_root),
            expected_commitment_digest: None,
            expected_manifest_gen: None,
            required_as_of_day: None,
            required_min_trust_tier: TRUST_TIER_L1_CORROBORATED,
            require_unsat_checked: false,
            max_conformal_alpha_q8: None,
            engine: None,
            revoked_fact_ids: &revoked_ids,
            live_trust_tiers: &[],
            expected_fact_spans: &[],
            enforce_bitemporal_window: false,
            enforce_valid_window: false,
            full_source_audit: true,
        };
        let report = verify_bproof_offline(&cert, &bsrc_bytes, &verify_ctx);
        if !report.valid {
            eprintln!(
                "expand-node error: .bproof verification failed ({:?})",
                report.reject_reason
            );
            std::process::exit(1);
        }
        let exp_fid = if has_explicit_fact_sel {
            Some(fact_id)
        } else {
            None
        };
        if let Err(e) = verify_bproof_covers_intervals(
            &cert,
            &requested_intervals,
            exp_fid,
            TRUST_TIER_L1_CORROBORATED,
        ) {
            eprintln!("expand-node error: .bproof span coverage failed ({e})");
            std::process::exit(1);
        }
        if let Some(out_p) = &proof_out_path {
            write_validated_cli_proof_out(out_p, &raw_cert, &protected_inputs).unwrap_or_else(
                |e| {
                    eprintln!("expand-node error: {e}");
                    std::process::exit(1);
                },
            );
        }
        let cert_hex = hex_encode(&raw_cert);
        let mut bm = BTreeMap::new();
        bm.insert("valid".to_string(), JsonVal::Bool(true));
        bm.insert("certificate_hex".to_string(), JsonVal::Str(cert_hex));
        bm.insert(
            "merkle_root_hex".to_string(),
            JsonVal::Str(hex_encode_32(&cert.header.bsrc_merkle_root)),
        );
        bproof_obj = Some(JsonVal::Obj(bm));
    } else if issue_proof {
        let mut span_inputs = Vec::with_capacity(member_spans.len());
        for &(fid, _, s, blen) in &member_spans {
            if blen > usize::from(u16::MAX) {
                eprintln!(
                    "expand-node error: span byte_len {blen} exceeds 65535-byte .bproof descriptor limit"
                );
                std::process::exit(1);
            }
            span_inputs.push(BproofSpanInput {
                fact_id: fid,
                byte_start: s,
                byte_len: blen,
                trust_tier: TRUST_TIER_L2_VERIFIED,
            });
        }
        let tree = BsrcMerkleTree::build(&bsrc_bytes);
        let cert = BproofCertificate::issue(
            &tree,
            BproofIssueParams {
                manifest_gen: 1,
                as_of_day: 20_805,
                modality: 0,
                conformal_alpha_q8: 13,
                min_trust_tier: TRUST_TIER_L1_CORROBORATED,
                unsat_checked: true,
            },
            &span_inputs,
        )
        .unwrap_or_else(|e| {
            eprintln!("expand-node error: failed to issue .bproof: {e}");
            std::process::exit(1);
        });
        let cert_bytes = cert.to_bytes();
        if let Some(out_p) = &proof_out_path {
            write_validated_cli_proof_out(out_p, &cert_bytes, &protected_inputs).unwrap_or_else(
                |e| {
                    eprintln!("expand-node error: {e}");
                    std::process::exit(1);
                },
            );
        }
        let cert_hex = hex_encode(&cert_bytes);
        let mut bm = BTreeMap::new();
        bm.insert("valid".to_string(), JsonVal::Bool(true));
        bm.insert("certificate_hex".to_string(), JsonVal::Str(cert_hex.clone()));
        bm.insert(
            "merkle_root_hex".to_string(),
            JsonVal::Str(hex_encode_32(&cert.header.bsrc_merkle_root)),
        );
        bm.insert(
            "digest_hex".to_string(),
            JsonVal::Str(hex_encode_32(&cert.commitment_digest())),
        );
        issued_cert_hex = Some(cert_hex);
        bproof_obj = Some(JsonVal::Obj(bm));
    }

    if as_json {
        let is_contiguous = requested_intervals.len() == 1;
        let spans_json: Vec<JsonVal> = requested_intervals
            .iter()
            .enumerate()
            .map(|(idx, &(s, e))| {
                let slen = e.saturating_sub(s);
                let s_sha = hash256(&bsrc_bytes[s..e]);
                let (fid_val, dense_val) = if requested_intervals.len() == member_spans.len() {
                    let (mfid, mdense, _, _) = member_spans[idx];
                    (
                        JsonVal::Str(mfid.to_string()),
                        match mdense {
                            Some(d) => JsonVal::UInt(u64::from(d)),
                            None => JsonVal::Null,
                        },
                    )
                } else {
                    (
                        JsonVal::Str(fact_id.to_string()),
                        match member_spans[0].1 {
                            Some(d) => JsonVal::UInt(u64::from(d)),
                            None => JsonVal::Null,
                        },
                    )
                };
                let mut sm = BTreeMap::new();
                sm.insert("fact_id".to_string(), fid_val);
                sm.insert("fact_dense_id".to_string(), dense_val);
                sm.insert("bsrc_offset".to_string(), JsonVal::UInt(s as u64));
                sm.insert("byte_offset".to_string(), JsonVal::UInt(s as u64));
                sm.insert("byte_len".to_string(), JsonVal::UInt(slen as u64));
                sm.insert("byte_end".to_string(), JsonVal::UInt(e as u64));
                sm.insert("sha256_hex".to_string(), JsonVal::Str(hex_encode_32(&s_sha)));
                JsonVal::Obj(sm)
            })
            .collect();

        let (bsrc_off_val, byte_off_val, byte_len_val, byte_end_val) = if is_contiguous {
            let (s, e) = requested_intervals[0];
            let l = e.saturating_sub(s);
            (
                JsonVal::UInt(s as u64),
                JsonVal::UInt(s as u64),
                JsonVal::UInt(l as u64),
                JsonVal::UInt(e as u64),
            )
        } else {
            (JsonVal::Null, JsonVal::Null, JsonVal::Null, JsonVal::Null)
        };

        let mut out = BTreeMap::new();
        out.insert("fact_id".to_string(), JsonVal::Str(fact_id.to_string()));
        out.insert(
            "fact_ids".to_string(),
            JsonVal::Arr(
                member_spans
                    .iter()
                    .map(|(fid, _, _, _)| JsonVal::Str(fid.to_string()))
                    .collect(),
            ),
        );
        out.insert(
            "member_count".to_string(),
            JsonVal::UInt(member_spans.len() as u64),
        );
        if let Some(sn) = summary_node_label {
            out.insert("summary_node_id".to_string(), JsonVal::Str(sn));
        }
        out.insert("contiguous_span".to_string(), JsonVal::Bool(is_contiguous));
        out.insert("bsrc_offset".to_string(), bsrc_off_val);
        out.insert("byte_offset".to_string(), byte_off_val);
        out.insert("byte_len".to_string(), byte_len_val);
        out.insert("byte_end".to_string(), byte_end_val);
        out.insert(
            "excerpt_byte_len".to_string(),
            JsonVal::UInt(excerpt_byte_len as u64),
        );
        out.insert("spans".to_string(), JsonVal::Arr(spans_json));
        out.insert("bsrc_compressed".to_string(), JsonVal::Bool(bsrc_compressed));
        out.insert("span_sha256_hex".to_string(), JsonVal::Str(hex_encode_32(&span_sha)));
        out.insert(
            "bsrc_merkle_root_hex".to_string(),
            JsonVal::Str(hex_encode_32(&merkle_root)),
        );
        out.insert("text".to_string(), JsonVal::Str(text_owned));
        if let Some(bp_val) = bproof_obj {
            out.insert("bproof".to_string(), bp_val);
        }
        println!("{}", JsonVal::Obj(out).to_json_string());
    } else {
        println!("{text_owned}");
        if let Some(cert_hex) = &issued_cert_hex {
            println!("bproof_hex: {cert_hex}");
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_comma_u32_tokens(raw: &str) -> Result<Vec<u32>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        let v = t
            .parse::<u32>()
            .map_err(|_| format!("invalid u32 token '{t}'"))?;
        out.push(v);
    }
    if out.is_empty() {
        return Err("expected at least one u32 token".to_string());
    }
    Ok(out)
}

#[cfg(not(target_arch = "wasm32"))]
fn run_draft_bench_cmd(cli_args: &[String]) {
    use babelea::bpack_compress::open_bpack_auto;
    use babelea::ffi::{
        babelea_draft_handle_free, babelea_draft_handle_new, babelea_draft_handle_push_fact,
        babelea_mtp_graft_propose, verify_greedy_grafted_continuation, BabeleaDraftConfig,
        BabeleaDraftNode, BabeleaMtpBranch, BABELEA_MAX_TREE_NODES, BABELEA_OK,
    };
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::time::Instant;

    let mut pack_path: Option<PathBuf> = None;
    let mut synthetic_facts: usize = 16;
    let mut prefix_override: Option<Vec<u32>> = None;
    let mut mtp_branches: Vec<BabeleaMtpBranch> = Vec::new();
    let mut iters: usize = 100;
    let mut max_depth: u8 = 16;
    let mut max_branch: u8 = 4;
    let mut max_nodes: u8 = 64;
    let mut as_json = false;

    let mut i = 0usize;
    if i < cli_args.len() && !cli_args[i].starts_with('-') {
        pack_path = Some(PathBuf::from(expand_tilde_path(&cli_args[i])));
        i += 1;
    }
    while i < cli_args.len() {
        match cli_args[i].as_str() {
            "--pack" => {
                pack_path = Some(PathBuf::from(expand_tilde_path(require_flag_value(cli_args, i))));
                i += 2;
            }
            "--synthetic" => {
                synthetic_facts = require_flag_value(cli_args, i)
                    .parse::<usize>()
                    .unwrap_or_else(|_| usage())
                    .clamp(1, 2048);
                i += 2;
            }
            "--prefix" => {
                let parsed = parse_comma_u32_tokens(require_flag_value(cli_args, i))
                    .unwrap_or_else(|e| {
                        eprintln!("draft-bench error: --prefix: {e}");
                        std::process::exit(2);
                    });
                prefix_override = Some(parsed);
                i += 2;
            }
            "--mtp" => {
                let raw_mtp = require_flag_value(cli_args, i);
                let (tok_part, score_q8) = if let Some((lhs, rhs)) = raw_mtp.split_once(':') {
                    let sc = rhs.parse::<u16>().unwrap_or_else(|_| usage());
                    (lhs, sc)
                } else {
                    (raw_mtp, 224u16)
                };
                let toks = parse_comma_u32_tokens(tok_part).unwrap_or_else(|e| {
                    eprintln!("draft-bench error: --mtp: {e}");
                    std::process::exit(2);
                });
                let Some(branch) = BabeleaMtpBranch::from_slice(&toks, score_q8) else {
                    eprintln!("draft-bench error: --mtp branch must have 1..=4 tokens");
                    std::process::exit(2);
                };
                mtp_branches.push(branch);
                i += 2;
            }
            "--iters" => {
                iters = require_flag_value(cli_args, i)
                    .parse::<usize>()
                    .unwrap_or_else(|_| usage())
                    .max(1);
                i += 2;
            }
            "--max-depth" => {
                max_depth = require_flag_value(cli_args, i)
                    .parse::<u8>()
                    .unwrap_or_else(|_| usage())
                    .clamp(1, 16);
                i += 2;
            }
            "--max-branch" => {
                max_branch = require_flag_value(cli_args, i)
                    .parse::<u8>()
                    .unwrap_or_else(|_| usage())
                    .clamp(1, 4);
                i += 2;
            }
            "--max-nodes" => {
                max_nodes = require_flag_value(cli_args, i)
                    .parse::<u8>()
                    .unwrap_or_else(|_| usage())
                    .clamp(1, 128);
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            _ => usage(),
        }
    }

    let mut sequences: Vec<Vec<u32>> = Vec::new();
    if let Some(pp) = &pack_path {
        let pack = open_bpack_auto(pp).unwrap_or_else(|e| {
            eprintln!("draft-bench error: failed to open '{}': {e}", pp.display());
            std::process::exit(1);
        });
        let tomb_opt = load_cli_pack_tombstone(pp, None, pack.num_facts()).unwrap_or_else(|e| {
            eprintln!("draft-bench error: {e}");
            std::process::exit(1);
        });
        for d in 0..pack.num_facts().min(2048) {
            if pack.fact_meta_v2(d).is_some_and(|m| m.is_superseded())
                || tomb_opt.as_ref().is_some_and(|t| t.is_dead(d))
            {
                continue;
            }
            let toks = pack.fact_tokens(d);
            if toks.len() >= 3 {
                sequences.push(toks.to_vec());
            }
        }
    } else {
        for f in 0..synthetic_facts {
            let mut seq = Vec::with_capacity(18);
            seq.push(100);
            seq.push(101);
            seq.push(102 + (f % 4) as u32);
            for step in 0..14u32 {
                seq.push(1_000 + (f as u32) * 32 + step);
            }
            sequences.push(seq);
        }
    }

    if sequences.is_empty() {
        sequences.push(vec![100, 101, 102, 103, 104, 105]);
    }

    let anchor_seq = sequences
        .iter()
        .find(|s| s.len() >= 5)
        .unwrap_or(&sequences[0])
        .clone();
    let prefix = prefix_override.unwrap_or_else(|| {
        let plen = anchor_seq.len().clamp(1, 2);
        anchor_seq[..plen].to_vec()
    });
    if mtp_branches.is_empty() && anchor_seq.len() > prefix.len() {
        let rem = &anchor_seq[prefix.len()..];
        let mlen = rem.len().min(3);
        if let Some(b) = BabeleaMtpBranch::from_slice(&rem[..mlen], 240) {
            mtp_branches.push(b);
        }
    }

    let handle = babelea_draft_handle_new();
    if handle.is_null() {
        eprintln!("draft-bench error: failed to allocate BabeleaDraftHandle");
        std::process::exit(1);
    }

    let cfg = BabeleaDraftConfig {
        min_suffix_len: 2,
        max_suffix_len: 8,
        max_depth: u32::from(max_depth),
        max_branch: u32::from(max_branch),
        max_nodes: u32::from(max_nodes),
    };
    let mut nodes = [BabeleaDraftNode::default(); BABELEA_MAX_TREE_NODES];
    let mut mask_lo = [0u64; BABELEA_MAX_TREE_NODES];
    let mut mask_hi = [0u64; BABELEA_MAX_TREE_NODES];
    let mut written = 0usize;

    let elapsed_ns = unsafe {
        for seq in &sequences {
            let rc = babelea_draft_handle_push_fact(handle, seq.as_ptr(), seq.len());
            if rc != BABELEA_OK {
                babelea_draft_handle_free(handle);
                eprintln!("draft-bench error: babelea_draft_handle_push_fact returned {rc}");
                std::process::exit(1);
            }
        }
        let mtp_ptr = if mtp_branches.is_empty() {
            std::ptr::null()
        } else {
            mtp_branches.as_ptr()
        };
        let t0 = Instant::now();
        for _ in 0..iters {
            let rc = babelea_mtp_graft_propose(
                handle,
                prefix.as_ptr(),
                prefix.len(),
                mtp_ptr,
                mtp_branches.len(),
                &cfg,
                nodes.as_mut_ptr(),
                mask_lo.as_mut_ptr(),
                mask_hi.as_mut_ptr(),
                BABELEA_MAX_TREE_NODES,
                &mut written,
            );
            if rc != BABELEA_OK {
                babelea_draft_handle_free(handle);
                eprintln!("draft-bench error: babelea_mtp_graft_propose returned {rc}");
                std::process::exit(1);
            }
        }
        let dt = t0.elapsed().as_nanos();
        babelea_draft_handle_free(handle);
        dt
    };

    let mut causal_mask_valid = true;
    for idx in 0..written {
        let n = nodes[idx];
        let mask = u128::from(mask_lo[idx]) | (u128::from(mask_hi[idx]) << 64);
        let self_bit = 1u128 << idx;
        if n.parent < 0 {
            if n.parent != -1 || n.depth != 1 || mask != self_bit {
                causal_mask_valid = false;
                break;
            }
        } else {
            let p = n.parent as usize;
            if p >= idx || n.depth != nodes[p].depth.saturating_add(1) {
                causal_mask_valid = false;
                break;
            }
            let pmask = u128::from(mask_lo[p]) | (u128::from(mask_hi[p]) << 64);
            if mask != (pmask | self_bit) {
                causal_mask_valid = false;
                break;
            }
        }
    }

    let oracle = if anchor_seq.len() > prefix.len() {
        &anchor_seq[prefix.len()..]
    } else {
        &[]
    };
    let greedy_accepted = verify_greedy_grafted_continuation(&nodes[..written], oracle);
    let avg_ns = (elapsed_ns / (iters as u128)) as u64;
    let avg_us = (avg_ns as f64) / 1_000.0;
    let within_sla = avg_us <= 10.0;

    if as_json {
        let mut m = BTreeMap::new();
        m.insert("iters".to_string(), JsonVal::UInt(iters as u64));
        m.insert("indexed_facts".to_string(), JsonVal::UInt(sequences.len() as u64));
        m.insert("node_count".to_string(), JsonVal::UInt(written as u64));
        m.insert("causal_mask_valid".to_string(), JsonVal::Bool(causal_mask_valid));
        m.insert("greedy_accepted_tokens".to_string(), JsonVal::UInt(greedy_accepted as u64));
        m.insert("avg_latency_ns".to_string(), JsonVal::UInt(avg_ns));
        m.insert("avg_latency_us".to_string(), JsonVal::Num(avg_us));
        m.insert("within_10us_sla".to_string(), JsonVal::Bool(within_sla));
        println!("{}", JsonVal::Obj(m).to_json_string());
    } else {
        println!("iters: {iters}");
        println!("indexed_facts: {}", sequences.len());
        println!("node_count: {written}");
        println!("causal_mask_valid: {causal_mask_valid}");
        println!("greedy_accepted_tokens: {greedy_accepted}");
        println!("avg_latency_us: {avg_us:.3}");
        println!("within_10us_sla: {within_sla}");
    }

    if !causal_mask_valid {
        std::process::exit(1);
    }
}

fn run_sigma_bench_cmd(seed: u64, as_json: bool) {
    let report = match O200kTokenizer::try_new() {
        Some(tok) => run_sigma_benchmark_suite_with_tokenizer(seed, &tok),
        None => run_sigma_benchmark_suite_with_tokenizer(seed, &NaiveTokenizer),
    };
    if as_json {
        println!("{}", report.to_json().to_json_string());
    } else {
        print!("{}", report.to_markdown_table());
    }
}

const USAGE_TEXT: &str = "usage:\n  \
     babelea --version | -V\n  \
     babelea --help | -h\n  \
     babelea init <out.bpack>\n  \
     babelea run <file> <query> [--budget N] [--show-pack]\n  \
     babelea export <input.bfacts|input.txt> <out.bpack> [--pack NAME]\n  \
     babelea inspect <file.bpack>\n  \
     babelea query-pack <file.bpack> <query> [--top-k N] [--budget N] [--facet NAME] [--tombstone FILE] [--dedup] [--multihop] [--reason] [--profile FILE] [--show-pack]\n  \
     babelea serve <file.bpack> [--tombstone FILE] [--wal FILE] [--auto-compact N] [--mem-repo DIR] [--mount [domain:]name=FILE] [--no-phonetic] [--phonetic-weight F] [--stigmergy-max-waves N]\n  \
     babelea eval-smoke <file.bpack> <cases.jsonl> [--mount [domain:]name=FILE] [--budget N] [--top-k N]\n  \
     babelea hook prefetch <file.bpack> [<query>] [--wal FILE] [--tombstone FILE] [--mem-repo DIR] [--mount [domain:]name=FILE] [--session S] [--budget N] [--delta-budget N] [--no-kv-delta] [--json]\n  \
     babelea hook ingest <file.bpack> [<text>] [--wal FILE] [--tombstone FILE] [--mem-repo DIR] [--session S] [--pack NAME] [--auto-compact N] [--trust-tier TIER]\n  \
     babelea pipe <file.bpack> [--budget N] [--top-k N] [--bsrc FILE] [--gate] [--dedup] [--multihop] [--reason] [--emit-slots] [--profile FILE]\n  \
     babelea sync <dir> <file.bpack> [--manifest FILE] [--trust-tier TIER]\n  \
     babelea tune <file.bpack> --queries <bench.jsonl> [--budget N] [--rounds R] [-o|--out tuning.json]\n  \
     babelea bench [<file.bpack>...] [--synthetic N] [--queries FILE] [--iters N] [--budget N] [--top-k N] [--profile FILE]\n  \
     babelea mem-ingest <repo_dir> [<input_file_or_text>] [--today YYYY-MM-DD] [--subject S] [--core] [--pin]\n  \
     babelea mem-decay <repo_dir> [--today YYYY-MM-DD]\n  \
     babelea mem-index <repo_dir>\n  \
     babelea diff <old.bpack> <new.bpack> [--json] [--allow-disjoint-packs]\n  \
     babelea merge <base.bpack> <ours.bpack> <theirs.bpack> -o <out.bpack> [--json] [--allow-disjoint-packs]\n  \
     babelea what-if <file.bpack> --change <expr|signature> [--budget N] [--json]\n  \
     babelea verify-proof <proof.bproof> --bsrc <file.bsrc> [--bpack <file.bpack>] [--tombstone FILE] [--expected-commitment HEX] [--expected-merkle-root HEX] [--expected-manifest-gen N] [--as-of-day D] [--no-full-source-audit] [--json]\n  \
     babelea sigma-bench [--seed N] [--json]\n  \
     babelea web-search <query> [--rustxng <url>] [--budget N] [--include-domains d1,d2] [--max-results N] [--ttl SECS] [--cache-dir DIR] [--json]\n  \
     babelea web-sync <query> [--rustxng <url>] [--budget N] [--include-domains d1,d2] [--max-results N] [--ttl SECS] [--cache-dir DIR] [--json]\n  \
     babelea ingest-media <file> --pack <out.bpack> [--caption <text>] [--modality auto|image-rgb|audio-pcm|vq-tokens] [--width <W>] [--height <H>] [--store-raw-bsrc] [--json]\n  \
     babelea query-media <query_file> --pack <in.bpack> [--modality auto|image-rgb|audio-pcm|vq-tokens] [--width <W>] [--height <H>] [--top-k <N>] [--mode wand|bfmi] [--verify-proof] [--json]\n  \
     babelea compact-dag <file.bpack> [-o <out.dag.json|out.bpack>] [--tau-soft N] [--tau-hard N] [--bsrc FILE] [--tombstone FILE] [--json]\n  \
     babelea expand-node <file.bpack> [<node_or_fact_id>] [--node ID] [--span OFFSET:LEN] [--bsrc FILE] [--tombstone FILE] [--tau-soft N] [--tau-hard N] [--bproof FILE] [--issue-proof] [--proof-out FILE] [--max-bytes N] [--json]\n  \
     babelea draft-bench [<file.bpack>] [--pack FILE] [--synthetic N] [--prefix t1,t2,...] [--mtp t1,t2[:score]] [--iters N] [--max-depth D] [--max-branch B] [--max-nodes M] [--json]\n  \
     babelea uketori <bench|demo|hook> [--json]\n  \
     note: pass a fixed --pack NAME to `babelea export` across revisions for diff/merge.";

fn usage() -> ! {
    eprintln!("{USAGE_TEXT}");
    std::process::exit(2);
}

fn require_flag_value(args: &[String], i: usize) -> &str {
    let Some(val) = args.get(i + 1) else {
        usage();
    };
    if val.starts_with('-') {
        usage();
    }
    val.as_str()
}

fn validate_positional_arg(arg: &str) -> Result<&str, String> {
    if arg.is_empty() || arg.starts_with('-') {
        Err(format!(
            "invalid positional argument '{arg}': expected a value, not a flag"
        ))
    } else {
        Ok(arg)
    }
}

fn require_positional(args: &[String], idx: usize) -> &str {
    let Some(val) = args.get(idx) else {
        usage();
    };
    match validate_positional_arg(val) {
        Ok(s) => s,
        Err(msg) => {
            eprintln!("error: {msg}");
            usage();
        }
    }
}

fn hook_mismatched_flags(
    sub: &str,
    used_mount: bool,
    used_budget: bool,
    used_pack: bool,
    used_auto_compact: bool,
) -> Vec<&'static str> {
    let mut mismatched = Vec::new();
    match sub {
        "prefetch" => {
            if used_pack {
                mismatched.push("--pack");
            }
            if used_auto_compact {
                mismatched.push("--auto-compact");
            }
        }
        "ingest" => {
            if used_mount {
                mismatched.push("--mount");
            }
            if used_budget {
                mismatched.push("--budget");
            }
        }
        _ => {}
    }
    mismatched
}

fn ignored_profile_flags(
    cmd: &str,
    top_k_explicit: bool,
    dedup: bool,
    multihop: bool,
    multi_shard: bool,
) -> Vec<&'static str> {
    let mut ignored = Vec::new();
    match cmd {
        "query-pack" => {
            if top_k_explicit {
                ignored.push("--top-k");
            }
            if dedup {
                ignored.push("--dedup");
            }
            if multihop {
                ignored.push("--multihop");
            }
        }
        "pipe" => {
            if dedup {
                ignored.push("--dedup");
            }
            if multihop {
                ignored.push("--multihop");
            }
        }
        "bench" if multi_shard => {
            ignored.push("--profile");
        }
        _ => {}
    }
    ignored
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    if matches!(args[0].as_str(), "-V" | "--version") {
        println!("babelea {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if matches!(args[0].as_str(), "-h" | "--help" | "help")
        || args[1..].iter().any(|a| a == "-h" || a == "--help")
    {
        println!("{USAGE_TEXT}");
        return;
    }
    match args[0].as_str() {
        "init" => {
            if args.len() != 2 {
                usage();
            }
            let expanded = expand_tilde_path(require_positional(&args, 1));
            let out_path = Path::new(&expanded);
            let tok = resolve_cli_tokenizer();
            let created = OverlayEngine::ensure_bpack_exists(out_path, &tok)
            .unwrap_or_else(|e| {
                eprintln!("cannot initialize {expanded}: {e}");
                std::process::exit(1);
            });
            println!(
                "babelea init: {} ({})",
                expanded,
                if created { "created" } else { "already_exists" }
            );
        }
        "hook" => {
            if args.len() < 3 {
                usage();
            }
            let sub = require_positional(&args, 1);
            if !matches!(sub, "prefetch" | "ingest") {
                eprintln!("error: unknown hook subcommand '{sub}' (expected 'prefetch' or 'ingest')");
                usage();
            }
            let pack_path = expand_tilde_path(require_positional(&args, 2));
            let mut positional: Option<String> = None;
            let mut tomb: Option<String> = None;
            let mut wal: Option<String> = None;
            let mut mem_repo: Option<String> = None;
            let mut mounts: Vec<String> = Vec::new();
            let mut session: Option<String> = None;
            let mut pack_name = "agent".to_string();
            let mut budget = 256usize;
            let mut delta_budget: Option<usize> = None;
            let mut no_kv_delta = false;
            let mut json_out = false;
            let mut auto_compact: Option<usize> = None;
            let mut trust_tier = babelea::ingest::biba_manifest::TrustTier::L0Staging;
            let mut used_budget = false;
            let mut used_pack = false;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--tombstone" => {
                        tomb = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--wal" => {
                        wal = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--mem-repo" => {
                        mem_repo = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--mount" => {
                        mounts.push(require_flag_value(&args, i).to_string());
                        i += 2;
                    }
                    "--session" => {
                        session = Some(require_flag_value(&args, i).to_string());
                        i += 2;
                    }
                    "--pack" => {
                        pack_name = require_flag_value(&args, i).to_string();
                        used_pack = true;
                        i += 2;
                    }
                    "--budget" => {
                        budget = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        used_budget = true;
                        i += 2;
                    }
                    "--delta-budget" => {
                        delta_budget = Some(
                            require_flag_value(&args, i)
                                .parse()
                                .unwrap_or_else(|_| usage()),
                        );
                        i += 2;
                    }
                    "--no-kv-delta" => {
                        no_kv_delta = true;
                        i += 1;
                    }
                    "--json" => {
                        json_out = true;
                        i += 1;
                    }
                    "--auto-compact" => {
                        auto_compact = Some(
                            require_flag_value(&args, i)
                                .parse()
                                .unwrap_or_else(|_| usage()),
                        );
                        i += 2;
                    }
                    "--trust-tier" => {
                        let raw = require_flag_value(&args, i);
                        trust_tier = babelea::ingest::biba_manifest::TrustTier::parse_str(raw)
                            .unwrap_or_else(|| {
                                eprintln!(
                                    "error: invalid --trust-tier '{raw}' (expected L0Untrusted | L1Corroborated | L2Verified | L3Sovereign)"
                                );
                                usage();
                            });
                        i += 2;
                    }
                    s if !s.starts_with('-') && positional.is_none() => {
                        positional = Some(s.to_string());
                        i += 1;
                    }
                    _ => usage(),
                }
            }
            let mismatched = hook_mismatched_flags(
                sub,
                !mounts.is_empty(),
                used_budget,
                used_pack,
                auto_compact.is_some(),
            );
            if !mismatched.is_empty() {
                eprintln!(
                    "warning: 'hook {sub}' ignores unsupported flags: {}",
                    mismatched.join(", ")
                );
            }
            match sub {
                "prefetch" => {
                    let tok = resolve_cli_tokenizer();
                    run_hook_prefetch(
                        &tok,
                        &pack_path,
                        positional.as_deref(),
                        tomb.as_deref(),
                        wal.as_deref(),
                        mem_repo.as_deref(),
                        &mounts,
                        session.as_deref(),
                        budget,
                        delta_budget,
                        no_kv_delta,
                        json_out,
                    )
                }
                "ingest" => {
                    let tok = resolve_cli_tokenizer();
                    run_hook_ingest(
                        &tok,
                        &pack_path,
                        positional.as_deref(),
                        tomb.as_deref(),
                        wal.as_deref(),
                        mem_repo.as_deref(),
                        session.as_deref(),
                        &pack_name,
                        auto_compact,
                        trust_tier,
                    )
                }
                _ => usage(),
            }
        }
        "inspect" => {
            if args.len() != 2 {
                usage();
            }
            inspect_pack(&expand_tilde_path(require_positional(&args, 1)));
        }
        "export" => {
            if args.len() < 3 {
                usage();
            }
            let input_path = expand_tilde_path(require_positional(&args, 1));
            let out_path = expand_tilde_path(require_positional(&args, 2));
            let mut default_pack = input_path.clone();
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--pack" {
                    default_pack = require_flag_value(&args, i).to_string();
                    i += 2;
                } else {
                    usage();
                }
            }
            let tok = resolve_cli_tokenizer();
            export_pack(&tok, &input_path, &out_path, &default_pack, tok.fallback_label());
        }
        "query-pack" => {
            if args.len() < 3 {
                usage();
            }
            let pack_path = expand_tilde_path(require_positional(&args, 1));
            let query = require_positional(&args, 2).to_string();
            let mut top_k = 32usize;
            let mut top_k_explicit = false;
            let mut budget = 500usize;
            let mut facet: Option<String> = None;
            let mut tomb: Option<String> = None;
            let mut dedup = false;
            let mut multihop = false;
            let mut reason = false;
            let mut profile: Option<String> = None;
            let mut show_pack = false;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--top-k" => {
                        top_k = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        top_k_explicit = true;
                        i += 2;
                    }
                    "--budget" => {
                        budget = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--facet" => {
                        facet = Some(require_flag_value(&args, i).to_string());
                        i += 2;
                    }
                    "--tombstone" => {
                        tomb = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--dedup" => {
                        dedup = true;
                        i += 1;
                    }
                    "--multihop" => {
                        multihop = true;
                        i += 1;
                    }
                    "--reason" => {
                        reason = true;
                        i += 1;
                    }
                    "--profile" => {
                        profile = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--show-pack" => {
                        show_pack = true;
                        i += 1;
                    }
                    _ => usage(),
                }
            }
            if profile.is_some() {
                let ignored = ignored_profile_flags("query-pack", top_k_explicit, dedup, multihop, false);
                if !ignored.is_empty() {
                    eprintln!(
                        "warning: query-pack with --profile ignores: {}",
                        ignored.join(", ")
                    );
                }
            }
            let tok = resolve_cli_tokenizer();
            query_pack(
                &tok,
                &pack_path,
                &query,
                top_k,
                budget,
                facet.as_deref(),
                tomb.as_deref(),
                dedup,
                multihop,
                reason,
                profile.as_deref(),
                show_pack,
                tok.fallback_label(),
            );
        }
        "eval-smoke" => {
            if args.len() < 3 {
                usage();
            }
            let pack_path = expand_tilde_path(require_positional(&args, 1));
            let cases_path = expand_tilde_path(require_positional(&args, 2));
            let mut peer_mounts: Vec<String> = Vec::new();
            let mut budget_tokens: usize = 256;
            let mut top_k: usize = 24;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--mount" => {
                        peer_mounts.push(require_flag_value(&args, i).to_string());
                        i += 2;
                    }
                    "--budget" => {
                        budget_tokens = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--top-k" => {
                        top_k = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    _ => usage(),
                }
            }
            let tok = resolve_cli_tokenizer();
            eval_smoke_pack(
                &tok,
                &pack_path,
                &cases_path,
                &peer_mounts,
                budget_tokens,
                top_k,
            );
        }
        "serve" => {
            if args.len() < 2 {
                usage();
            }
            let pack_path = expand_tilde_path(require_positional(&args, 1));
            let mut tomb: Option<String> = None;
            let mut wal: Option<String> = None;
            let mut auto_compact: Option<usize> = None;
            let mut mem_repo: Option<String> = None;
            let mut peer_mounts: Vec<String> = Vec::new();
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--tombstone" => {
                        tomb = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--wal" => {
                        wal = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--auto-compact" => {
                        auto_compact = Some(
                            require_flag_value(&args, i)
                                .parse()
                                .unwrap_or_else(|_| usage()),
                        );
                        i += 2;
                    }
                    "--mem-repo" => {
                        mem_repo = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--mount" => {
                        peer_mounts.push(require_flag_value(&args, i).to_string());
                        i += 2;
                    }
                    "--no-phonetic" => {
                        babelea::reasoning::set_runtime_phonetic_disabled(true);
                        i += 1;
                    }
                    "--phonetic-weight" => {
                        let w: f64 = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        babelea::reasoning::set_runtime_phonetic_weight(w);
                        i += 2;
                    }
                    "--stigmergy-max-waves" => {
                        let n: usize = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        babelea::reasoning::set_runtime_stigmergy_max_waves_cap(n);
                        i += 2;
                    }
                    "--uketori-workspace" => {
                        let ws = expand_tilde_path(require_flag_value(&args, i));
                        babelea::serve::uketori_rpc::set_process_workspace_root(&ws);
                        i += 2;
                    }
                    _ => usage(),
                }
            }
            let tok = resolve_cli_tokenizer();
            serve_pack(
                &tok,
                &pack_path,
                tomb.as_deref(),
                wal.as_deref(),
                auto_compact,
                mem_repo.as_deref(),
                &peer_mounts,
            );
        }
        "pipe" => {
            if args.len() < 2 {
                usage();
            }
            let pack_path = expand_tilde_path(require_positional(&args, 1));
            let mut budget = 500usize;
            let mut top_k = 32usize;
            let mut bsrc: Option<String> = None;
            let mut gate = false;
            let mut dedup = false;
            let mut multihop = false;
            let mut reason = false;
            let mut emit_slots = false;
            let mut profile: Option<String> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--budget" => {
                        budget = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--top-k" => {
                        top_k = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--bsrc" => {
                        bsrc = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--gate" => {
                        gate = true;
                        i += 1;
                    }
                    "--dedup" => {
                        dedup = true;
                        i += 1;
                    }
                    "--multihop" => {
                        multihop = true;
                        i += 1;
                    }
                    "--reason" => {
                        reason = true;
                        i += 1;
                    }
                    "--emit-slots" => {
                        emit_slots = true;
                        i += 1;
                    }
                    "--profile" => {
                        profile = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    _ => usage(),
                }
            }
            if profile.is_some() {
                let ignored = ignored_profile_flags("pipe", false, dedup, multihop, false);
                if !ignored.is_empty() {
                    eprintln!(
                        "warning: pipe with --profile ignores: {}",
                        ignored.join(", ")
                    );
                }
            }
            let tok = resolve_cli_tokenizer();
            pipe_pack(
                &tok,
                &pack_path,
                budget,
                top_k,
                bsrc.as_deref(),
                gate,
                dedup,
                multihop,
                reason,
                emit_slots,
                profile.as_deref(),
            );
        }
        "sync" => {
            if args.len() < 3 {
                usage();
            }
            let dir_path = expand_tilde_path(require_positional(&args, 1));
            let pack_path = expand_tilde_path(require_positional(&args, 2));
            let mut manifest = format!("{pack_path}.bsync");
            let mut trust_tier = babelea::ingest::biba_manifest::TrustTier::L2Verified;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--manifest" => {
                        manifest = expand_tilde_path(require_flag_value(&args, i));
                        i += 2;
                    }
                    "--trust-tier" => {
                        let raw = require_flag_value(&args, i);
                        trust_tier = babelea::ingest::biba_manifest::TrustTier::parse_str(raw)
                            .unwrap_or_else(|| {
                                eprintln!(
                                    "error: invalid --trust-tier '{raw}' (expected L0Untrusted | L1Corroborated | L2Verified | L3Sovereign)"
                                );
                                usage();
                            });
                        i += 2;
                    }
                    _ => usage(),
                }
            }
            let tok = resolve_cli_tokenizer();
            sync_dir(&tok, &dir_path, &pack_path, &manifest, trust_tier);
        }
        "tune" => {
            if args.len() < 4 {
                usage();
            }
            let pack_path = expand_tilde_path(require_positional(&args, 1));
            let mut queries_path: Option<String> = None;
            let mut budget = 500usize;
            let mut rounds = 3usize;
            let mut out_path: Option<String> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--queries" | "--qa" => {
                        queries_path = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--budget" => {
                        budget = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--rounds" => {
                        rounds = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "-o" | "--out" => {
                        out_path = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    _ => usage(),
                }
            }
            let Some(qp) = queries_path else {
                usage();
            };
            let tok = resolve_cli_tokenizer();
            run_tune_cmd(&tok, &pack_path, &qp, budget, rounds, out_path.as_deref());
        }
        "bench" => {
            let mut pack_paths: Vec<String> = Vec::new();
            let mut synthetic_facts: Option<usize> = None;
            let mut queries_path: Option<String> = None;
            let mut iters = 200usize;
            let mut budget = 500usize;
            let mut top_k = 32usize;
            let mut profile: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--synthetic" => {
                        synthetic_facts = Some(
                            require_flag_value(&args, i)
                                .parse()
                                .unwrap_or_else(|_| usage()),
                        );
                        i += 2;
                    }
                    "--queries" => {
                        queries_path = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--iters" => {
                        iters = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--budget" => {
                        budget = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--top-k" => {
                        top_k = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--profile" => {
                        profile = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    arg if !arg.starts_with('-') => {
                        pack_paths.push(expand_tilde_path(arg));
                        i += 1;
                    }
                    _ => usage(),
                }
            }
            let tok = resolve_cli_tokenizer();
            run_bench_cmd(
                &tok,
                &pack_paths,
                synthetic_facts,
                queries_path.as_deref(),
                iters,
                budget,
                top_k,
                profile.as_deref(),
            );
        }
        "mem-ingest" => {
            if args.len() < 2 {
                usage();
            }
            let repo_dir = expand_tilde_path(require_positional(&args, 1));
            let mut raw_arg: Option<String> = None;
            let mut opts = IngestOptions {
                today_iso: canonical_iso_date(today()),
                ..IngestOptions::default()
            };
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--today" => {
                        opts.today_iso = require_flag_value(&args, i).to_string();
                        i += 2;
                    }
                    "--subject" => {
                        opts.subject_override = Some(require_flag_value(&args, i).to_string());
                        i += 2;
                    }
                    "--core" => {
                        opts.force_core = true;
                        i += 1;
                    }
                    "--pin" => {
                        opts.pin = true;
                        i += 1;
                    }
                    arg if !arg.starts_with('-') && raw_arg.is_none() => {
                        raw_arg = Some(arg.to_string());
                        i += 1;
                    }
                    _ => usage(),
                }
            }
            let raw_text = match raw_arg {
                Some(a) => {
                    let expanded = expand_tilde_path(&a);
                    if Path::new(&expanded).is_file() {
                        std::fs::read_to_string(&expanded).unwrap_or_else(|e| {
                            eprintln!("cannot read {expanded}: {e}");
                            std::process::exit(1);
                        })
                    } else {
                        a
                    }
                }
                None => {
                    use std::io::Read;
                    let mut buf = String::new();
                    std::io::stdin().read_to_string(&mut buf).unwrap_or_default();
                    buf
                }
            };
            let rep = ingest_raw_text_to_repo(Path::new(&repo_dir), &raw_text, &opts)
                .unwrap_or_else(|e| {
                    eprintln!("mem-ingest error: {e}");
                    std::process::exit(1);
                });
            println!(
                "mem-ingest complete: created={} updated={} superseded={} total_active={}",
                rep.created_ids.len(),
                rep.updated_ids.len(),
                rep.superseded_ids.len(),
                rep.total_active
            );
        }
        "mem-decay" => {
            if args.len() < 2 {
                usage();
            }
            let repo_dir = expand_tilde_path(require_positional(&args, 1));
            let mut today_iso = canonical_iso_date(today());
            let mut i = 2;
            while i < args.len() {
                if args[i] == "--today" {
                    today_iso = require_flag_value(&args, i).to_string();
                    i += 2;
                } else {
                    usage();
                }
            }
            let repo_p = Path::new(&repo_dir);
            let (updated, archived) =
                apply_deterministic_decay(repo_p, &today_iso).unwrap_or_else(|e| {
                    eprintln!("mem-decay error: {e}");
                    std::process::exit(1);
                });
            let active = refresh_repository_index_after_decay(repo_p, updated, archived)
                .unwrap_or_else(|e| {
                    eprintln!("mem-decay error: {e}");
                    std::process::exit(1);
                });
            println!(
                "mem-decay complete: updated={updated} archived={archived} total_active={active}"
            );
        }
        "mem-index" => {
            if args.len() != 2 {
                usage();
            }
            let repo_dir = expand_tilde_path(require_positional(&args, 1));
            let count = build_repository_index(Path::new(&repo_dir)).unwrap_or_else(|e| {
                eprintln!("mem-index error: {e}");
                std::process::exit(1);
            });
            println!("mem-index complete: active_entries={count}");
        }
        "diff" => {
            if args.len() < 3 {
                usage();
            }
            let old_path = expand_tilde_path(require_positional(&args, 1));
            let new_path = expand_tilde_path(require_positional(&args, 2));
            let mut as_json = false;
            let mut allow_disjoint = false;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    "--allow-disjoint-packs" => {
                        allow_disjoint = true;
                        i += 1;
                    }
                    _ => usage(),
                }
            }
            run_diff_cmd(&old_path, &new_path, as_json, allow_disjoint);
        }
        "merge" => {
            if args.len() < 6 {
                usage();
            }
            let base_path = expand_tilde_path(require_positional(&args, 1));
            let ours_path = expand_tilde_path(require_positional(&args, 2));
            let theirs_path = expand_tilde_path(require_positional(&args, 3));
            let mut out_path: Option<String> = None;
            let mut as_json = false;
            let mut allow_disjoint = false;
            let mut i = 4;
            while i < args.len() {
                match args[i].as_str() {
                    "-o" | "--out" => {
                        out_path = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    "--allow-disjoint-packs" => {
                        allow_disjoint = true;
                        i += 1;
                    }
                    _ => usage(),
                }
            }
            let Some(out_p) = out_path else {
                usage();
            };
            run_merge_cmd(
                &base_path,
                &ours_path,
                &theirs_path,
                &out_p,
                as_json,
                allow_disjoint,
            );
        }
        "what-if" => {
            if args.len() < 4 {
                usage();
            }
            let pack_path = expand_tilde_path(require_positional(&args, 1));
            let mut change_raw: Option<String> = None;
            let mut budget = WhatIfConfig::default().budget_tokens;
            let mut as_json = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--change" => {
                        let Some(val) = args.get(i + 1) else {
                            usage();
                        };
                        if val.is_empty() {
                            usage();
                        }
                        change_raw = Some(val.clone());
                        i += 2;
                    }
                    "--budget" => {
                        budget = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    _ => usage(),
                }
            }
            let Some(ch) = change_raw else {
                usage();
            };
            run_what_if_cmd(&pack_path, &ch, budget, as_json);
        }
        "verify-proof" => {
            if args.len() < 4 {
                usage();
            }
            let proof_path = expand_tilde_path(require_positional(&args, 1));
            let mut bsrc_path: Option<String> = None;
            let mut bpack_path: Option<String> = None;
            let mut tomb_path: Option<String> = None;
            let mut expected_commitment_digest: Option<[u8; 32]> = None;
            let mut expected_merkle_root: Option<[u8; 32]> = None;
            let mut expected_manifest_gen: Option<u64> = None;
            let mut required_as_of_day: Option<i32> = None;
            let mut full_source_audit = true;
            let mut as_json = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--bsrc" => {
                        bsrc_path = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--bpack" => {
                        bpack_path = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--tombstone" => {
                        tomb_path = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--expected-commitment" => {
                        let raw = require_flag_value(&args, i);
                        expected_commitment_digest = Some(
                            parse_hex_32(raw, "--expected-commitment").unwrap_or_else(|e| {
                                eprintln!("verify-proof error: {e}");
                                std::process::exit(2);
                            }),
                        );
                        i += 2;
                    }
                    "--expected-merkle-root" => {
                        let raw = require_flag_value(&args, i);
                        expected_merkle_root = Some(
                            parse_hex_32(raw, "--expected-merkle-root").unwrap_or_else(|e| {
                                eprintln!("verify-proof error: {e}");
                                std::process::exit(2);
                            }),
                        );
                        i += 2;
                    }
                    "--expected-manifest-gen" => {
                        let raw = require_flag_value(&args, i);
                        expected_manifest_gen = Some(raw.parse::<u64>().unwrap_or_else(|_| {
                            eprintln!("verify-proof error: invalid --expected-manifest-gen: {raw}");
                            std::process::exit(2);
                        }));
                        i += 2;
                    }
                    "--as-of-day" => {
                        let Some(raw) = args.get(i + 1) else {
                            usage();
                        };
                        required_as_of_day = Some(raw.parse::<i32>().unwrap_or_else(|_| {
                            eprintln!("verify-proof error: invalid --as-of-day: {raw}");
                            std::process::exit(2);
                        }));
                        i += 2;
                    }
                    "--no-full-source-audit" => {
                        full_source_audit = false;
                        i += 1;
                    }
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    _ => usage(),
                }
            }
            let Some(bsrc_p) = bsrc_path else {
                usage();
            };
            if tomb_path.is_some() && bpack_path.is_none() {
                eprintln!("verify-proof error: --tombstone requires --bpack <file.bpack>");
                std::process::exit(2);
            }
            let opts = VerifyProofCliOpts {
                bpack_path: bpack_path.as_deref(),
                tomb_path: tomb_path.as_deref(),
                expected_commitment_digest,
                expected_merkle_root,
                expected_manifest_gen,
                required_as_of_day,
                full_source_audit,
                as_json,
            };
            run_verify_proof_cmd(&proof_path, &bsrc_p, &opts);
        }
        "sigma-bench" => {
            let mut seed = DEFAULT_SIGMA_BENCH_SEED;
            let mut as_json = false;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--seed" => {
                        seed = parse_seed_u64(require_flag_value(&args, i))
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    _ => usage(),
                }
            }
            run_sigma_bench_cmd(seed, as_json);
        }
        "web-search" | "web-sync" => {
            use babelea::web::{
                current_epoch_secs, search_with_provider, sync_with_provider,
                web_search_result_to_json, RustXngClient, RustXngSearchRequest, WebCacheConfig,
                WebCachePacker, WebSearchProvider, DEFAULT_RUSTXNG_BASE_URL,
                DEFAULT_WEB_BUDGET_TOKENS, DEFAULT_WEB_CACHE_TTL_SECS,
            };

            let force_sync = args[0] == "web-sync";
            if args.len() < 2 {
                usage();
            }
            let query = require_positional(&args, 1).to_string();
            let mut rustxng_url = DEFAULT_RUSTXNG_BASE_URL.to_string();
            let mut budget = DEFAULT_WEB_BUDGET_TOKENS;
            let mut include_domains: Vec<String> = Vec::new();
            let mut max_results: Option<usize> = None;
            let mut ttl_secs = DEFAULT_WEB_CACHE_TTL_SECS;
            let mut cache_dir: Option<String> = None;
            let mut json_output = false;

            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--rustxng" => {
                        rustxng_url = require_flag_value(&args, i).to_string();
                        i += 2;
                    }
                    "--budget" => {
                        budget = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--include-domains" => {
                        let raw = require_flag_value(&args, i);
                        for d in raw.split(',') {
                            let dt = d.trim();
                            if !dt.is_empty() {
                                include_domains.push(dt.to_string());
                            }
                        }
                        i += 2;
                    }
                    "--max-results" => {
                        max_results = Some(
                            require_flag_value(&args, i)
                                .parse()
                                .unwrap_or_else(|_| usage()),
                        );
                        i += 2;
                    }
                    "--ttl" => {
                        ttl_secs = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--cache-dir" => {
                        cache_dir = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--json" => {
                        json_output = true;
                        i += 1;
                    }
                    _ => usage(),
                }
            }

            let client = RustXngClient::new(rustxng_url).unwrap_or_else(|e| {
                eprintln!("web-search client error: {e}");
                std::process::exit(1);
            });
            let mut cfg = WebCacheConfig {
                ttl_secs,
                budget_tokens: budget,
                ..WebCacheConfig::default()
            };
            if let Some(dir) = cache_dir {
                cfg.cache_dir = std::path::PathBuf::from(dir);
            }
            let packer = WebCachePacker::new(cfg);
            let req = RustXngSearchRequest {
                query,
                max_results,
                include_domains,
                ..RustXngSearchRequest::default()
            };
            let now = current_epoch_secs();
            let run_exec = |res: Result<babelea::web::WebSearchPackedResult, babelea::web::WebCacheError>| {
                let packed = res.unwrap_or_else(|e| {
                    eprintln!("web-search error: {e}");
                    std::process::exit(1);
                });
                if json_output {
                    println!(
                        "{}",
                        web_search_result_to_json(&packed, client.provider_name()).to_json_string()
                    );
                } else {
                    println!(
                        "babelea {} [provider={} cache_hit={} tokens={}/{} l1={} quarantined={} unresponsive={}]",
                        if force_sync { "web-sync" } else { "web-search" },
                        client.provider_name(),
                        packed.cache_hit,
                        packed.used_tokens,
                        packed.budget_tokens,
                        packed.promoted_l1_count,
                        packed.quarantined_injection_count,
                        packed.unresponsive_engines.len(),
                    );
                    if !packed.packed_text.is_empty() {
                        println!("{}", packed.packed_text);
                    }
                }
            };

            match O200kTokenizer::try_new() {
                Some(tok) => {
                    let res = if force_sync {
                        sync_with_provider(&packer, &client, &req, &tok, now)
                    } else {
                        search_with_provider(&packer, &client, &req, &tok, now)
                    };
                    run_exec(res);
                }
                None => {
                    let res = if force_sync {
                        sync_with_provider(&packer, &client, &req, &NaiveTokenizer, now)
                    } else {
                        search_with_provider(&packer, &client, &req, &NaiveTokenizer, now)
                    };
                    run_exec(res);
                }
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        "ingest-media" => {
            let tok = resolve_cli_tokenizer();
            match babelea::cli_media::exec_ingest_media_cli(&tok, &args[1..]) {
                Ok(out) => println!("{out}"),
                Err(err) => {
                    eprintln!("ingest-media error: {err}");
                    std::process::exit(err.exit_code());
                }
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        "query-media" => {
            let tok = resolve_cli_tokenizer();
            match babelea::cli_media::exec_query_media_cli_with_tokenizer(&args[1..], &tok) {
                Ok(out) => println!("{out}"),
                Err(err) => {
                    eprintln!("query-media error: {err}");
                    std::process::exit(err.exit_code());
                }
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        "compact-dag" => {
            run_compact_dag_cmd(&args[1..]);
        }
        #[cfg(not(target_arch = "wasm32"))]
        "expand-node" => {
            run_expand_node_cmd(&args[1..]);
        }
        #[cfg(not(target_arch = "wasm32"))]
        "draft-bench" => {
            run_draft_bench_cmd(&args[1..]);
        }
        #[cfg(not(target_arch = "wasm32"))]
        "uketori" => {
            std::process::exit(babelea::cli_uketori::run_uketori_cli(&args[1..]));
        }
        "run" => {
            if args.len() < 3 {
                usage();
            }
            let path = expand_tilde_path(require_positional(&args, 1));
            let query = require_positional(&args, 2).to_string();
            let mut budget = 500usize;
            let mut show_pack = false;
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--budget" {
                    budget = require_flag_value(&args, i)
                        .parse()
                        .unwrap_or_else(|_| usage());
                    i += 2;
                } else if args[i] == "--show-pack" {
                    show_pack = true;
                    i += 1;
                } else {
                    usage();
                }
            }
            let tok = resolve_cli_tokenizer();
            run(&tok, &path, &query, budget, show_pack, tok.fallback_label());
        }
        _ => usage(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipe_jsonl_record_includes_query_and_optional_slots() {
        let rec = format_pipe_jsonl_record(
            "q1",
            "Where is the umbrella?",
            "Blue umbrella in stand.",
            6,
            1,
            false,
            "grounded",
            0.75,
            42,
            Some(&["Blue umbrella in stand.".to_string()]),
            None,
        );
        let parsed = parse_json(&rec).unwrap();
        assert_eq!(parsed.get("id").and_then(|v| v.as_str()), Some("q1"));
        assert_eq!(
            parsed.get("query").and_then(|v| v.as_str()),
            Some("Where is the umbrella?")
        );
        assert_eq!(
            parsed.get("pack").and_then(|v| v.as_str()),
            Some("Blue umbrella in stand.")
        );
        assert!(parsed.get("slots").is_some());
    }

    #[test]
    fn pipe_jsonl_record_clears_synthesized_on_passthrough() {
        let r = PackReasoningResult {
            abstain: false,
            abstain_reason: None,
            cross_script_phonetic_hits: 0,
            multihop_chains: Vec::new(),
            symbolic_candidates: Vec::new(),
            coordinated_pair: None,
            best_synthesis: Some("leaked synthesis".to_string()),
        };
        let rec = format_pipe_jsonl_record(
            "q2",
            "unmatched",
            "",
            0,
            0,
            true,
            "insufficient",
            0.0,
            10,
            None,
            Some(&r),
        );
        let parsed = parse_json(&rec).unwrap();
        assert_eq!(parsed.get("passthrough").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(parsed.get("abstain").and_then(|v| v.as_bool()), Some(false));
        assert_eq!(parsed.get("synthesized"), Some(&babelea::serve::JsonVal::Null));
    }

    #[test]
    fn validate_positional_arg_rejects_flags_and_empty() {
        assert_eq!(validate_positional_arg("pack.bpack").unwrap(), "pack.bpack");
        assert!(validate_positional_arg("").is_err());
        assert!(validate_positional_arg("-").is_err());
        assert!(validate_positional_arg("--budget").is_err());
    }

    #[test]
    fn hook_mismatched_flags_detects_cross_subcommand_flags() {
        assert_eq!(
            hook_mismatched_flags("prefetch", true, true, true, true),
            vec!["--pack", "--auto-compact"]
        );
        assert_eq!(
            hook_mismatched_flags("ingest", true, true, true, true),
            vec!["--mount", "--budget"]
        );
        assert!(hook_mismatched_flags("prefetch", true, true, false, false).is_empty());
        assert!(hook_mismatched_flags("ingest", false, false, true, true).is_empty());
    }

    #[test]
    fn ignored_profile_flags_reports_overridden_options() {
        assert_eq!(
            ignored_profile_flags("query-pack", true, true, true, false),
            vec!["--top-k", "--dedup", "--multihop"]
        );
        assert_eq!(
            ignored_profile_flags("pipe", true, true, true, false),
            vec!["--dedup", "--multihop"]
        );
        assert_eq!(
            ignored_profile_flags("bench", false, false, false, true),
            vec!["--profile"]
        );
        assert!(ignored_profile_flags("bench", false, false, false, false).is_empty());
    }


    fn temp_test_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue76_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn hook_ingest_persists_facts_and_turns_without_wal() {
        let tok = O200kTokenizer::new();
        let dir = temp_test_dir("hook_no_wal");
        let pack_p = dir.join("mem.bpack");
        let pack_str = pack_p.to_str().unwrap();

        run_hook_ingest_inner(
            &tok,
            pack_str,
            Some("Alice works at Acme Corp in Osaka."),
            None,
            None,
            None,
            Some("sess-1"),
            "agent",
            Some(100), // not reached; must still persist when --wal is omitted
            babelea::ingest::biba_manifest::TrustTier::L2Verified,
        )
        .expect("hook ingest without --wal should succeed");

        let reopened =
            OverlayEngine::open_with_wal(&pack_p, None, None, &tok).unwrap();
        let (hits, _) = reopened.search(&tok, "Alice Acme Osaka", &[], None, 8);
        assert!(
            !hits.is_empty(),
            "fact ingested without --wal must be persisted in .bpack"
        );
        assert!(
            reopened.total_memory_turns() >= 1,
            "memory turn ingested without --wal must be persisted in .bmem"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hook_ingest_surfaces_write_errors() {
        let tok = O200kTokenizer::new();
        let dir = temp_test_dir("hook_err");
        let pack_p = dir.join("mem.bpack");
        let pack_str = pack_p.to_str().unwrap();
        // Passing a directory path as --wal causes WAL append to fail with IsADirectory.
        let bad_wal = dir.join("wal_is_dir");
        std::fs::create_dir_all(&bad_wal).unwrap();

        let res = run_hook_ingest_inner(
            &tok,
            pack_str,
            Some("Bob manages the Kyoto datacenter."),
            None,
            Some(bad_wal.to_str().unwrap()),
            None,
            Some("sess-err"),
            "agent",
            None,
            babelea::ingest::biba_manifest::TrustTier::L0Staging,
        );
        assert!(
            res.is_err(),
            "hook ingest must surface WAL write errors instead of ignoring them"
        );

        // Passing a regular file as --mem-repo must also return Err.
        let bad_repo = dir.join("not_a_dir");
        std::fs::write(&bad_repo, "file").unwrap();
        let res_repo = run_hook_ingest_inner(
            &tok,
            pack_str,
            Some("Bob manages the Kyoto datacenter."),
            None,
            None,
            Some(bad_repo.to_str().unwrap()),
            Some("sess-err2"),
            "agent",
            None,
            babelea::ingest::biba_manifest::TrustTier::L0Staging,
        );
        assert!(
            res_repo.is_err(),
            "hook ingest must surface mem-repo errors instead of ignoring them"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sync_dir_preserves_aliases_and_title_on_incremental_update() {
        let tok = O200kTokenizer::new();
        let dir = temp_test_dir("sync_meta");
        let src_dir = dir.join("repo");
        std::fs::create_dir_all(src_dir.join("src")).unwrap();
        let file_p = src_dir.join("src/alpha.rs");
        std::fs::write(
            &file_p,
            "pub fn compute_total_price(x: usize) -> usize { x + 1 }
",
        )
        .unwrap();

        let pack_p = dir.join("repo.bpack");
        let manifest_p = dir.join("repo.bsync");

        sync_dir_inner(&tok, src_dir.to_str().unwrap(), pack_p.to_str().unwrap(), manifest_p.to_str().unwrap(), babelea::ingest::biba_manifest::TrustTier::L2Verified)
        .expect("initial sync should succeed");

        // Modify src/alpha.rs to trigger incremental refresh_file_raw_facts path.
        std::fs::write(
            &file_p,
            "pub fn compute_total_price(x: usize) -> usize { x + 1 }
             pub fn render_invoice_summary(y: usize) -> usize { compute_total_price(y) }
",
        )
        .unwrap();

        sync_dir_inner(&tok, src_dir.to_str().unwrap(), pack_p.to_str().unwrap(), manifest_p.to_str().unwrap(), babelea::ingest::biba_manifest::TrustTier::L2Verified)
        .expect("incremental sync should succeed");

        let bp = Bpack::open(&pack_p).unwrap();
        assert!(bp.num_facts() > 0);
        let mut saw_title = false;
        for d in 0..bp.num_facts() {
            if bp.fact_title(d).map(|t| t.replace('\\', "/")).as_deref() == Some("src/alpha.rs") {
                saw_title = true;
            }
        }
        assert!(
            saw_title,
            "incremental sync must preserve fact title for src/alpha.rs"
        );

        // Search using spaced alias tokens generated by atomize_rust ("render invoice summary")
        // which do not appear verbatim in the snake_case statement.
        let reopened =
            OverlayEngine::open_with_wal(&pack_p, None, None, &tok).unwrap();
        let (hits, _) = reopened.search(&tok, "render invoice summary", &[], None, 8);
        assert!(
            hits.iter()
                .any(|h| reopened.hit_text(&tok, h).contains("render_invoice_summary")),
            "incremental sync must preserve aliases so spaced alias queries match"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sync_batch_handles_add_modify_delete_and_preserves_unchanged_sources() {
        let tok = O200kTokenizer::new();
        let dir = temp_test_dir("sync_batch");
        let root = dir.join("repo");
        std::fs::create_dir_all(&root).unwrap();
        let pack = dir.join("repo.bpack");
        let manifest = dir.join("repo.bsync");
        let sync = || {
            sync_dir_inner(
                &tok,
                root.to_str().unwrap(),
                pack.to_str().unwrap(),
                manifest.to_str().unwrap(),
                babelea::ingest::biba_manifest::TrustTier::L2Verified,
            )
            .unwrap()
        };
        for name in ["north", "east", "west", "south", "center"] {
            std::fs::write(
                root.join(format!("{name}.txt")),
                format!("{name} original."),
            )
            .unwrap();
        }
        assert_eq!(sync(), (5, 0, 0, 5));
        std::fs::remove_file(root.join("north.txt")).unwrap();
        for name in ["east", "west", "island"] {
            std::fs::write(
                root.join(format!("{name}.txt")),
                format!("{name} replacement."),
            )
            .unwrap();
        }
        assert_eq!(sync(), (1, 2, 1, 5));
        assert_eq!(sync(), (0, 0, 0, 5));
        {
            let bp = Bpack::open(&pack).unwrap();
            assert_eq!(bp.num_facts(), 5);
            for d in 0..bp.num_facts() {
                let title = bp.fact_title(d).unwrap();
                let text = std::fs::read_to_string(root.join(title)).unwrap();
                assert_eq!(tok.decode(&bp.fact_tokens(d)), text);
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn sync_dir_fails_on_unreadable_file_without_updating_manifest() {
        let tok = O200kTokenizer::new();
        let dir = temp_test_dir("sync_err");
        let src_dir = dir.join("repo");
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::write(src_dir.join("ok.txt"), "Osaka is in Kansai.
").unwrap();

        let pack_p = dir.join("repo.bpack");
        let manifest_p = dir.join("repo.bsync");

        sync_dir_inner(&tok, src_dir.to_str().unwrap(), pack_p.to_str().unwrap(), manifest_p.to_str().unwrap(), babelea::ingest::biba_manifest::TrustTier::L2Verified)
        .expect("initial sync should succeed");
        let manifest_before = std::fs::read_to_string(&manifest_p).unwrap();

        // Add an invalid UTF-8 .txt file so fs::read in diff_directory succeeds
        // but fs::read_to_string in sync_dir_inner fails.
        std::fs::write(src_dir.join("bad.txt"), [0xffu8, 0xfe, 0xfd]).unwrap();

        let res = sync_dir_inner(&tok, src_dir.to_str().unwrap(), pack_p.to_str().unwrap(), manifest_p.to_str().unwrap(), babelea::ingest::biba_manifest::TrustTier::L2Verified);
        assert!(
            res.is_err(),
            "sync must return an error when a file cannot be read as UTF-8"
        );
        let manifest_after = std::fs::read_to_string(&manifest_p).unwrap();
        assert_eq!(
            manifest_before, manifest_after,
            "manifest must not be updated when sync fails"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
