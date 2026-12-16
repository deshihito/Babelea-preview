//! Integration tests for Babelea v0.4.0 Phase 10:
//! - Issue #76: Zero-dependency default build (`tiktoken` optional feature) & `.bvocab` loader
//! - Issue #77: Default `.bvocab` CLI/library wiring & zero-dep end-to-end verification

use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;

use babelea::atomize::SentenceAtomizer;
use babelea::bpack::{compile_to_bytes, Bpack, BuildOptions};
use babelea::index::Index;
use babelea::ingest::ingest;
use babelea::store::Store;
use babelea::tokenizer::bvocab::{BvocabCodec, PreTokenizerMode};
use babelea::tokenizer::{
    standard_bvocab_search_paths, BvocabTokenizer, DefaultTokenizer, Tokenizer, BVOCAB_ENV_VAR,
    DEFAULT_O200K_BVOCAB_FILENAME, O200K_DELIMITER,
};

static ENV_LOCK: Mutex<()> = Mutex::new(());

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "babelea_v040_phase10_{}_{}",
        tag,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn build_mini_bvocab_codec(id: &str) -> BvocabCodec {
    let mut entries: Vec<(Vec<u8>, u32)> = (0u32..=255u32)
        .map(|b| (vec![b as u8], b))
        .collect();
    entries.push((b"Babelea".to_vec(), 256));
    entries.push((b" zerodep".to_vec(), 257));
    entries.push((b" phase".to_vec(), 258));
    entries.push((" 日本語".as_bytes().to_vec(), 259));
    BvocabCodec::from_rank_entries(&entries, O200K_DELIMITER)
        .with_id(id)
        .with_delimiter_text("<|endoftext|>")
        .with_pre_tokenizer(PreTokenizerMode::O200k)
}

#[test]
fn zero_dep_bvocab_file_loader_and_bpack_roundtrip() {
    let dir = temp_test_dir("bvocab_file");
    let vocab_path = dir.join("custom.bvocab");

    let codec = build_mini_bvocab_codec("phase10-mini:1");
    let raw = codec.to_bvocab_bytes();
    std::fs::write(&vocab_path, &raw).expect("write .bvocab");

    let tok = BvocabTokenizer::from_file(&vocab_path).expect("load .bvocab from file");
    assert_eq!(tok.id(), "phase10-mini:1");
    assert_eq!(tok.delimiter(), O200K_DELIMITER);

    let sample = "Babelea zerodep phase 日本語 <|endoftext|>";
    let ids = tok.encode_text(sample);
    assert!(ids.contains(&256));
    assert!(ids.contains(&257));
    assert!(ids.contains(&258));
    assert!(ids.contains(&259));
    assert!(!ids.contains(&O200K_DELIMITER));
    assert_eq!(tok.decode(&ids), sample);

    // Compile and verify a .bpack using the zero-dep BvocabTokenizer.
    let mut store = Store::new();
    let mut index = Index::new();
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "Babelea zero-dep phase10 stores facts deterministically.",
        "phase10",
        20_000,
    );
    let pack_bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let pack = Bpack::from_bytes(pack_bytes).expect("parse compiled .bpack");
    assert!(pack.verify_tokenizer(&tok));

    let def_tok =
        DefaultTokenizer::from_bvocab_path(&vocab_path).expect("load DefaultTokenizer from path");
    assert!(def_tok.is_bvocab());
    assert!(!def_tok.is_naive());
    assert!(pack.verify_tokenizer(&def_tok));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn env_var_discovery_and_graceful_default_fallback() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev = std::env::var_os(BVOCAB_ENV_VAR);

    let dir = temp_test_dir("env_discovery");
    let file_path = dir.join(DEFAULT_O200K_BVOCAB_FILENAME);
    let codec = build_mini_bvocab_codec("env-discovered:1");
    std::fs::write(&file_path, codec.to_bvocab_bytes()).expect("write o200k_base.bvocab");

    // 1. Direct file path via BABELEA_BVOCAB_PATH.
    std::env::set_var(BVOCAB_ENV_VAR, &file_path);
    let paths = standard_bvocab_search_paths(DEFAULT_O200K_BVOCAB_FILENAME);
    assert_eq!(paths.first(), Some(&file_path));
    let loaded = BvocabTokenizer::load_from_env()
        .expect("env load ok")
        .expect("some tokenizer");
    assert_eq!(loaded.id(), "env-discovered:1");

    let resolved = DefaultTokenizer::resolve();
    assert!(resolved.is_bvocab());
    assert_eq!(resolved.id(), "env-discovered:1");

    // 2. Directory path via BABELEA_BVOCAB_PATH resolves <dir>/o200k_base.bvocab.
    std::env::set_var(BVOCAB_ENV_VAR, &dir);
    let loaded_dir = BvocabTokenizer::load_from_env()
        .expect("env dir load ok")
        .expect("some tokenizer from dir");
    assert_eq!(loaded_dir.id(), "env-discovered:1");

    // 3. Unset env var -> clean fallback (NaiveTokenizer when no tiktoken feature & no file on disk).
    std::env::remove_var(BVOCAB_ENV_VAR);
    assert!(BvocabTokenizer::load_from_env().unwrap().is_none());
    #[cfg(not(feature = "tiktoken"))]
    {
        if BvocabTokenizer::discover_o200k().is_none() {
            let fallback = DefaultTokenizer::resolve();
            assert!(fallback.is_naive());
            assert_eq!(fallback.id(), "naive-fnv:0");
        }
    }

    // Restore previous env state.
    if let Some(v) = prev {
        std::env::set_var(BVOCAB_ENV_VAR, v);
    } else {
        std::env::remove_var(BVOCAB_ENV_VAR);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn standalone_cli_runs_end_to_end_with_and_without_bvocab_env() {
    let dir = temp_test_dir("cli_e2e");
    let bin = env!("CARGO_BIN_EXE_babelea");
    let pack_path = dir.join("zero_dep.bpack");
    let input_path = dir.join("facts.txt");
    std::fs::write(
        &input_path,
        "Babelea Phase 10 ships with zero external crates in the default build.\nThe primary cache port is 6379.\n",
    )
    .expect("write facts");

    // A) Standalone CLI without BABELEA_BVOCAB_PATH (zero-dep default path).
    let init_out = Command::new(bin)
        .env_remove(BVOCAB_ENV_VAR)
        .args(["init", pack_path.to_str().unwrap()])
        .output()
        .expect("run babelea init");
    assert!(
        init_out.status.success(),
        "babelea init failed: {}",
        String::from_utf8_lossy(&init_out.stderr)
    );

    let export_pack_path = dir.join("exported.bpack");
    let export_out = Command::new(bin)
        .env_remove(BVOCAB_ENV_VAR)
        .args([
            "export",
            input_path.to_str().unwrap(),
            export_pack_path.to_str().unwrap(),
        ])
        .output()
        .expect("run babelea export");
    assert!(
        export_out.status.success(),
        "babelea export failed: {}",
        String::from_utf8_lossy(&export_out.stderr)
    );

    let query_out = Command::new(bin)
        .env_remove(BVOCAB_ENV_VAR)
        .args([
            "query-pack",
            export_pack_path.to_str().unwrap(),
            "cache port",
            "--show-pack",
        ])
        .output()
        .expect("run babelea query-pack");
    assert!(
        query_out.status.success(),
        "babelea query-pack failed: {}",
        String::from_utf8_lossy(&query_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&query_out.stdout);
    assert!(
        stdout.contains("6379"),
        "expected query-pack output to contain 6379, got: {stdout}"
    );

    // B) Standalone CLI with explicit BABELEA_BVOCAB_PATH pointing to a .bvocab file.
    let vocab_path = dir.join("cli_custom.bvocab");
    std::fs::write(
        &vocab_path,
        build_mini_bvocab_codec("cli-bvocab:1").to_bvocab_bytes(),
    )
    .expect("write cli .bvocab");

    let bvocab_pack = dir.join("with_bvocab.bpack");
    let export_bv = Command::new(bin)
        .env(BVOCAB_ENV_VAR, &vocab_path)
        .args([
            "export",
            input_path.to_str().unwrap(),
            bvocab_pack.to_str().unwrap(),
        ])
        .output()
        .expect("run babelea export with BABELEA_BVOCAB_PATH");
    assert!(
        export_bv.status.success(),
        "babelea export with .bvocab failed: {}",
        String::from_utf8_lossy(&export_bv.stderr)
    );

    let query_bv = Command::new(bin)
        .env(BVOCAB_ENV_VAR, &vocab_path)
        .args([
            "query-pack",
            bvocab_pack.to_str().unwrap(),
            "Phase 10 zero external crates",
            "--show-pack",
        ])
        .output()
        .expect("run babelea query-pack with BABELEA_BVOCAB_PATH");
    assert!(
        query_bv.status.success(),
        "babelea query-pack with .bvocab failed: {}",
        String::from_utf8_lossy(&query_bv.stderr)
    );
    let stdout_bv = String::from_utf8_lossy(&query_bv.stdout);
    assert!(
        stdout_bv.contains("zero external crates"),
        "expected .bvocab query-pack output to decode fact text, got: {stdout_bv}"
    );

    // C) Malformed BABELEA_BVOCAB_PATH must fail closed with non-zero exit code.
    let bad_vocab = dir.join("corrupt.bvocab");
    std::fs::write(&bad_vocab, b"NOT_A_VALID_BVOCAB").expect("write corrupt .bvocab");
    let bad_out = Command::new(bin)
        .env(BVOCAB_ENV_VAR, &bad_vocab)
        .args(["init", dir.join("should_fail.bpack").to_str().unwrap()])
        .output()
        .expect("run babelea with corrupt .bvocab");
    assert!(
        !bad_out.status.success(),
        "CLI must fail closed on corrupt BABELEA_BVOCAB_PATH"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "tiktoken")]
#[test]
fn bvocab_file_exact_parity_with_tiktoken_o200k_and_cl100k() {
    use babelea::tokenizer::{O200kTokenizer, PluggableBpeTokenizer};

    let dir = temp_test_dir("tiktoken_parity");

    // 1. Export genuine o200k_base ranks to disk and reload via BvocabTokenizer::from_file.
    let o200k_bpe = tiktoken_rs::o200k_base().expect("o200k_base");
    let o200k_entries: Vec<(Vec<u8>, u32)> = o200k_bpe
        ._decode_native_and_split((0u32..199_998u32).collect())
        .enumerate()
        .map(|(r, bytes)| (bytes, r as u32))
        .collect();
    let o200k_codec = BvocabCodec::from_rank_entries(&o200k_entries, O200K_DELIMITER);
    let o200k_path = dir.join(DEFAULT_O200K_BVOCAB_FILENAME);
    std::fs::write(&o200k_path, o200k_codec.to_bvocab_bytes()).expect("write o200k_base.bvocab");

    let bv_o200k = BvocabTokenizer::from_file(&o200k_path).expect("reload o200k_base.bvocab");
    let ref_o200k = O200kTokenizer::new();
    assert_eq!(bv_o200k.id(), ref_o200k.id());
    assert_eq!(bv_o200k.delimiter(), ref_o200k.delimiter());

    // 2. Export genuine cl100k_base ranks to disk and reload via BvocabTokenizer::from_file.
    let cl_bpe = tiktoken_rs::cl100k_base().expect("cl100k_base");
    let cl_entries: Vec<(Vec<u8>, u32)> = cl_bpe
        ._decode_native_and_split((0u32..100_256u32).collect())
        .enumerate()
        .map(|(r, bytes)| (bytes, r as u32))
        .collect();
    let ref_cl = PluggableBpeTokenizer::cl100k_base().expect("cl100k ref");
    let cl_codec = BvocabCodec::from_rank_entries(&cl_entries, ref_cl.delimiter())
        .with_id("cl100k_base:bvocab-1")
        .with_pre_tokenizer(PreTokenizerMode::Cl100k);
    let cl_path = dir.join("cl100k_base.bvocab");
    std::fs::write(&cl_path, cl_codec.to_bvocab_bytes()).expect("write cl100k_base.bvocab");
    let bv_cl = BvocabTokenizer::from_file(&cl_path).expect("reload cl100k_base.bvocab");

    let samples = [
        "Babelea v0.4.0 Phase 10: zero-dependency core with exact BPE parity!",
        "本日は2026年12月16日です。外部依存クレート 0 で o200k_base と完全一致します。",
        "fn main() { let x = 1234567890u64; println!(\"hello <|endoftext|> 🚀\"); }\r\n",
        "Contractions: don't, I'll, we've, THEY'RE, it's, shouldn't've.",
    ];

    for sample in samples {
        let o_ref = ref_o200k.encode_text(sample);
        let o_bv = bv_o200k.encode_text(sample);
        assert_eq!(o_bv, o_ref, "o200k encode mismatch on {sample:?}");
        assert_eq!(bv_o200k.decode(&o_bv), ref_o200k.decode(&o_ref));

        let c_ref = ref_cl.encode_text(sample);
        let c_bv = bv_cl.encode_text(sample);
        assert_eq!(c_bv, c_ref, "cl100k encode mismatch on {sample:?}");
        assert_eq!(bv_cl.decode(&c_bv), ref_cl.decode(&c_ref));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_query_and_sync_fail_closed_on_tokenizer_mismatch_preserving_sidecars() {
    let dir = temp_test_dir("cli_tok_mismatch");
    let bin = env!("CARGO_BIN_EXE_babelea");
    let docs_dir = dir.join("docs");
    std::fs::create_dir_all(&docs_dir).expect("create docs dir");
    let note_path = docs_dir.join("ops.txt");
    std::fs::write(&note_path, "Primary cache uses Valkey on port 6379.\n").expect("write note");

    let pack_path = dir.join("project.bpack");
    let manifest_path = dir.join("project.manifest.tsv");
    let tomb_path = pack_path.with_extension("btomb");

    // 1. Initial sync with default tokenizer.
    let sync1 = Command::new(bin)
        .env_remove(BVOCAB_ENV_VAR)
        .args([
            "sync",
            docs_dir.to_str().unwrap(),
            pack_path.to_str().unwrap(),
            "--manifest",
            manifest_path.to_str().unwrap(),
        ])
        .output()
        .expect("initial sync");
    assert!(
        sync1.status.success(),
        "initial sync failed: {}",
        String::from_utf8_lossy(&sync1.stderr)
    );
    let pack_before = std::fs::read(&pack_path).expect("read pack before");
    let manifest_before = std::fs::read(&manifest_path).expect("read manifest before");
    let tomb_before = std::fs::read(&tomb_path).ok();

    // 2. Write a custom .bvocab with a distinct tokenizer id.
    let custom_vocab = dir.join("alt.bvocab");
    std::fs::write(
        &custom_vocab,
        build_mini_bvocab_codec("cli-mismatch-alt:1").to_bvocab_bytes(),
    )
    .expect("write alt .bvocab");

    // 3. query-pack with mismatched tokenizer must fail closed.
    let bad_q = Command::new(bin)
        .env(BVOCAB_ENV_VAR, &custom_vocab)
        .args(["query-pack", pack_path.to_str().unwrap(), "Valkey port"])
        .output()
        .expect("query-pack mismatch");
    assert!(
        !bad_q.status.success(),
        "query-pack must fail closed on tokenizer mismatch"
    );
    let bad_q_err = String::from_utf8_lossy(&bad_q.stderr);
    assert!(
        bad_q_err.contains("cli-mismatch-alt:1") && bad_q_err.contains(BVOCAB_ENV_VAR),
        "expected actionable mismatch error, got: {bad_q_err}"
    );

    // 4. Modify the source file and run incremental sync with mismatched tokenizer:
    //    must fail closed BEFORE mutating .bpack, .btomb, or manifest!
    std::fs::write(&note_path, "Primary cache uses Redis on port 6380.\n").expect("update note");
    let bad_sync = Command::new(bin)
        .env(BVOCAB_ENV_VAR, &custom_vocab)
        .args([
            "sync",
            docs_dir.to_str().unwrap(),
            pack_path.to_str().unwrap(),
            "--manifest",
            manifest_path.to_str().unwrap(),
        ])
        .output()
        .expect("sync mismatch");
    assert!(
        !bad_sync.status.success(),
        "sync must fail closed on tokenizer mismatch"
    );
    assert_eq!(
        std::fs::read(&pack_path).expect("read pack after"),
        pack_before,
        ".bpack must not be modified on mismatch"
    );
    assert_eq!(
        std::fs::read(&manifest_path).expect("read manifest after"),
        manifest_before,
        "manifest must not be modified on mismatch"
    );
    assert_eq!(
        std::fs::read(&tomb_path).ok(),
        tomb_before,
        ".btomb must not be created or modified on mismatch"
    );

    // 5. Querying with the original tokenizer still returns the original fact intact.
    let ok_q = Command::new(bin)
        .env_remove(BVOCAB_ENV_VAR)
        .args([
            "query-pack",
            pack_path.to_str().unwrap(),
            "Valkey port",
            "--show-pack",
        ])
        .output()
        .expect("query-pack original");
    assert!(
        ok_q.status.success(),
        "original query-pack failed: {}",
        String::from_utf8_lossy(&ok_q.stderr)
    );
    assert!(
        String::from_utf8_lossy(&ok_q.stdout).contains("6379"),
        "original fact must remain searchable after rejected mismatch sync"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_ignores_untrusted_cwd_bvocab_file() {
    let dir = temp_test_dir("cli_cwd_hijack");
    let bin = env!("CARGO_BIN_EXE_babelea");

    // Place a decoy o200k_base.bvocab in the working directory and ./.babelea/.
    let decoy_id = "untrusted-cwd-decoy:1";
    let decoy_bytes = build_mini_bvocab_codec(decoy_id).to_bvocab_bytes();
    std::fs::write(dir.join(DEFAULT_O200K_BVOCAB_FILENAME), &decoy_bytes).unwrap();
    let dot_dir = dir.join(".babelea");
    std::fs::create_dir_all(&dot_dir).unwrap();
    std::fs::write(dot_dir.join(DEFAULT_O200K_BVOCAB_FILENAME), &decoy_bytes).unwrap();

    let input_path = dir.join("note.txt");
    std::fs::write(&input_path, "Global memory stays isolated from CWD files.\n").unwrap();
    let pack_path = dir.join("out.bpack");

    let out = Command::new(bin)
        .current_dir(&dir)
        .env_remove(BVOCAB_ENV_VAR)
        .args([
            "export",
            input_path.to_str().unwrap(),
            pack_path.to_str().unwrap(),
        ])
        .output()
        .expect("run export in untrusted CWD");
    assert!(
        out.status.success(),
        "export failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let pack = Bpack::open(&pack_path).expect("open exported pack");
    assert_ne!(
        pack.header().tokenizer_hash,
        babelea::fact::fnv1a(decoy_id.as_bytes()),
        "CLI must not auto-load untrusted .bvocab from current working directory"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_run_matches_hangul_and_cyrillic_without_bvocab() {
    let dir = temp_test_dir("cli_multilingual_fallback");
    let bin = env!("CARGO_BIN_EXE_babelea");
    let notes_path = dir.join("notes.txt");
    let mut corpus = String::new();
    for i in 0..20 {
        corpus.push_str(&format!(
            "Background entry {i} records generic archival metadata {i}.\n"
        ));
    }
    corpus.push_str("서울은 대한민국의 수도입니다.\n");
    corpus.push_str("Москва является столицей России.\n");
    std::fs::write(&notes_path, &corpus).expect("write multilingual notes");

    let ko_out = Command::new(bin)
        .env_remove(BVOCAB_ENV_VAR)
        .args([
            "run",
            notes_path.to_str().unwrap(),
            "대한민국의 수도",
            "--show-pack",
        ])
        .output()
        .expect("run Hangul query");
    assert!(
        ko_out.status.success(),
        "Hangul run failed: {}",
        String::from_utf8_lossy(&ko_out.stderr)
    );
    let ko_stdout = String::from_utf8_lossy(&ko_out.stdout);
    assert!(
        ko_stdout.contains("서울은 대한민국의 수도입니다"),
        "expected Hangul fact in pack, got: {ko_stdout}"
    );

    let ru_out = Command::new(bin)
        .env_remove(BVOCAB_ENV_VAR)
        .args([
            "run",
            notes_path.to_str().unwrap(),
            "столицей России",
            "--show-pack",
        ])
        .output()
        .expect("run Cyrillic query");
    assert!(
        ru_out.status.success(),
        "Cyrillic run failed: {}",
        String::from_utf8_lossy(&ru_out.stderr)
    );
    let ru_stdout = String::from_utf8_lossy(&ru_out.stdout);
    assert!(
        ru_stdout.contains("Москва является столицей России"),
        "expected Cyrillic fact in pack, got: {ru_stdout}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
