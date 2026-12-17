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

// ============================================================================
// Issue #78: Deterministic arbitrary-bytes / malformed-header / integer-overflow
// panic-freedom fuzz tests for .bvocab, .bproof, TAG_SPAN_SCOPE, TAG_CONCEPT_CSR
// ============================================================================

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn fill_bytes(&mut self, len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let v = self.next_u64().to_le_bytes();
            let take = (len - out.len()).min(8);
            out.extend_from_slice(&v[..take]);
        }
        out
    }
}

fn restamp_bvocab_crc(buf: &mut [u8]) {
    if buf.len() >= 64 {
        let h = babelea::fact::fnv1a(&buf[0..48]);
        let p = babelea::fact::fnv1a(&buf[64..]);
        buf[48..56].copy_from_slice(&h.to_le_bytes());
        buf[56..64].copy_from_slice(&p.to_le_bytes());
    }
}

#[test]
fn fuzz_bvocab_parse_panic_and_overflow_freedom() {
    use babelea::tokenizer::bvocab::{BvocabCodec, BvocabView, BVOCAB_MAGIC};

    let mut rng = XorShift64(0xB0C4_B001_2026_1216);

    // 1. Empty, short, and arbitrary pseudo-random buffers.
    for len in [0usize, 1, 7, 8, 16, 32, 63, 64, 65, 128, 512, 2048] {
        for _ in 0..32 {
            let data = rng.fill_bytes(len);
            let _ = BvocabView::from_bytes(&data);
            let _ = BvocabCodec::from_bvocab_bytes(&data);
        }
    }

    // 2. Valid magic + valid FNV-1a checksums with extreme / overflow header fields.
    let extreme_u32s = [0u32, 1, 2, 255, 256, 65_535, 1_048_576, u32::MAX / 2, u32::MAX];
    for &num_pieces in &extreme_u32s {
        for &num_merges in &[0u32, 1, u32::MAX / 4, u32::MAX] {
            let mut hdr = vec![0u8; 128];
            hdr[0..8].copy_from_slice(&BVOCAB_MAGIC);
            hdr[8..12].copy_from_slice(&1u32.to_le_bytes()); // version = 1
            hdr[12..16].copy_from_slice(&0u32.to_le_bytes()); // flags = O200k
            hdr[16..20].copy_from_slice(&O200K_DELIMITER.to_le_bytes());
            hdr[20..24].copy_from_slice(&num_pieces.to_le_bytes());
            hdr[24..28].copy_from_slice(&num_merges.to_le_bytes());
            hdr[28..30].copy_from_slice(&u16::MAX.to_le_bytes()); // extreme id_len
            hdr[30..32].copy_from_slice(&u16::MAX.to_le_bytes()); // extreme delim_text_len
            hdr[32..36].copy_from_slice(&u32::MAX.to_le_bytes()); // extreme dense_rank_limit
            hdr[36..40].copy_from_slice(&u32::MAX.to_le_bytes()); // extreme piece_blob_len
            restamp_bvocab_crc(&mut hdr);
            assert!(BvocabView::from_bytes(&hdr).is_err());
            assert!(BvocabCodec::from_bvocab_bytes(&hdr).is_err());
        }
    }

    // 3. Bit-flip mutations of a valid .bvocab image with restamped CRCs.
    let valid = build_mini_bvocab_codec("fuzz-seed:1").to_bvocab_bytes();
    for step in 0..256 {
        let mut mutated = valid.clone();
        let flips = (rng.next_u64() as usize % 6) + 1;
        for _ in 0..flips {
            let pos = (rng.next_u64() as usize) % mutated.len();
            mutated[pos] ^= 1u8 << ((rng.next_u64() % 8) as u8);
        }
        if step % 2 == 0 {
            restamp_bvocab_crc(&mut mutated);
        }
        if let Ok(view) = BvocabView::from_bytes(&mutated) {
            let ids = view.encode_text("Babelea fuzz");
            let _ = view.decode_tokens(&ids);
        }
        let _ = BvocabCodec::from_bvocab_bytes(&mutated);
    }
}

#[test]
fn fuzz_bproof_parse_panic_and_overflow_freedom() {
    use babelea::serve::bproof::{
        BproofCertificate, BproofHeader, BproofSpanDescriptor, BPROOF_HEADER_BYTES, BPROOF_MAGIC,
    };

    let mut rng = XorShift64(0xB9AF_0002_2026_1216);

    // 1. Arbitrary pseudo-random byte slices across all length boundaries.
    for len in [0usize, 1, 8, 15, 16, 32, 63, 64, 65, 80, 128, 512, 2048] {
        for _ in 0..48 {
            let data = rng.fill_bytes(len);
            let _ = BproofHeader::from_bytes(&data);
            let _ = BproofSpanDescriptor::from_bytes(&data);
            if let Ok(cert) = BproofCertificate::from_bytes(&data) {
                let _ = cert.to_bytes();
            }
        }
    }

    // 2. Valid BPRF magic with extreme span_count / sibling_count / reserved / u16::MAX / u32::MAX.
    for &span_count in &[0u16, 1, 64, 4096, u16::MAX] {
        for &sibling_count in &[0u16, 1, 64, 4096, u16::MAX] {
            let mut buf = vec![0u8; BPROOF_HEADER_BYTES + 64];
            buf[0..8].copy_from_slice(&BPROOF_MAGIC);
            // Populate extreme values across header fields after magic.
            buf[8..10].copy_from_slice(&span_count.to_le_bytes());
            buf[10..12].copy_from_slice(&sibling_count.to_le_bytes());
            buf[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
            let _ = BproofHeader::from_bytes(&buf);
            let _ = BproofCertificate::from_bytes(&buf);

            // Also test exact header-only slice with high counts.
            let _ = BproofCertificate::from_bytes(&buf[..BPROOF_HEADER_BYTES]);
        }
    }
}

#[test]
fn fuzz_span_scope_parse_panic_and_overflow_freedom() {
    use babelea::atomize::span_scope::{
        decode_scope_record_at, decode_scope_section, encode_scope_section,
    };

    let mut rng = XorShift64(0x5A09_0003_2026_1216);

    // 1. Misaligned & aligned arbitrary byte slices.
    for len in [0usize, 1, 7, 15, 16, 17, 31, 32, 48, 63, 64, 256, 1024] {
        for _ in 0..48 {
            let data = rng.fill_bytes(len);
            if len % 16 != 0 {
                assert!(decode_scope_section(&data).is_err());
            } else {
                let records = decode_scope_section(&data).expect("16B aligned section parses");
                assert_eq!(records.len(), len / 16);
                let reencoded = encode_scope_section(&records);
                assert_eq!(reencoded.len(), len);
            }
            let _ = decode_scope_record_at(&data, 0);
            let _ = decode_scope_record_at(&data, (len / 16) as u32);
            let _ = decode_scope_record_at(&data, u32::MAX);
            let _ = decode_scope_record_at(&data, u32::MAX / 16);
        }
    }
}

#[test]
fn fuzz_concept_csr_parse_panic_and_overflow_freedom() {
    use babelea::reasoning::concept_csr::{ConceptCsrIndex, ConceptPivotFst};

    let mut rng = XorShift64(0xC0CE_0004_2026_1216);

    // 1. Arbitrary byte slices against both ConceptPivotFst and ConceptCsrIndex.
    for len in [0usize, 1, 4, 8, 16, 24, 32, 64, 128, 512, 2048] {
        for _ in 0..48 {
            let data = rng.fill_bytes(len);
            let _ = ConceptPivotFst::from_bytes(&data);
            let _ = ConceptCsrIndex::from_bytes(&data);
        }
    }

    // 2. Valid serialized ConceptPivotFst & ConceptCsrIndex with systematic bit flips & truncations.
    let fst = ConceptPivotFst::builtin();
    let fst_bytes = fst.to_bytes();
    for cut in [0usize, 4, 8, 16, 32, fst_bytes.len() / 2, fst_bytes.len().saturating_sub(1)] {
        assert!(ConceptPivotFst::from_bytes(&fst_bytes[..cut]).is_err());
    }
    for _ in 0..128 {
        let mut mutated = fst_bytes.clone();
        let pos = (rng.next_u64() as usize) % mutated.len();
        mutated[pos] ^= 1u8 << ((rng.next_u64() % 8) as u8);
        if let Ok(parsed) = ConceptPivotFst::from_bytes(&mutated) {
            let _ = parsed.lookup_exact("cache");
        }
    }

    let mut idx = ConceptCsrIndex::new();
    idx.add_fact(1, "Babelea zero-dep phase 10 concept csr fuzz seed.", 0, 12, &fst);
    let idx_bytes = idx.to_bytes();
    for cut in [0usize, 4, 8, 16, 32, idx_bytes.len() / 2, idx_bytes.len().saturating_sub(1)] {
        assert!(ConceptCsrIndex::from_bytes(&idx_bytes[..cut]).is_err());
    }
    for _ in 0..128 {
        let mut mutated = idx_bytes.clone();
        let pos = (rng.next_u64() as usize) % mutated.len();
        mutated[pos] ^= 1u8 << ((rng.next_u64() % 8) as u8);
        if let Ok(parsed) = ConceptCsrIndex::from_bytes(&mutated) {
            let _ = parsed.num_facts();
        }
    }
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
