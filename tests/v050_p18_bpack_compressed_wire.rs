//! Phase 18 Worker 5 (Issue #142):
//! Zero-dependency deterministic `.bpack` compressed section wire container (`BPACKZ`)
//! & backward-compatible v1/v2/compressed reader + equivalence benchmark.

use babelea::atomize::SentenceAtomizer;
use babelea::bpack::{compile_to_bytes, compile_to_bytes_v1, Bpack, BuildOptions};
use babelea::bpack_compress::{
    compress_bpack_bytes, compress_bpack_bytes_with_report, decompress_bpack_bytes,
    deflate_fixed_deterministic, inspect_bpackz_report, is_compressed_bpack, open_bpack_auto,
    open_bpack_auto_bytes, BpackCompressError, BPACKZ_MAGIC, BPACKZ_VERSION,
    BPACK_FLAG_COMPRESSED_SECTIONS, CODEC_DEFLATE_FIXED, MAX_COMPRESSED_BPACK_BYTES,
    MAX_DECOMPRESSED_BPACK_BYTES, TAG_COMPRESSED_SECTION_TABLE,
};
use babelea::fact::fnv1a;
use babelea::index::Index;
use babelea::ingest::ingest_with_title;
use babelea::ingest::media_deflate::{crc32, inflate_raw};
use babelea::store::Store;
use babelea::tokenizer::{O200kTokenizer, Tokenizer};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_path(stem: &str, ext: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("babelea_p18_05_{pid}_{n}_{stem}.{ext}"))
}

/// Builds a realistic multi-document corpus covering distributed systems, storage,
/// compilers, networking, security, and multilingual facts.
fn build_realistic_corpus() -> (Store, Index, O200kTokenizer) {
    let tok = O200kTokenizer::default();
    let atom = SentenceAtomizer;
    let mut store = Store::new();
    let mut index = Index::new();

    let domains = [
        (
            "storage-engine",
            "LSM-Tree Compaction Architecture",
            "The storage engine writes incoming mutations to a write-ahead log before buffering them in an in-memory memtable. \
             When the memtable exceeds sixty-four megabytes, a background worker flushes it into an immutable sorted string table on NVMe storage. \
             Leveled compaction merges overlapping key ranges across tiers while preserving tombstone markers for deleted records. \
             Bloom filters with ten bits per key eliminate unnecessary disk seeks during point lookups. \
             Checksums computed with IEEE CRC-32 verify every data block upon read to detect silent storage corruption.",
        ),
        (
            "consensus-raft",
            "Raft Consensus and Log Replication",
            "The consensus cluster elects a single leader per term using randomized election timeouts between one hundred fifty and three hundred milliseconds. \
             Every state machine command is appended to the leader log and replicated via AppendEntries RPCs to follower replicas. \
             A log entry becomes committed once a strict majority of voting members persist it to durable storage. \
             Snapshots compact older log prefixes so lagging followers can catch up without replaying millions of historical entries. \
             Read-only linearizable queries confirm leadership through a lightweight heartbeat quorum before serving local state.",
        ),
        (
            "query-planner",
            "Block-Max WAND Retrieval Pipeline",
            "The deterministic retrieval engine evaluates inverted postings lists in one hundred twenty-eight document blocks. \
             Each block stores its maximum upper-bound contribution score in a separated skip directory for cache-friendly galloping search. \
             Block-Max WAND skips entire blocks whenever the sum of upper-bound scores cannot exceed the current top-K threshold. \
             Facet bitmasks filter candidate documents in a single bitwise AND instruction without allocating temporary sets. \
             Cross-script phonetic indexes accelerate Katakana and ASCII consonant skeleton queries with deterministic ranking.",
        ),
        (
            "security-audit",
            "Zero-Trust Certificate Pinning and Audit",
            "Every inter-service RPC channel enforces mutual TLS with short-lived ephemeral X.509 certificates rotated every four hours. \
             Cryptographic audit logs chain SHA-256 and FNV-1a digests across sequential entries to prevent silent tampering. \
             Fail-closed verifiers reject any wire frame with truncated headers, unknown codec identifiers, or mismatched CRC-32 checksums. \
             Memory-mapped read-only packs prevent accidental in-place mutation during concurrent query serving. \
             Policy gates block unverified third-party binaries before they can mount into the federated knowledge workspace.",
        ),
        (
            "compiler-ir",
            "Deterministic Bytecode and Wire Containers",
            "The compiler lowers abstract syntax trees into a flat dense-indexed binary representation aligned to sixty-four-byte cache lines. \
             Packed twenty-four-bit token arenas reduce memory footprint by twenty-five percent compared to thirty-two-bit integer arrays. \
             Section-level compression applies deterministic LZ77 sliding-window matching with RFC 1951 fixed Huffman codes. \
             Incompressible sections such as dense Bloom filters automatically fall back to raw storage to avoid expansion. \
             Bit-for-bit reproducible builds ensure that identical input corpora always produce identical container digests.",
        ),
        (
            "telemetry-ops",
            "Observability and Latency Budgets",
            "Cold-open latency for memory-mapped packs remains below fifty microseconds because header verification touches only the first page. \
             Tail latency histograms track p50, p95, and p99 query durations across federated shard collections. \
             Structured trace spans capture retrieval candidate counts, block skips, and submodular packing token budgets. \
             Alerting rules trigger whenever checksum verification errors exceed zero or disk utilization crosses eighty-five percent. \
             Automated nightly benchmarks compare compression ratios and query equivalence across every release candidate.",
        ),
    ];

    // Ingest 30 documents (5 versioned revisions across 6 technical domains) to produce
    // a realistic multi-document .bpack v2 with rich postings, string pool, and metadata.
    for rev in 0..5u32 {
        for (idx, &(pack_name, title, body)) in domains.iter().enumerate() {
            let doc_title = format!("{title} — Revision {}", rev + 1);
            let doc_body = format!(
                "{body} Revision {} introduces deterministic shard partition {} with checkpoint epoch {} and verified CRC-32 framing.",
                rev + 1,
                idx + 1,
                20_100 + rev * 10 + idx as u32
            );
            ingest_with_title(
                &mut store,
                &mut index,
                &atom,
                &tok,
                &doc_body,
                &doc_title,
                pack_name,
                20_100i64 + i64::from(rev) * 7 + idx as i64,
            );
        }
    }

    (store, index, tok)
}

#[test]
fn e2e_compress_decompress_bit_for_bit_identical_v2() {
    let (store, index, tok) = build_realistic_corpus();
    let raw_v2 = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    assert!(raw_v2.len() > 16_384, "expected realistic multi-doc bpack");

    let (compressed, report) =
        compress_bpack_bytes_with_report(&raw_v2).expect("compress v2 should succeed");

    assert!(is_compressed_bpack(&compressed));
    assert_eq!(&compressed[0..9], &BPACKZ_MAGIC);
    assert_eq!(
        u32::from_le_bytes(compressed[12..16].try_into().unwrap()),
        BPACK_FLAG_COMPRESSED_SECTIONS
    );
    assert_eq!(
        u32::from_le_bytes(compressed[28..32].try_into().unwrap()),
        TAG_COMPRESSED_SECTION_TABLE
    );

    let decompressed =
        decompress_bpack_bytes(&compressed).expect("decompress BPACKZ should succeed");

    // 1. Exact bit-for-bit equality and matching digests.
    assert_eq!(decompressed.len(), raw_v2.len());
    assert_eq!(decompressed, raw_v2, "decompressed bytes must be bit-for-bit identical");
    assert_eq!(fnv1a(&decompressed), fnv1a(&raw_v2));
    assert_eq!(crc32(&decompressed), crc32(&raw_v2));

    // Verify inspect_bpackz_report matches the compression-time report exactly.
    let inspected = inspect_bpackz_report(&compressed).expect("inspect report should succeed");
    assert_eq!(inspected, report);

    // 5. Print and assert real compression ratio on the realistic multi-document corpus.
    println!(
        "BPACKZ Compression Report: raw={} B, compressed={} B, overhead={} B, ratio={:.4} ({:.2}% savings)",
        report.raw_total_bytes,
        report.compressed_total_bytes,
        report.container_overhead_bytes,
        report.overall_ratio(),
        report.space_savings_pct(),
    );
    for sec in &report.sections {
        println!(
            "  tag={:2} {:16} raw={:6} B  comp={:6} B  ratio={:.3}  chunks={} (deflate={}, raw={})",
            sec.tag,
            sec.name,
            sec.raw_bytes,
            sec.compressed_bytes,
            sec.ratio(),
            sec.chunk_count,
            sec.deflate_chunks,
            sec.raw_chunks
        );
    }
    assert!(
        report.overall_ratio() < 0.70,
        "expected meaningful compression (< 0.70 ratio) on realistic multi-doc corpus, got {:.4}",
        report.overall_ratio()
    );
    assert!(report.compressed_total_bytes < report.raw_total_bytes);
}

#[test]
fn e2e_open_bpack_auto_query_and_score_equivalence() {
    let (store, index, tok) = build_realistic_corpus();
    let raw_v2 = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let compressed = compress_bpack_bytes(&raw_v2).expect("compress v2");

    let raw_path = unique_temp_path("uncompressed", "bpack");
    let comp_path = unique_temp_path("compressed", "bpackz");
    fs::write(&raw_path, &raw_v2).expect("write raw .bpack");
    fs::write(&comp_path, &compressed).expect("write compressed .bpackz");

    let pack_raw = open_bpack_auto(&raw_path).expect("open_bpack_auto raw");
    let pack_comp = open_bpack_auto(&comp_path).expect("open_bpack_auto compressed");

    // Clean up temp files.
    let _ = fs::remove_file(&raw_path);
    let _ = fs::remove_file(&comp_path);

    // Structural equivalence.
    assert_eq!(pack_raw.header(), pack_comp.header());
    assert_eq!(pack_raw.num_facts(), pack_comp.num_facts());
    assert_eq!(pack_raw.doc_count(), pack_comp.doc_count());
    assert_eq!(pack_raw.facet_names(), pack_comp.facet_names());
    pack_raw.verify_integrity().expect("raw integrity");
    pack_comp.verify_integrity().expect("compressed integrity");

    for dense_id in 0..pack_raw.num_facts() {
        assert_eq!(pack_raw.fact_tokens(dense_id), pack_comp.fact_tokens(dense_id));
        assert_eq!(pack_raw.fact_title(dense_id), pack_comp.fact_title(dense_id));
    }

    // Query & exact score equivalence across multiple domain queries.
    let queries = [
        "LSM-Tree memtable compaction Bloom filters CRC-32",
        "Raft consensus leader election AppendEntries snapshots",
        "Block-Max WAND postings skip directory facet bitmasks",
        "mutual TLS certificates fail-closed verifier checksums",
        "deterministic LZ77 RFC 1951 Huffman compression",
        "tail latency histograms cold-open fifty microseconds",
    ];

    for q in queries {
        let q_tokens = tok.encode_text(q);
        let (hits_raw, stats_raw) = pack_raw.search_block_max_wand(&q_tokens, None, None, 10);
        let (hits_comp, stats_comp) = pack_comp.search_block_max_wand(&q_tokens, None, None, 10);

        assert!(!hits_raw.is_empty(), "query `{q}` should return hits");
        assert_eq!(hits_raw.len(), hits_comp.len(), "hit count mismatch for `{q}`");
        assert_eq!(stats_raw, stats_comp, "search stats mismatch for `{q}`");

        for (hr, hc) in hits_raw.iter().zip(hits_comp.iter()) {
            assert_eq!(hr.dense_id, hc.dense_id);
            assert_eq!(hr.fact_id, hc.fact_id);
            assert_eq!(
                hr.score.to_bits(),
                hc.score.to_bits(),
                "exact IEEE-754 score mismatch for `{q}`"
            );
        }
    }

    // Also verify in-memory open_bpack_auto_bytes equivalence.
    let mem_pack = open_bpack_auto_bytes(compressed).expect("open_bpack_auto_bytes");
    assert_eq!(mem_pack.header(), pack_raw.header());
}

#[test]
fn e2e_backward_compatible_v1_and_v2_passthrough() {
    let (store, index, tok) = build_realistic_corpus();
    let raw_v1 = compile_to_bytes_v1(&store, &index, &tok, &BuildOptions::default());
    let raw_v2 = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());

    // Pass-through for uncompressed v1 & v2.
    assert!(!is_compressed_bpack(&raw_v1));
    assert!(!is_compressed_bpack(&raw_v2));
    assert_eq!(decompress_bpack_bytes(&raw_v1).expect("v1 passthrough"), raw_v1);
    assert_eq!(decompress_bpack_bytes(&raw_v2).expect("v2 passthrough"), raw_v2);

    // Compressing and round-tripping v1 also reproduces bit-for-bit identical v1 bytes.
    let comp_v1 = compress_bpack_bytes(&raw_v1).expect("compress v1");
    let decomp_v1 = decompress_bpack_bytes(&comp_v1).expect("decompress v1");
    assert_eq!(decomp_v1, raw_v1);

    // open_bpack_auto handles uncompressed v1 file on disk.
    let v1_path = unique_temp_path("legacy_v1", "bpack");
    fs::write(&v1_path, &raw_v1).expect("write v1");
    let loaded_v1 = open_bpack_auto(&v1_path).expect("open_bpack_auto v1");
    let _ = fs::remove_file(&v1_path);
    assert_eq!(loaded_v1.version(), 1);
    assert_eq!(loaded_v1.num_facts(), Bpack::from_bytes(raw_v1).unwrap().num_facts());
}

#[test]
fn e2e_compression_is_100_percent_deterministic() {
    let (store_a, index_a, tok_a) = build_realistic_corpus();
    let raw_a = compile_to_bytes(&store_a, &index_a, &tok_a, &BuildOptions::default());

    let run1 = compress_bpack_bytes(&raw_a).expect("run 1");
    let run2 = compress_bpack_bytes(&raw_a).expect("run 2");
    assert_eq!(run1, run2, "two compression runs must be byte-for-byte identical");

    // Rebuilding from a fresh Store + Index must also produce byte-for-byte identical BPACKZ.
    let (store_b, index_b, tok_b) = build_realistic_corpus();
    let raw_b = compile_to_bytes(&store_b, &index_b, &tok_b, &BuildOptions::default());
    let run3 = compress_bpack_bytes(&raw_b).expect("run 3");
    assert_eq!(run1, run3, "fresh rebuild compression must be byte-for-byte identical");
}

#[test]
fn e2e_corrupted_header_table_or_payload_fails_closed() {
    let (store, index, tok) = build_realistic_corpus();
    let raw_v2 = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let compressed = compress_bpack_bytes(&raw_v2).expect("compress");

    // 1. Corrupt magic.
    let mut bad_magic = compressed.clone();
    bad_magic[5] ^= 0x01;
    assert!(matches!(
        decompress_bpack_bytes(&bad_magic),
        Err(BpackCompressError::InvalidMagic)
    ));

    // 2. Corrupt version byte.
    let mut bad_ver = compressed.clone();
    bad_ver[9] = 99;
    assert!(matches!(
        decompress_bpack_bytes(&bad_ver),
        Err(BpackCompressError::UnsupportedVersion(99))
    ));

    // 3. Corrupt header field (total_raw_len) -> caught by header_table_crc32.
    let mut bad_hdr = compressed.clone();
    bad_hdr[16] ^= 0xFF;
    assert!(matches!(
        decompress_bpack_bytes(&bad_hdr),
        Err(BpackCompressError::CrcMismatch {
            tag: TAG_COMPRESSED_SECTION_TABLE,
            ..
        })
    ));

    // 4. Corrupt compressed section table entry -> caught by header_table_crc32.
    let mut bad_tbl = compressed.clone();
    bad_tbl[70] ^= 0x01;
    assert!(matches!(
        decompress_bpack_bytes(&bad_tbl),
        Err(BpackCompressError::CrcMismatch {
            tag: TAG_COMPRESSED_SECTION_TABLE,
            ..
        })
    ));

    // 5. Corrupt compressed payload byte -> fail-closed via inflate_raw or per-section CRC-32.
    let mut bad_payload = compressed.clone();
    let last_idx = bad_payload.len() - 1;
    bad_payload[last_idx] ^= 0x80;
    assert!(
        decompress_bpack_bytes(&bad_payload).is_err(),
        "corrupted payload tail must fail closed"
    );

    let mut bad_mid_payload = compressed.clone();
    let mid_idx = compressed.len() - (compressed.len() / 3);
    bad_mid_payload[mid_idx] ^= 0x55;
    assert!(
        decompress_bpack_bytes(&bad_mid_payload).is_err(),
        "corrupted mid-payload byte must fail closed"
    );

    // 6. Trailing garbage byte -> fail-closed.
    let mut trailing = compressed.clone();
    trailing.push(0x00);
    assert!(matches!(
        decompress_bpack_bytes(&trailing),
        Err(BpackCompressError::InvalidSectionTable(_))
    ));

    // 7. Truncated file -> fail-closed.
    let truncated = &compressed[..compressed.len() - 10];
    assert!(decompress_bpack_bytes(truncated).is_err());

    // 8. Corrupted file on disk rejected by open_bpack_auto.
    let bad_path = unique_temp_path("corrupted", "bpackz");
    fs::write(&bad_path, &bad_mid_payload).expect("write corrupted file");
    let open_res = open_bpack_auto(&bad_path);
    let _ = fs::remove_file(&bad_path);
    assert!(open_res.is_err(), "open_bpack_auto must fail closed on corruption");

    // 9. Corrupted uncompressed .bpack v2 rejected by decompress_bpack_bytes pass-through.
    let mut bad_raw_v2 = raw_v2.clone();
    let raw_last = bad_raw_v2.len() - 1;
    bad_raw_v2[raw_last] ^= 0xFF;
    assert!(matches!(
        decompress_bpack_bytes(&bad_raw_v2),
        Err(BpackCompressError::InvalidBpack(_))
    ));
}

#[test]
fn unit_deflate_fixed_deterministic_edge_cases() {
    let cases: Vec<Vec<u8>> = vec![
        Vec::new(),
        vec![0x42],
        vec![0x00, 0xFF],
        b"abc".to_vec(),
        vec![b'A'; 4096],
        (0..10_000).map(|i| ((i * 31 + 7) % 251) as u8).collect(),
        // > 64 KiB repetitive + high-entropy mix exercising 32 KiB sliding window boundary.
        {
            let mut v = Vec::with_capacity(96_000);
            for i in 0..3_000u32 {
                v.extend_from_slice(b"Babelea deterministic section ");
                v.extend_from_slice(&i.to_le_bytes());
            }
            v
        },
    ];

    for (idx, input) in cases.iter().enumerate() {
        let c1 = deflate_fixed_deterministic(input);
        let c2 = deflate_fixed_deterministic(input);
        assert_eq!(c1, c2, "case {idx} must be deterministic");
        let restored = inflate_raw(&c1, input.len() + 64)
            .unwrap_or_else(|e| panic!("case {idx} inflate_raw failed: {e}"));
        assert_eq!(&restored, input, "case {idx} roundtrip mismatch");
    }
}

/// Helper that builds a syntactically valid `BPACKZ` wire container with valid
/// `header_table_crc32` and `payload_crc32` from arbitrary table entries and payloads
/// so adversarial section-table invariants can be falsified directly.
fn craft_bpackz_with_entries(
    total_raw_len: u64,
    entries: &[(u32, u32, u64, u64, &[u8])], // (tag, codec, raw_offset, raw_len, comp_payload)
) -> Vec<u8> {
    let header_len = 64usize;
    let entry_len = 40usize;
    let table_end = header_len + entries.len() * entry_len;
    let total_payload: usize = entries.iter().map(|e| e.4.len()).sum();

    let mut buf = vec![0u8; table_end + total_payload];
    buf[0..9].copy_from_slice(&BPACKZ_MAGIC);
    buf[9] = BPACKZ_VERSION;
    buf[10..12].copy_from_slice(&0u16.to_le_bytes());
    buf[12..16].copy_from_slice(&BPACK_FLAG_COMPRESSED_SECTIONS.to_le_bytes());
    buf[16..24].copy_from_slice(&total_raw_len.to_le_bytes());
    buf[24..28].copy_from_slice(&(entries.len() as u32).to_le_bytes());
    buf[28..32].copy_from_slice(&TAG_COMPRESSED_SECTION_TABLE.to_le_bytes());
    buf[32..40].copy_from_slice(&(header_len as u64).to_le_bytes());
    // Dummy full_raw_crc32 / full_raw_fnv1a (never reached when table validation fails closed).
    buf[40..44].copy_from_slice(&0u32.to_le_bytes());
    buf[48..56].copy_from_slice(&0u64.to_le_bytes());

    let mut comp_off = table_end;
    for (i, &(tag, codec, raw_offset, raw_len, payload)) in entries.iter().enumerate() {
        let base = header_len + i * entry_len;
        buf[base..base + 4].copy_from_slice(&tag.to_le_bytes());
        buf[base + 4..base + 8].copy_from_slice(&codec.to_le_bytes());
        buf[base + 8..base + 16].copy_from_slice(&raw_offset.to_le_bytes());
        buf[base + 16..base + 24].copy_from_slice(&raw_len.to_le_bytes());
        buf[base + 24..base + 32].copy_from_slice(&(comp_off as u64).to_le_bytes());
        buf[base + 32..base + 36].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        buf[base + 36..base + 40].copy_from_slice(&0u32.to_le_bytes());
        buf[comp_off..comp_off + payload.len()].copy_from_slice(payload);
        comp_off += payload.len();
    }

    let payload_crc = crc32(&buf[table_end..]);
    buf[56..60].copy_from_slice(&payload_crc.to_le_bytes());
    buf[60..64].copy_from_slice(&0u32.to_le_bytes());

    let mut hdr_tbl = Vec::with_capacity(table_end - 4);
    hdr_tbl.extend_from_slice(&buf[0..44]);
    hdr_tbl.extend_from_slice(&buf[48..table_end]);
    let hdr_tbl_crc = crc32(&hdr_tbl);
    buf[44..48].copy_from_slice(&hdr_tbl_crc.to_le_bytes());
    buf
}

#[test]
fn regression_150_1_compress_rejects_oversized_input_before_clone() {
    // Allocate a demand-paged zero buffer just 1 byte over MAX_DECOMPRESSED_BPACK_BYTES.
    // Both compress entrypoints must reject immediately before cloning or parsing.
    let oversized = vec![0u8; MAX_DECOMPRESSED_BPACK_BYTES + 1];

    let err_plain = compress_bpack_bytes(&oversized)
        .expect_err("compress_bpack_bytes must reject > MAX_DECOMPRESSED_BPACK_BYTES");
    assert!(
        matches!(
            err_plain,
            BpackCompressError::OutputLimitExceeded { requested, max }
            if requested == MAX_DECOMPRESSED_BPACK_BYTES + 1 && max == MAX_DECOMPRESSED_BPACK_BYTES
        ),
        "unexpected error from compress_bpack_bytes: {err_plain:?}"
    );

    let err_report = compress_bpack_bytes_with_report(&oversized)
        .expect_err("compress_bpack_bytes_with_report must reject > MAX_DECOMPRESSED_BPACK_BYTES");
    assert!(
        matches!(
            err_report,
            BpackCompressError::OutputLimitExceeded { requested, max }
            if requested == MAX_DECOMPRESSED_BPACK_BYTES + 1 && max == MAX_DECOMPRESSED_BPACK_BYTES
        ),
        "unexpected error from compress_bpack_bytes_with_report: {err_report:?}"
    );
}

#[test]
fn regression_150_2_overlapping_destination_ranges_rejected_before_inflation() {
    // Use invalid deflate payloads on purpose: if overlap detection did NOT run before
    // inflation, decompress_bpack_bytes would fail with DecompressFailed instead of
    // InvalidSectionTable.
    let garbage_deflate = &[0xFF, 0xFF, 0xFF, 0xFF];

    // 1. Partial overlap: [0, 64) and [32, 96) within total_raw_len = 128.
    let partial_overlap = craft_bpackz_with_entries(
        128,
        &[
            (0, CODEC_DEFLATE_FIXED, 0, 64, garbage_deflate),
            (1, CODEC_DEFLATE_FIXED, 32, 64, garbage_deflate),
        ],
    );
    let err = decompress_bpack_bytes(&partial_overlap)
        .expect_err("partially overlapping raw spans must be rejected fail-closed");
    assert!(
        matches!(err, BpackCompressError::InvalidSectionTable(_)),
        "expected InvalidSectionTable before inflation, got {err:?}"
    );
    assert!(
        matches!(
            inspect_bpackz_report(&partial_overlap),
            Err(BpackCompressError::InvalidSectionTable(_))
        ),
        "inspect_bpackz_report must also reject overlapping spans"
    );

    // 2. Identical overlapping spans exceeding total_raw_len cumulatively (DoS amplification).
    let repeated_overlap = craft_bpackz_with_entries(
        64,
        &[
            (0, CODEC_DEFLATE_FIXED, 0, 64, garbage_deflate),
            (1, CODEC_DEFLATE_FIXED, 0, 64, garbage_deflate),
            (2, CODEC_DEFLATE_FIXED, 0, 64, garbage_deflate),
        ],
    );
    let err2 = decompress_bpack_bytes(&repeated_overlap)
        .expect_err("repeated overlapping spans must be rejected fail-closed");
    assert!(
        matches!(
            err2,
            BpackCompressError::InvalidSectionTable(_) | BpackCompressError::OutputLimitExceeded { .. }
        ),
        "expected fail-closed table/limit error before inflation, got {err2:?}"
    );

    // 3. Zero-length entry rejected fail-closed.
    let zero_len_entry = craft_bpackz_with_entries(
        64,
        &[(0, CODEC_DEFLATE_FIXED, 0, 0, garbage_deflate)],
    );
    assert!(matches!(
        decompress_bpack_bytes(&zero_len_entry),
        Err(BpackCompressError::InvalidSectionTable(_))
    ));
}

#[test]
fn regression_150_3_open_bpack_auto_rejects_unknown_magic_and_oversized_sparse_file() {
    use std::io::Write;

    // 1. Oversized sparse file with valid BPACKZ magic (> MAX_COMPRESSED_BPACK_BYTES).
    let sparse_bpackz = unique_temp_path("oversized_sparse", "bpackz");
    {
        let mut f = fs::File::create(&sparse_bpackz).expect("create sparse bpackz");
        f.write_all(&BPACKZ_MAGIC).expect("write magic");
        let huge_len = (MAX_COMPRESSED_BPACK_BYTES as u64) + 1024 * 1024 * 1024;
        f.set_len(huge_len).expect("set_len sparse bpackz");
    }
    let res_huge = open_bpack_auto(&sparse_bpackz);
    let _ = fs::remove_file(&sparse_bpackz);
    assert!(
        matches!(
            res_huge,
            Err(BpackCompressError::OutputLimitExceeded { max, .. })
            if max == MAX_COMPRESSED_BPACK_BYTES
        ),
        "oversized sparse BPACKZ must fail closed with OutputLimitExceeded without OOM, got {:?}", res_huge.err()
    );

    // 2. Oversized sparse file with unknown magic -> immediate InvalidMagic without full read.
    let sparse_unknown = unique_temp_path("oversized_unknown", "bin");
    {
        let mut f = fs::File::create(&sparse_unknown).expect("create sparse unknown");
        f.write_all(b"NOTBPACK1234").expect("write unknown magic");
        f.set_len(2 * 1024 * 1024 * 1024).expect("set_len sparse unknown");
    }
    let res_unknown = open_bpack_auto(&sparse_unknown);
    let _ = fs::remove_file(&sparse_unknown);
    assert!(
        matches!(res_unknown, Err(BpackCompressError::InvalidMagic)),
        "unknown magic sparse file must immediately return InvalidMagic, got {:?}", res_unknown.err()
    );

    // 3. Truncated < 8-byte file -> immediate InvalidMagic.
    let tiny_file = unique_temp_path("tiny_magic", "bin");
    fs::write(&tiny_file, b"BPA\0").expect("write tiny file");
    let res_tiny = open_bpack_auto(&tiny_file);
    let _ = fs::remove_file(&tiny_file);
    assert!(
        matches!(res_tiny, Err(BpackCompressError::InvalidMagic)),
        "short file must return InvalidMagic, got {:?}", res_tiny.err()
    );
}

#[test]
fn soa_transpose_and_delta_bit_exact_roundtrip_all_strides() {
    use babelea::bpack_compress::{
        soa_transpose, soa_transpose_delta, soa_untranspose, soa_untranspose_delta,
    };

    for &stride in &[2usize, 3, 4, 8, 12, 16, 24, 64] {
        for &len in &[0usize, 1, stride - 1, stride, stride + 1, stride * 17 + 3] {
            let data: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(37).wrapping_add(i / stride)) & 0xff) as u8)
                .collect();
            let t = soa_transpose(&data, stride);
            let rt = soa_untranspose(&t, stride).expect("untranspose must succeed");
            assert_eq!(rt, data, "transpose mismatch for stride={stride} len={len}");

            let d = soa_transpose_delta(&data, stride);
            let rd = soa_untranspose_delta(&d, stride).expect("untranspose_delta must succeed");
            assert_eq!(rd, data, "delta transpose mismatch for stride={stride} len={len}");
        }
    }

    // Fail-closed on invalid strides
    assert!(soa_untranspose(&[1, 2, 3], 0).is_err());
    assert!(soa_untranspose(&[1, 2, 3], 1).is_err());
    assert!(soa_untranspose(&[1, 2, 3], 65).is_err());
    assert!(soa_untranspose_delta(&[1, 2, 3], 0).is_err());
    assert!(soa_untranspose_delta(&[1, 2, 3], 65).is_err());
}

#[test]
fn soa_codecs_fail_closed_on_invalid_stride_and_empty_payload() {
    use babelea::bpack_compress::{CODEC_SOA_DELTA_DEFLATE, CODEC_SOA_TRANSPOSE_DEFLATE};

    let (store, index, tok) = build_realistic_corpus();
    let raw_v2 = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let (compressed, _) = compress_bpack_bytes_with_report(&raw_v2).expect("compress ok");
    let roundtrip = decompress_bpack_bytes(&compressed).expect("roundtrip ok");
    assert_eq!(roundtrip, raw_v2);

    // Craft an entry with codec=2 and invalid stride byte (0) + updated CRCs
    for &bad_codec in &[CODEC_SOA_TRANSPOSE_DEFLATE, CODEC_SOA_DELTA_DEFLATE] {
        let bad = craft_bpackz_with_entries(64, &[(1, bad_codec, 0, 64, &[0u8, 0x03, 0x00])]);
        assert!(
            decompress_bpack_bytes(&bad).is_err(),
            "stride=0 must be rejected fail-closed for codec={bad_codec}"
        );
        let bad_hi = craft_bpackz_with_entries(64, &[(1, bad_codec, 0, 64, &[65u8, 0x03, 0x00])]);
        assert!(
            decompress_bpack_bytes(&bad_hi).is_err(),
            "stride=65 must be rejected fail-closed for codec={bad_codec}"
        );
        let bad_empty = craft_bpackz_with_entries(64, &[(1, bad_codec, 0, 64, &[])]);
        assert!(
            decompress_bpack_bytes(&bad_empty).is_err(),
            "empty payload must be rejected fail-closed for codec={bad_codec}"
        );
    }
}
