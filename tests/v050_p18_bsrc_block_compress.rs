use babelea::bpack::BsrcStore;
use babelea::bsrc_compress::{
    compress_raw_deflate_fixed, BlockCodec, BsrcCompressError, CompressedBsrcReader,
    CompressedBsrcWriter, UnifiedBsrcView, BLOCK_SIZE_64K_BYTES, BSRCZ_BLOCK_ENTRY_LEN,
    BSRCZ_HEADER_LEN, BSRCZ_MAGIC, DEFAULT_BLOCK_SIZE_BYTES, MAX_BLOCK_SIZE_BYTES,
};
use babelea::ingest::media_deflate::{crc32, inflate_raw};

/// Builds a realistic multi-section Markdown + LaTeX corpus (~180 KiB) with
/// varied headings, tables, equations, code blocks, and prose.
fn build_realistic_markdown_latex_corpus() -> String {
    let mut doc = String::with_capacity(200_000);
    let topics = [
        ("Deterministic Knowledge Packing", "submodular", "BM25", "O(N \\log K)"),
        ("Zero-Copy Binary Sidecars", "mmap", "CRC-32", "O(1)"),
        ("Epistemic Diff and Three-Way Merge", "provenance", "Merkle", "O(|V| + |E|)"),
        ("Counterfactual Constraint Verification", "unsat-core", "Bellman-Ford", "O(V \\cdot E)"),
        ("Block-Max WAND Posting Lists", "pruning", "skip-table", "O(\\log B)"),
        ("Fixed-Huffman LZ77 Block Compression", "random-access", "RFC 1951", "O(n)"),
    ];

    for chapter in 0..120 {
        let (title, keyword, algo, complexity) = topics[chapter % topics.len()];
        doc.push_str(&format!(
            "# Chapter {}: {}\n\n",
            chapter + 1,
            title
        ));
        doc.push_str(&format!(
            "## {}.1 Overview and Formal Specification\n\n",
            chapter + 1
        ));
        doc.push_str(&format!(
            "In deterministic retrieval systems, **{title}** guarantees reproducible \
             execution across heterogeneous hosts without floating-point drift or external \
             runtime dependencies. By combining `{keyword}` indexing with `{algo}` verification, \
             each query resolves in worst-case time ${complexity}$ while preserving exact \
             byte-span citations into the verbatim `.bsrc` sidecar.\n\n"
        ));
        doc.push_str(&format!(
            "$$\n\\mathcal{{L}}_{{{idx}}}(\\theta) = \\sum_{{i=1}}^{{N}} w_i \\cdot \
             \\log\\left(1 + \\frac{{f(q_i, d) \\cdot (k_1 + 1)}}{{f(q_i, d) + k_1 \\cdot \
             (1 - b + b \\cdot \\frac{{|d|}}{{\\text{{avgdl}}}}) }}\\right) + \
             \\lambda_{{{idx}}} \\cdot \\|\\theta\\|_2^2\n$$\n\n",
            idx = chapter + 1
        ));
        doc.push_str(&format!("## {}.2 Benchmark Matrix\n\n", chapter + 1));
        doc.push_str("| Metric | Baseline v0.4.0 | Block Codec v0.5.0 | Delta |\n");
        doc.push_str("| --- | ---: | ---: | ---: |\n");
        doc.push_str(&format!(
            "| Cold Open Latency (us) | {} | {} | -{}% |\n",
            120 + (chapter % 7) * 5,
            42 + (chapter % 5) * 3,
            58 + (chapter % 9)
        ));
        doc.push_str(&format!(
            "| Verbatim Sidecar Size (KiB) | {} | {} | -{}% |\n",
            1024 + chapter * 16,
            340 + chapter * 5,
            66
        ));
        doc.push_str(&format!(
            "| Random Span Decode (us) | {} | {} | +{} us |\n\n",
            12,
            88 + (chapter % 4) * 7,
            76 + (chapter % 4) * 7
        ));
        doc.push_str("```rust\n");
        doc.push_str(&format!(
            "pub fn verify_chapter_{}(reader: &CompressedBsrcReader, off: u64, len: usize) -> bool {{\n",
            chapter + 1
        ));
        doc.push_str("    match reader.read_span(off, len) {\n");
        doc.push_str("        Ok(bytes) => !bytes.is_empty(),\n");
        doc.push_str("        Err(_) => false,\n");
        doc.push_str("    }\n");
        doc.push_str("}\n");
        doc.push_str("```\n\n");
        doc.push_str(&format!(
            "> **Theorem {}.1**: If every non-final block has uncompressed size $B \\in \\{{32768, 65536\\}}$, \
             then any verbatim byte span $[s, e)$ intersects at most $\\lceil (e - s) / B \\rceil + 1$ \
             compressed blocks, and verifying each touched block's IEEE 802.3 CRC-32 checksum \
             guarantees fail-closed integrity without inflating untouched blocks.\n\n",
            chapter + 1
        ));
    }
    doc
}

/// Deterministic xorshift64 pseudo-random byte generator (incompressible high-entropy data).
fn generate_prng_bytes(len: usize, mut seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        out.push((seed & 0xFF) as u8);
    }
    out
}

#[test]
fn test_raw_deflate_fixed_roundtrip_edge_cases() {
    // Empty
    let c = compress_raw_deflate_fixed(b"");
    assert_eq!(inflate_raw(&c, 16).unwrap(), b"");

    // 1 byte
    let c = compress_raw_deflate_fixed(b"A");
    assert_eq!(inflate_raw(&c, 16).unwrap(), b"A");

    // Overlapping RLE (distance = 1, > 258 bytes)
    let rle1 = vec![b'Z'; 4096];
    let c = compress_raw_deflate_fixed(&rle1);
    assert!(c.len() < 128, "expected high compression on RLE, got {}", c.len());
    assert_eq!(inflate_raw(&c, rle1.len()).unwrap(), rle1);

    // Distance = 2 alternating pattern
    let rle2: Vec<u8> = (0..5000).map(|i| if i % 2 == 0 { b'a' } else { b'b' }).collect();
    let c = compress_raw_deflate_fixed(&rle2);
    assert_eq!(inflate_raw(&c, rle2.len()).unwrap(), rle2);

    // 64 KiB input (tests 32 KiB sliding window cap!)
    let corpus = build_realistic_markdown_latex_corpus();
    let slice_64k = &corpus.as_bytes()[..65_536];
    let c = compress_raw_deflate_fixed(slice_64k);
    let dec = inflate_raw(&c, slice_64k.len()).unwrap();
    assert_eq!(dec, slice_64k);
}

#[test]
fn test_empty_1b_and_exact_block_boundaries() {
    let block_size = DEFAULT_BLOCK_SIZE_BYTES as usize;
    let sizes = [
        0usize,
        1,
        2,
        3,
        17,
        block_size - 1,
        block_size,
        block_size + 1,
        block_size * 2 - 1,
        block_size * 2,
        block_size * 2 + 1,
    ];

    for &size in &sizes {
        let mut payload = Vec::with_capacity(size);
        for i in 0..size {
            payload.push(((i * 31 + (i / 17)) % 95 + 32) as u8);
        }

        let compressed =
            CompressedBsrcWriter::compress_bytes(&payload, DEFAULT_BLOCK_SIZE_BYTES).unwrap();
        let reader = CompressedBsrcReader::from_bytes(compressed).unwrap();

        let expected_blocks = if size == 0 {
            0
        } else {
            size.div_ceil(block_size)
        };
        assert_eq!(reader.block_count(), expected_blocks, "size={size}");
        assert_eq!(reader.total_uncompressed_len(), size as u64, "size={size}");
        reader.verify_all_blocks().unwrap();
        assert_eq!(reader.read_all().unwrap(), payload, "size={size}");

        // Valid empty span at start and at exact end.
        assert_eq!(reader.read_span(0, 0).unwrap(), b"");
        assert_eq!(reader.read_span(size as u64, 0).unwrap(), b"");

        if size > 0 {
            // Single byte at start and at end.
            assert_eq!(reader.read_span(0, 1).unwrap(), &payload[..1]);
            assert_eq!(
                reader.read_span((size - 1) as u64, 1).unwrap(),
                &payload[size - 1..]
            );
        }
    }
}

#[test]
fn test_random_access_single_and_multi_block_spans_only_touch_needed_blocks() {
    let corpus = build_realistic_markdown_latex_corpus();
    let raw = corpus.as_bytes();
    assert!(raw.len() > DEFAULT_BLOCK_SIZE_BYTES as usize * 3);

    let compressed =
        CompressedBsrcWriter::compress_bytes(raw, DEFAULT_BLOCK_SIZE_BYTES).unwrap();
    let reader = CompressedBsrcReader::from_bytes(compressed.clone()).unwrap();
    assert!(reader.block_count() >= 4);

    let bs = DEFAULT_BLOCK_SIZE_BYTES as usize;

    // 1. Single-block span inside block 0.
    assert_eq!(reader.touched_block_range(100, 500).unwrap(), Some(0..=0));
    assert_eq!(reader.read_span(100, 500).unwrap(), &raw[100..600]);

    // 2. Single-block span inside block 2.
    let off2 = bs * 2 + 123;
    assert_eq!(
        reader.touched_block_range(off2 as u64, 1024).unwrap(),
        Some(2..=2)
    );
    assert_eq!(
        reader.read_span(off2 as u64, 1024).unwrap(),
        &raw[off2..off2 + 1024]
    );

    // 3. Cross-block span straddling block 0 -> block 1 boundary.
    let cross1 = bs - 250;
    assert_eq!(
        reader.touched_block_range(cross1 as u64, 600).unwrap(),
        Some(0..=1)
    );
    assert_eq!(
        reader.read_span(cross1 as u64, 600).unwrap(),
        &raw[cross1..cross1 + 600]
    );

    // 4. Multi-block span straddling blocks 1 -> 2 -> 3.
    let cross3 = bs + 500;
    let len3 = bs * 2 + 200;
    assert_eq!(
        reader.touched_block_range(cross3 as u64, len3).unwrap(),
        Some(1..=3)
    );
    assert_eq!(
        reader.read_span(cross3 as u64, len3).unwrap(),
        &raw[cross3..cross3 + len3]
    );

    // 5. Proof of on-demand decompression: corrupt block 2's payload in a copy.
    // Reading block 0 and block 1 MUST still succeed without touching block 2,
    // while reading block 2 or verify_all_blocks() MUST fail.
    let mut corrupted = compressed;
    let blk2 = reader.block_table()[2];
    let corrupt_pos = blk2.compressed_offset as usize + (blk2.compressed_len as usize / 2);
    corrupted[corrupt_pos] ^= 0xFF;

    let corrupted_reader = CompressedBsrcReader::from_bytes(corrupted).unwrap();
    assert_eq!(
        corrupted_reader.read_span(0, bs + 100).unwrap(),
        &raw[0..bs + 100]
    );
    assert!(corrupted_reader.read_span((bs * 2) as u64, 32).is_err());
    assert!(corrupted_reader.verify_all_blocks().is_err());
}

#[test]
fn test_stored_fallback_on_incompressible_data() {
    let random_data = generate_prng_bytes(DEFAULT_BLOCK_SIZE_BYTES as usize * 2 + 1234, 0xCAFE_BABE_1234_5678);
    let compressed =
        CompressedBsrcWriter::compress_bytes(&random_data, DEFAULT_BLOCK_SIZE_BYTES).unwrap();
    let reader = CompressedBsrcReader::from_bytes(compressed).unwrap();
    let stats = reader.stats();

    assert_eq!(stats.block_count, 3);
    assert_eq!(stats.stored_blocks, 3, "incompressible blocks must fall back to Stored");
    assert_eq!(stats.compressed_blocks, 0);
    for entry in reader.block_table() {
        assert_eq!(entry.codec, BlockCodec::Stored);
        assert_eq!(entry.compressed_len, entry.uncompressed_len);
    }

    reader.verify_all_blocks().unwrap();
    assert_eq!(reader.read_all().unwrap(), random_data);
    assert_eq!(
        reader.read_span(30_000, 6_000).unwrap(),
        &random_data[30_000..36_000]
    );
}

#[test]
fn test_crc32_corruption_and_fail_closed_validation() {
    let corpus = build_realistic_markdown_latex_corpus();
    let raw = corpus.as_bytes();
    let valid = CompressedBsrcWriter::compress_bytes(raw, DEFAULT_BLOCK_SIZE_BYTES).unwrap();

    // 1. Truncated header.
    assert!(matches!(
        CompressedBsrcReader::from_bytes(valid[..10].to_vec()),
        Err(BsrcCompressError::TruncatedData { .. })
    ));

    // 2. Bad magic.
    let mut bad_magic = valid.clone();
    bad_magic[4] = b'X';
    assert!(matches!(
        CompressedBsrcReader::from_bytes(bad_magic),
        Err(BsrcCompressError::InvalidMagic(_))
    ));

    // 3. Unsupported version.
    let mut bad_ver = valid.clone();
    bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
    let new_crc = crc32(&bad_ver[..44]);
    bad_ver[44..48].copy_from_slice(&new_crc.to_le_bytes());
    assert!(matches!(
        CompressedBsrcReader::from_bytes(bad_ver),
        Err(BsrcCompressError::UnsupportedVersion(2))
    ));

    // 4. Unsupported flags.
    let mut bad_flags = valid.clone();
    bad_flags[28..32].copy_from_slice(&1u32.to_le_bytes());
    let new_crc = crc32(&bad_flags[..44]);
    bad_flags[44..48].copy_from_slice(&new_crc.to_le_bytes());
    assert!(matches!(
        CompressedBsrcReader::from_bytes(bad_flags),
        Err(BsrcCompressError::UnsupportedFlags(1))
    ));

    // 5. Header CRC32 mismatch.
    let mut bad_hcrc = valid.clone();
    bad_hcrc[44] ^= 0x01;
    assert!(matches!(
        CompressedBsrcReader::from_bytes(bad_hcrc),
        Err(BsrcCompressError::HeaderCrcMismatch { .. })
    ));

    // 6. Truncated block table.
    assert!(matches!(
        CompressedBsrcReader::from_bytes(valid[..valid.len() - 4].to_vec()),
        Err(BsrcCompressError::TruncatedData { .. })
    ));

    // 7. Trailing extra bytes.
    let mut trailing = valid.clone();
    trailing.push(0x00);
    assert!(matches!(
        CompressedBsrcReader::from_bytes(trailing),
        Err(BsrcCompressError::MalformedBlockTable(_))
    ));

    // 8. Unsupported codec in block index entry.
    let reader = CompressedBsrcReader::from_bytes(valid.clone()).unwrap();
    let idx_off = reader.header().index_offset as usize;
    let mut bad_codec = valid.clone();
    bad_codec[idx_off + 20] = 99;
    assert!(matches!(
        CompressedBsrcReader::from_bytes(bad_codec),
        Err(BsrcCompressError::UnsupportedCodec(99))
    ));

    // 9. Block CRC32 mismatch (corrupt stored CRC in block 0 index entry).
    let mut bad_bcrc = valid.clone();
    bad_bcrc[idx_off + 16] ^= 0x80;
    let bad_bcrc_reader = CompressedBsrcReader::from_bytes(bad_bcrc).unwrap();
    assert!(matches!(
        bad_bcrc_reader.read_span(0, 64),
        Err(BsrcCompressError::BlockCrcMismatch { block_index: 0, .. })
    ));

    // 10. Block CRC32 mismatch on Stored block payload corruption.
    let rand_bytes = generate_prng_bytes(4096, 42);
    let mut stored_valid =
        CompressedBsrcWriter::compress_bytes(&rand_bytes, DEFAULT_BLOCK_SIZE_BYTES).unwrap();
    stored_valid[BSRCZ_HEADER_LEN + 100] ^= 0x40;
    let stored_reader = CompressedBsrcReader::from_bytes(stored_valid).unwrap();
    assert!(matches!(
        stored_reader.read_span(0, 200),
        Err(BsrcCompressError::BlockCrcMismatch { block_index: 0, .. })
    ));

    // 11. Out-of-bounds span requests.
    let total = reader.total_uncompressed_len();
    assert!(matches!(
        reader.read_span(total, 1),
        Err(BsrcCompressError::SpanOutOfBounds { .. })
    ));
    assert!(matches!(
        reader.read_span(total + 1, 0),
        Err(BsrcCompressError::SpanOutOfBounds { .. })
    ));
    assert!(matches!(
        reader.read_span(u64::MAX, 10),
        Err(BsrcCompressError::SpanOutOfBounds { .. })
    ));

    // 12. Invalid writer block sizes.
    assert!(matches!(
        CompressedBsrcWriter::with_block_size(0),
        Err(BsrcCompressError::InvalidBlockSize(0))
    ));
    assert!(matches!(
        CompressedBsrcWriter::with_block_size(MAX_BLOCK_SIZE_BYTES + 1),
        Err(BsrcCompressError::InvalidBlockSize(_))
    ));

    // 13. Non-zero reserved bytes in block entry.
    let mut bad_res = valid.clone();
    bad_res[idx_off + 21] = 1;
    assert!(matches!(
        CompressedBsrcReader::from_bytes(bad_res),
        Err(BsrcCompressError::MalformedBlockTable(_))
    ));
    assert_eq!(BSRCZ_BLOCK_ENTRY_LEN, 24);
    assert_eq!(&valid[..8], &BSRCZ_MAGIC);
}

#[test]
fn test_unified_bsrc_view_compressed_and_legacy_fallback() {
    let text = "Hello Babelea!\nDeterministic verbatim sidecar with UTF-8: 日本語テスト.\n".repeat(40);
    let raw = text.as_bytes();

    // 1. BSRCZ compressed view.
    let compressed =
        CompressedBsrcWriter::compress_bytes(raw, DEFAULT_BLOCK_SIZE_BYTES).unwrap();
    let v_comp = UnifiedBsrcView::from_bytes(compressed).unwrap();
    assert!(v_comp.is_compressed());
    assert!(v_comp.stats().is_some());
    assert_eq!(v_comp.total_len(), raw.len() as u64);
    assert_eq!(v_comp.read_all().unwrap(), raw);
    assert_eq!(v_comp.read_str_span(0, 14).unwrap(), "Hello Babelea!");

    // 2. Legacy canonical BsrcStore (`BSRC\x00\x01\x00\x00`) via temp file.
    let tmp_path = std::env::temp_dir().join(format!(
        "babelea_unified_legacy_{}.bsrc",
        std::process::id()
    ));
    BsrcStore::write(&tmp_path, &text).unwrap();
    let legacy_bsrc_bytes = std::fs::read(&tmp_path).unwrap();
    let _ = std::fs::remove_file(&tmp_path);

    let v_legacy = UnifiedBsrcView::from_bytes(legacy_bsrc_bytes.clone()).unwrap();
    assert!(!v_legacy.is_compressed());
    assert!(v_legacy.stats().is_none());
    assert_eq!(v_legacy.total_len(), raw.len() as u64);
    assert_eq!(v_legacy.read_all().unwrap(), raw);
    assert_eq!(v_legacy.read_str_span(0, 14).unwrap(), "Hello Babelea!");

    // 3. Corrupted legacy BSRC must fail closed.
    let mut bad_legacy = legacy_bsrc_bytes;
    let last = bad_legacy.len() - 1;
    bad_legacy[last] ^= 0xFF;
    assert!(matches!(
        UnifiedBsrcView::from_bytes(bad_legacy),
        Err(BsrcCompressError::LegacyFormatError(_))
    ));

    // 4. Legacy raw headerless uncompressed bytes.
    let v_raw = UnifiedBsrcView::from_bytes(raw.to_vec()).unwrap();
    assert!(!v_raw.is_compressed());
    assert_eq!(v_raw.total_len(), raw.len() as u64);
    assert_eq!(v_raw.read_span(6, 7).unwrap(), b"Babelea");
    assert!(matches!(
        v_raw.read_span(raw.len() as u64, 1),
        Err(BsrcCompressError::SpanOutOfBounds { .. })
    ));

    // 5. Legacy BSRM media sidecar.
    let media_bytes = BsrcStore::to_media_bytes(&[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);
    let v_media = UnifiedBsrcView::from_bytes(media_bytes).unwrap();
    assert!(!v_media.is_compressed());
    assert_eq!(v_media.read_span(0, 4).unwrap(), &[0x89, 0x50, 0x4E, 0x47]);
}

#[test]
fn test_determinism_across_runs_and_chunking_boundaries() {
    let corpus = build_realistic_markdown_latex_corpus();
    let raw = corpus.as_bytes();

    let baseline = CompressedBsrcWriter::compress_bytes(raw, DEFAULT_BLOCK_SIZE_BYTES).unwrap();
    let second_run = CompressedBsrcWriter::compress_bytes(raw, DEFAULT_BLOCK_SIZE_BYTES).unwrap();
    assert_eq!(baseline, second_run, "must be 100% deterministic across runs");

    // Different streaming chunk sizes must produce byte-for-byte identical output.
    for chunk_size in [1usize, 7, 113, 4096, 32_767, 32_768, 50_000] {
        let mut writer = CompressedBsrcWriter::with_block_size(DEFAULT_BLOCK_SIZE_BYTES).unwrap();
        for chunk in raw.chunks(chunk_size) {
            writer.write(chunk);
        }
        let streamed = writer.finish();
        assert_eq!(
            baseline, streamed,
            "chunk_size={chunk_size} produced non-identical bytes"
        );
    }
}

#[test]
fn test_compression_ratio_benchmark_markdown_latex_corpus() {
    let corpus = build_realistic_markdown_latex_corpus();
    let raw = corpus.as_bytes();

    for &block_size in &[DEFAULT_BLOCK_SIZE_BYTES, BLOCK_SIZE_64K_BYTES] {
        let compressed = CompressedBsrcWriter::compress_bytes(raw, block_size).unwrap();
        let reader = CompressedBsrcReader::from_bytes(compressed).unwrap();
        reader.verify_all_blocks().unwrap();
        assert_eq!(reader.read_all().unwrap(), raw);

        let stats = reader.stats();
        println!(
            "BSRCZ benchmark (block_size={}B): raw={}B, compressed={}B, blocks={} ({} deflated, {} stored), ratio={:.4}x",
            block_size,
            stats.total_uncompressed_len,
            stats.total_compressed_len,
            stats.block_count,
            stats.compressed_blocks,
            stats.stored_blocks,
            stats.compression_ratio
        );
        assert!(
            stats.compression_ratio <= 0.45,
            "expected compression ratio <= 0.45x for block_size={block_size}, got {:.4}x",
            stats.compression_ratio
        );
    }
}

/// Helper to build a raw 48-byte BSRCZ header with a valid header CRC-32.
fn build_bsrcz_header(
    block_size_bytes: u32,
    total_uncompressed_len: u64,
    block_count: u32,
    flags: u32,
    index_offset: u64,
    reserved: u32,
) -> Vec<u8> {
    let mut hdr = Vec::with_capacity(BSRCZ_HEADER_LEN);
    hdr.extend_from_slice(&BSRCZ_MAGIC);
    hdr.extend_from_slice(&1u32.to_le_bytes()); // version
    hdr.extend_from_slice(&block_size_bytes.to_le_bytes());
    hdr.extend_from_slice(&total_uncompressed_len.to_le_bytes());
    hdr.extend_from_slice(&block_count.to_le_bytes());
    hdr.extend_from_slice(&flags.to_le_bytes());
    hdr.extend_from_slice(&index_offset.to_le_bytes());
    hdr.extend_from_slice(&reserved.to_le_bytes());
    let hcrc = crc32(&hdr[..44]);
    hdr.extend_from_slice(&hcrc.to_le_bytes());
    assert_eq!(hdr.len(), BSRCZ_HEADER_LEN);
    hdr
}

#[test]
fn test_adversarial_malformed_headers_no_oom_or_panic() {
    // 1. Huge block_count = u32::MAX in a tiny 48-byte buffer must NEVER trigger OOM.
    let huge_blocks = build_bsrcz_header(
        MAX_BLOCK_SIZE_BYTES,
        u64::from(u32::MAX) * u64::from(MAX_BLOCK_SIZE_BYTES),
        u32::MAX,
        0,
        BSRCZ_HEADER_LEN as u64,
        0,
    );
    assert!(matches!(
        CompressedBsrcReader::from_bytes(huge_blocks),
        Err(
            BsrcCompressError::TruncatedData { .. }
                | BsrcCompressError::MalformedBlockTable(_)
        )
    ));

    // 2. Huge total_uncompressed_len = u64::MAX with block_count = 0.
    let huge_uncomp = build_bsrcz_header(
        DEFAULT_BLOCK_SIZE_BYTES,
        u64::MAX,
        0,
        0,
        BSRCZ_HEADER_LEN as u64,
        0,
    );
    assert!(matches!(
        CompressedBsrcReader::from_bytes(huge_uncomp),
        Err(BsrcCompressError::MalformedBlockTable(_))
    ));

    // 3. index_offset = u64::MAX (overflows usize on 32-bit, out of bounds on 64-bit).
    let huge_idx_off = build_bsrcz_header(DEFAULT_BLOCK_SIZE_BYTES, 0, 0, 0, u64::MAX, 0);
    assert!(matches!(
        CompressedBsrcReader::from_bytes(huge_idx_off),
        Err(BsrcCompressError::MalformedBlockTable(_))
    ));

    // 4. index_offset < BSRCZ_HEADER_LEN.
    let small_idx_off = build_bsrcz_header(DEFAULT_BLOCK_SIZE_BYTES, 0, 0, 0, 16, 0);
    assert!(matches!(
        CompressedBsrcReader::from_bytes(small_idx_off),
        Err(BsrcCompressError::MalformedBlockTable(_))
    ));

    // 5. Non-zero header reserved field with valid header CRC-32.
    let bad_reserved =
        build_bsrcz_header(DEFAULT_BLOCK_SIZE_BYTES, 0, 0, 0, BSRCZ_HEADER_LEN as u64, 1);
    assert!(matches!(
        CompressedBsrcReader::from_bytes(bad_reserved),
        Err(BsrcCompressError::MalformedBlockTable(_))
    ));

    // 6. Gap between header and index_offset for empty 0-block container.
    let mut gap_empty =
        build_bsrcz_header(DEFAULT_BLOCK_SIZE_BYTES, 0, 0, 0, (BSRCZ_HEADER_LEN + 16) as u64, 0);
    gap_empty.extend_from_slice(&[0u8; 16]);
    assert!(matches!(
        CompressedBsrcReader::from_bytes(gap_empty),
        Err(BsrcCompressError::MalformedBlockTable(_))
    ));

    // 7. RawDeflateFixedHuffman block with zero compressed_len must be rejected up front.
    let mut zero_deflate = build_bsrcz_header(
        DEFAULT_BLOCK_SIZE_BYTES,
        1024,
        1,
        0,
        BSRCZ_HEADER_LEN as u64,
        0,
    );
    zero_deflate.extend_from_slice(&(BSRCZ_HEADER_LEN as u64).to_le_bytes()); // compressed_offset
    zero_deflate.extend_from_slice(&0u32.to_le_bytes()); // compressed_len = 0 (invalid)
    zero_deflate.extend_from_slice(&1024u32.to_le_bytes()); // uncompressed_len
    zero_deflate.extend_from_slice(&0u32.to_le_bytes()); // block_crc32
    zero_deflate.push(BlockCodec::RawDeflateFixedHuffman as u8);
    zero_deflate.extend_from_slice(&[0u8; 3]);
    assert!(matches!(
        CompressedBsrcReader::from_bytes(zero_deflate),
        Err(BsrcCompressError::MalformedBlockTable(_))
    ));

    // 8. Stored block with compressed_len != uncompressed_len must be rejected.
    let mut bad_stored = build_bsrcz_header(
        DEFAULT_BLOCK_SIZE_BYTES,
        100,
        1,
        0,
        (BSRCZ_HEADER_LEN + 50) as u64,
        0,
    );
    bad_stored.extend_from_slice(&[0u8; 50]);
    bad_stored.extend_from_slice(&(BSRCZ_HEADER_LEN as u64).to_le_bytes());
    bad_stored.extend_from_slice(&50u32.to_le_bytes()); // != 100
    bad_stored.extend_from_slice(&100u32.to_le_bytes());
    bad_stored.extend_from_slice(&0u32.to_le_bytes());
    bad_stored.push(BlockCodec::Stored as u8);
    bad_stored.extend_from_slice(&[0u8; 3]);
    assert!(matches!(
        CompressedBsrcReader::from_bytes(bad_stored),
        Err(BsrcCompressError::MalformedBlockTable(_))
    ));
}

#[test]
fn test_oversized_span_allocation_fails_closed_without_panic() {
    // Construct a compact (~53 KiB) structurally valid BSRCZ container whose
    // declared total_uncompressed_len is 2049 * 1 MiB (> 2 GiB, i.e., > i32::MAX),
    // reproducing the 32-bit/wasm32 allocation boundary from Devin Review #147.1.
    let block_count: u32 = 2049;
    let block_size: u32 = MAX_BLOCK_SIZE_BYTES;
    let total_uncompressed_len = u64::from(block_count) * u64::from(block_size);
    assert!(total_uncompressed_len > i32::MAX as u64);

    let payload_per_block: [u8; 2] = [0x03, 0x00];
    let index_offset = BSRCZ_HEADER_LEN as u64 + u64::from(block_count) * 2;
    let mut container = build_bsrcz_header(
        block_size,
        total_uncompressed_len,
        block_count,
        0,
        index_offset,
        0,
    );
    for _ in 0..block_count {
        container.extend_from_slice(&payload_per_block);
    }
    for i in 0..block_count {
        let off = BSRCZ_HEADER_LEN as u64 + u64::from(i) * 2;
        container.extend_from_slice(&off.to_le_bytes());
        container.extend_from_slice(&2u32.to_le_bytes());
        container.extend_from_slice(&block_size.to_le_bytes());
        container.extend_from_slice(&0u32.to_le_bytes());
        container.push(BlockCodec::RawDeflateFixedHuffman as u8);
        container.extend_from_slice(&[0u8; 3]);
    }

    let reader = CompressedBsrcReader::from_bytes(container).unwrap();
    assert_eq!(reader.total_uncompressed_len(), total_uncompressed_len);
    assert_eq!(reader.block_count(), block_count as usize);

    // On 32-bit targets (wasm32), read_all() itself must return AllocationLimitExceeded.
    #[cfg(target_pointer_width = "32")]
    {
        assert!(matches!(
            reader.read_all(),
            Err(BsrcCompressError::AllocationLimitExceeded { requested })
                if requested == total_uncompressed_len
        ));
    }

    // On any architecture (32-bit or 64-bit), enforcing the 32-bit isize::MAX cap
    // via read_span_bounded fails closed before allocating or decompressing.
    let req_len = total_uncompressed_len as usize;
    assert!(matches!(
        reader.read_span_bounded(0, req_len, i32::MAX as usize),
        Err(BsrcCompressError::AllocationLimitExceeded { requested })
            if requested == total_uncompressed_len
    ));

    // Empty spans always succeed even with a 0-byte allocation cap.
    assert_eq!(reader.read_span_bounded(0, 0, 0).unwrap(), b"");

    // Arithmetic boundary: touched_block_range on the final byte of the >2 GiB container.
    assert_eq!(
        reader
            .touched_block_range(total_uncompressed_len - 1, 1)
            .unwrap(),
        Some((block_count as usize - 1)..=(block_count as usize - 1))
    );
    assert!(matches!(
        reader.touched_block_range(total_uncompressed_len, 1),
        Err(BsrcCompressError::SpanOutOfBounds { .. })
    ));
}
