//! Phase 21 Worker 1 (Issue #162):
//! `.bpack` v2 & `BPACKZ` Infinite Context extension section wire tests (`Tag 21..=24`),
//! 16-byte `InfiniteSectionHeader` (`BINF` v1) CRC-32 framing, legacy v1/v2 backward-compatible
//! zero-copy readers, `BuildOptions` integration, and fail-closed adversarial corruption checks.

use babelea::atomize::SentenceAtomizer;
use babelea::bpack::{
    attach_framed_infinite_sections_to_bpack, attach_infinite_sections_to_bpack, compile_to_bytes,
    compile_to_bytes_v1, compile_to_bytes_with_infinite, compile_to_bytes_with_source_and_infinite,
    encode_infinite_section, write_bpack_with_infinite, BitemporalEpochWindow, Bpack, BuildOptions,
    InfiniteBuildOptions, InfiniteSectionBuilder, InfiniteSectionHeader, InfiniteSectionTag,
    PagedBpackEdgeView, ALL_INFINITE_SECTION_TAGS, BPACK_VERSION, INFINITE_SECTION_HEADER_BYTES,
    TAG_BITEMPORAL_EPOCH, TAG_POLAR_QJL_INDEX, TAG_SUFFIX_AUTOMATON, TAG_SUMMARY_DAG,
};
use babelea::bpack_compress::{
    compress_bpack, compress_bpack_bytes_with_report, decompress_bpack, decompress_bpack_bytes,
    inspect_bpackz_infinite_tags, inspect_bpackz_report, open_bpack_auto, open_bpack_auto_bytes,
    section_tag_name, BpackCompressError,
};
use babelea::bpack_infinite_wire::{
    crc32_ieee, decode_infinite_section, infinite_section_tag_name, is_infinite_section_tag,
    validate_infinite_section_envelope, BitemporalEpochSectionView, PolarQjlSectionView,
    SuffixAutomatonSectionView, SummaryDagSectionView, DEFAULT_BITEMPORAL_INVALID_AT,
    DEFAULT_BITEMPORAL_VALID_FROM, INFINITE_SECTION_MAGIC, INFINITE_SECTION_VERSION,
};
use babelea::fact::fnv1a;
use babelea::index::Index;
use babelea::ingest::ingest_with_title;
use babelea::store::Store;
use babelea::tokenizer::paged_backing::{VirtualByteFetcher, PagedCacheBacking, PAGE_SIZE};
use babelea::tokenizer::{O200kTokenizer, Tokenizer};
use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_temp_path(stem: &str, ext: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("babelea_p21_w08_{pid}_{seq}_{stem}.{ext}"))
}

fn build_multi_domain_corpus() -> (Store, Index, O200kTokenizer, String) {
    let tok = O200kTokenizer::default();
    let atom = SentenceAtomizer;
    let mut store = Store::new();
    let mut index = Index::new();
    let mut full_source = String::new();

    let docs = [
        (
            "infinite-dag",
            "Lossless Summary DAG Architecture",
            "# Summary Hierarchy\n\
             Deterministic skeleton nodes summarize multi-session transcripts without invoking any generative model. \
             Each summary node stores a lossless byte-offset pointer and an eight-byte SHA-256 prefix commitment to the source span. \
             Isolated sub-context expansion verifies the commitment fail-closed before materializing verbatim source lines.",
        ),
        (
            "bitemporal-muc",
            "Bi-Temporal Epoch Validity and MUC Supersession",
            "# Epoch Transitions\n\
             Every atomic fact carries a half-open interaction epoch interval [valid_from, invalid_at) in monotonic turn coordinates. \
             When the difference-logic solver extracts a minimal unsatisfiable core, older conflicting premises transition invalid_at to the active epoch. \
             Historical time-travel audits evaluate exact state at any past epoch without mutating immutable base packs.",
        ),
        (
            "polar-qjl",
            "PolarQuant and 1-Bit QJL Subspace Index",
            "# Isotropic Rotation\n\
             SplitMix64 sign flips paired with a fast Walsh-Hadamard transform isotropize feature vectors in O(d log d) integer operations. \
             Three-bit recursive polar angle quantization eliminates per-block floating-point scale overhead. \
             One-bit quantized Johnson-Lindenstrauss residual sketches remove inner-product bias via hardware popcount.",
        ),
        (
            "suffix-drafter",
            "Dual-Index Suffix Speculative Drafter",
            "# Speculative Tree Grafting\n\
             The corpus suffix automaton proposes low-entropy continuation trees directly over packed twenty-four-bit token arenas. \
             Active epoch filters mask out invalidated API identifiers and quarantined L0Staging spans before grafting onto MTP branches.",
        ),
    ];

    for rev in 0..3u32 {
        for (idx, &(pack_name, title, body)) in docs.iter().enumerate() {
            let doc_title = format!("{title} (Epoch {})", rev + 1);
            let doc_text = format!(
                "{body} Epoch {} checkpoint {} records verified CRC-32 wire framing.\n",
                rev + 1,
                100 + rev * 10 + idx as u32
            );
            full_source.push_str(&doc_text);
            ingest_with_title(
                &mut store,
                &mut index,
                &atom,
                &tok,
                &doc_text,
                &doc_title,
                pack_name,
                20_500 + i64::from(rev) * 5 + idx as i64,
            );
        }
    }

    (store, index, tok, full_source)
}

/// Deterministic SplitMix64 generator for realistic high-entropy quantized bitpack payloads.
fn splitmix64_bytes(seed: u64, byte_len: usize) -> Vec<u8> {
    let mut state = seed;
    let mut out = Vec::with_capacity(byte_len);
    while out.len() < byte_len {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        for &b in &z.to_le_bytes() {
            if out.len() < byte_len {
                out.push(b);
            }
        }
    }
    out
}

/// Recomputes outer `.bpack` v2 header + payload FNV-1a checksums on a raw buffer so tests can
/// isolate inner `Tag 21..=24` fail-closed envelope checks from outer `.bpack` FNV-1a checks.
fn recompute_outer_bpack_v2_checksums(buf: &mut [u8]) {
    let num_sections = u32::from_le_bytes(buf[32..36].try_into().unwrap()) as usize;
    let dir_end = 64 + num_sections * 24;

    let mut hdr_hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in &buf[0..48] {
        hdr_hash ^= u64::from(b);
        hdr_hash = hdr_hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &b in &(buf.len() as u64).to_le_bytes() {
        hdr_hash ^= u64::from(b);
        hdr_hash = hdr_hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &b in &buf[64..dir_end] {
        hdr_hash ^= u64::from(b);
        hdr_hash = hdr_hash.wrapping_mul(0x0000_0100_0000_01b3);
    }

    let mut pay_hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in &buf[dir_end..] {
        pay_hash ^= u64::from(b);
        pay_hash = pay_hash.wrapping_mul(0x0000_0100_0000_01b3);
    }

    buf[48..56].copy_from_slice(&hdr_hash.to_le_bytes());
    buf[56..64].copy_from_slice(&pay_hash.to_le_bytes());
}

/// Recomputes legacy `.bpack` v1 full-file FNV-1a checksum (`buf[0..48] + buf[64..]`).
fn recompute_outer_bpack_v1_checksum(buf: &mut [u8]) {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in &buf[0..48] {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &b in &buf[64..] {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    buf[48..56].copy_from_slice(&hash.to_le_bytes());
}

/// Locates a section entry `(dir_entry_offset, section_offset, section_length)` in a raw `.bpack`.
fn find_raw_section_entry(buf: &[u8], target_tag: u32) -> Option<(usize, usize, usize)> {
    let num_sections = u32::from_le_bytes(buf[32..36].try_into().unwrap()) as usize;
    for i in 0..num_sections {
        let base = 64 + i * 24;
        let tag = u32::from_le_bytes(buf[base..base + 4].try_into().unwrap());
        if tag == target_tag {
            let off = u64::from_le_bytes(buf[base + 8..base + 16].try_into().unwrap()) as usize;
            let len = u64::from_le_bytes(buf[base + 16..base + 24].try_into().unwrap()) as usize;
            return Some((base, off, len));
        }
    }
    None
}

#[test]
fn canonical_tags_and_16b_binf_envelope_layout() {
    assert_eq!(TAG_SUMMARY_DAG, 21);
    assert_eq!(TAG_BITEMPORAL_EPOCH, 22);
    assert_eq!(TAG_POLAR_QJL_INDEX, 23);
    assert_eq!(TAG_SUFFIX_AUTOMATON, 24);
    assert_eq!(ALL_INFINITE_SECTION_TAGS, [21, 22, 23, 24]);
    assert_eq!(INFINITE_SECTION_HEADER_BYTES, 16);
    assert_eq!(std::mem::size_of::<InfiniteSectionHeader>(), 16);

    // IEEE 802.3 standard check vector: CRC-32("123456789") == 0xCBF43926.
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

    for tag in 0..=30u32 {
        let expected = (21..=24).contains(&tag);
        assert_eq!(is_infinite_section_tag(tag), expected);
        assert_eq!(InfiniteSectionTag::from_u32(tag).is_some(), expected);
        assert_eq!(infinite_section_tag_name(tag).is_some(), expected);
    }

    assert_eq!(section_tag_name(TAG_SUMMARY_DAG), "SUMMARY_DAG");
    assert_eq!(section_tag_name(TAG_BITEMPORAL_EPOCH), "BITEMPORAL_EPOCH");
    assert_eq!(section_tag_name(TAG_POLAR_QJL_INDEX), "POLAR_QJL_INDEX");
    assert_eq!(section_tag_name(TAG_SUFFIX_AUTOMATON), "SUFFIX_AUTOMATON");

    let payload = b"123456789";
    let framed =
        encode_infinite_section(TAG_POLAR_QJL_INDEX, 0x05A3, 4096, payload).expect("encode");
    assert_eq!(framed.len(), 16 + payload.len());
    assert_eq!(&framed[0..4], &INFINITE_SECTION_MAGIC);
    assert_eq!(framed[4], INFINITE_SECTION_VERSION);
    assert_eq!(framed[5], 23u8);
    assert_eq!(u16::from_le_bytes([framed[6], framed[7]]), 0x05A3);
    assert_eq!(
        u32::from_le_bytes([framed[8], framed[9], framed[10], framed[11]]),
        4096
    );
    assert_eq!(
        u32::from_le_bytes([framed[12], framed[13], framed[14], framed[15]]),
        0xCBF4_3926
    );
    assert_eq!(&framed[16..], payload);

    let view = decode_infinite_section(TAG_POLAR_QJL_INDEX, &framed).expect("decode");
    assert_eq!(view.tag(), InfiniteSectionTag::PolarQjlIndex);
    assert_eq!(view.tag_u32(), TAG_POLAR_QJL_INDEX);
    assert_eq!(view.flags(), 0x05A3);
    assert_eq!(view.record_count(), 4096);
    assert_eq!(view.payload_crc32(), 0xCBF4_3926);
    assert_eq!(view.payload(), payload);
    assert_eq!(view.raw_section(), framed.as_slice());
}

#[test]
fn legacy_v1_and_v2_backward_compatibility_zero_copy_defaults() {
    let (store, index, tok, _src) = build_multi_domain_corpus();
    let raw_v1 = compile_to_bytes_v1(&store, &index, &tok, &BuildOptions::default());
    let raw_v2 = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());

    let p_v1 = unique_temp_path("legacy_v1", "bpack");
    let p_v2 = unique_temp_path("legacy_v2", "bpack");
    let p_v2_z = unique_temp_path("legacy_v2", "bpackz");
    fs::write(&p_v1, &raw_v1).unwrap();
    fs::write(&p_v2, &raw_v2).unwrap();
    let comp_v2 = compress_bpack(&raw_v2).expect("compress legacy v2");
    fs::write(&p_v2_z, &comp_v2).unwrap();

    let packs = [
        Bpack::from_bytes(raw_v1.clone()).expect("v1 from_bytes"),
        Bpack::open(&p_v1).expect("v1 mmap open"),
        open_bpack_auto(&p_v1).expect("v1 auto open"),
        Bpack::from_bytes(raw_v2.clone()).expect("v2 from_bytes"),
        Bpack::open(&p_v2).expect("v2 mmap open"),
        open_bpack_auto(&p_v2).expect("v2 auto open"),
        open_bpack_auto(&p_v2_z).expect("v2 BPACKZ auto open"),
    ];

    let _ = fs::remove_file(&p_v1);
    let _ = fs::remove_file(&p_v2);
    let _ = fs::remove_file(&p_v2_z);

    for pack in &packs {
        pack.verify_integrity().expect("legacy integrity");
        assert!(!pack.has_summary_dag());
        assert!(!pack.has_bitemporal_epoch());
        assert!(!pack.has_polar_qjl_index());
        assert!(!pack.has_polar_qjl());
        assert!(!pack.has_suffix_automaton());
        for tag in ALL_INFINITE_SECTION_TAGS {
            assert!(!pack.has_infinite_section(tag));
            assert!(pack.infinite_section_view(tag).is_none());
        }

        assert!(pack.summary_dag_section().is_empty());
        assert!(pack.bitemporal_epoch_section().is_empty());
        assert!(pack.polar_qjl_section().is_empty());
        assert!(pack.polar_qjl_index_section().is_empty());
        assert!(pack.suffix_automaton_section().is_empty());

        assert!(pack.summary_dag_payload().is_empty());
        assert!(pack.bitemporal_epoch_payload().is_empty());
        assert!(pack.polar_qjl_payload().is_empty());
        assert!(pack.suffix_automaton_payload().is_empty());

        assert!(pack.summary_dag_view().is_none());
        assert!(pack.bitemporal_epoch_view().is_none());
        assert!(pack.polar_qjl_view().is_none());
        assert!(pack.suffix_automaton_view().is_none());

        // Every fact in a legacy v1 or v2 pack transparently resolves to `[0, u32::MAX)`.
        assert!(pack.num_facts() > 0);
        for dense_id in 0..pack.num_facts() {
            let win = pack
                .fact_bitemporal_window_or_default(dense_id)
                .expect("in-bounds fact window");
            assert_eq!(win.valid_from, DEFAULT_BITEMPORAL_VALID_FROM);
            assert_eq!(win.invalid_at, DEFAULT_BITEMPORAL_INVALID_AT);
            assert!(win.is_active_at(0));
            assert!(win.is_active_at(1_000_000));
            assert!(win.is_active_at(u32::MAX - 1));
        }
        assert!(pack
            .fact_bitemporal_window_or_default(pack.num_facts())
            .is_none());
    }

    // Empty attachment over v2 is a deterministic no-op reproducing exact v2 bytes.
    let no_op = attach_infinite_sections_to_bpack(&raw_v2, &[]).expect("empty attach");
    assert_eq!(no_op, raw_v2);
    assert_eq!(
        inspect_bpackz_infinite_tags(&comp_v2).expect("inspect legacy bpackz"),
        Vec::<u32>::new()
    );
}

#[test]
fn attach_and_build_options_all_four_tags_and_bpackz_bit_exact_roundtrip() {
    let (store, index, tok, full_source) = build_multi_domain_corpus();
    let mut facets = HashMap::new();
    facets.insert("infinite-dag".to_string(), 3);
    facets.insert("bitemporal-muc".to_string(), 7);
    let base_opts = BuildOptions {
        pack_facets: facets.clone(),
    };
    let base_v2 = compile_to_bytes(&store, &index, &tok, &base_opts);
    let base_pack = Bpack::from_bytes(base_v2.clone()).expect("base v2");
    let n_facts = base_pack.num_facts();
    assert!(n_facts >= 24);

    // 1. Construct realistic payloads for Tags 21..=24 (including > 64 KiB multi-chunk payloads).
    let mut dag_payload = Vec::with_capacity(8_192);
    for node_id in 0..128u32 {
        dag_payload.extend_from_slice(b"SDAGNODE");
        dag_payload.extend_from_slice(&node_id.to_le_bytes());
        dag_payload.extend_from_slice(&(node_id * 64).to_le_bytes());
        dag_payload.extend_from_slice(&0xCAFE_BABE_1234_5678u64.to_le_bytes());
    }
    let dag_framed =
        encode_infinite_section(TAG_SUMMARY_DAG, 0x0007, 128, &dag_payload).expect("frame 21");

    // Tag 22: dense 8-byte `(valid_from, invalid_at)` table across all `n_facts`.
    let mut epoch_payload = Vec::with_capacity((n_facts as usize) * 8);
    for dense_id in 0..n_facts {
        let valid_from = dense_id % 5;
        let invalid_at = if dense_id % 3 == 0 {
            valid_from + 10
        } else {
            u32::MAX
        };
        epoch_payload.extend_from_slice(&valid_from.to_le_bytes());
        epoch_payload.extend_from_slice(&invalid_at.to_le_bytes());
    }
    let epoch_framed =
        encode_infinite_section(TAG_BITEMPORAL_EPOCH, 0x0001, n_facts, &epoch_payload)
            .expect("frame 22");

    // Tag 23: > 64 KiB high-entropy PolarQuant + 1-bit QJL bitpack (exercises CODEC_RAW in BPACKZ).
    let polar_payload = splitmix64_bytes(0x2026_1217_0023_BEEF, 82_000);
    let polar_framed =
        encode_infinite_section(TAG_POLAR_QJL_INDEX, 0x0301, 1024, &polar_payload)
            .expect("frame 23");

    // Tag 24: > 64 KiB structured suffix automaton transitions (exercises multi-chunk CODEC_DEFLATE_FIXED).
    let mut suffix_payload = Vec::with_capacity(98_304);
    for st in 0..6_144u32 {
        suffix_payload.extend_from_slice(&st.to_le_bytes());
        suffix_payload.extend_from_slice(&(st.saturating_sub(1)).to_le_bytes());
        suffix_payload.extend_from_slice(&(st * 3).to_le_bytes());
        suffix_payload.extend_from_slice(&0x00AA_55FFu32.to_le_bytes());
    }
    let suffix_framed =
        encode_infinite_section(TAG_SUFFIX_AUTOMATON, 0x0040, 6_144, &suffix_payload)
            .expect("frame 24");

    // 2. Verify canonical byte-for-byte determinism across all construction paths!
    let attached_asc = attach_infinite_sections_to_bpack(
        &base_v2,
        &[
            (TAG_SUMMARY_DAG, &dag_framed),
            (TAG_BITEMPORAL_EPOCH, &epoch_framed),
            (TAG_POLAR_QJL_INDEX, &polar_framed),
            (TAG_SUFFIX_AUTOMATON, &suffix_framed),
        ],
    )
    .expect("attach ascending");

    let attached_shuffled = attach_infinite_sections_to_bpack(
        &base_v2,
        &[
            (TAG_SUFFIX_AUTOMATON, &suffix_framed),
            (TAG_BITEMPORAL_EPOCH, &epoch_framed),
            (TAG_SUMMARY_DAG, &dag_framed),
            (TAG_POLAR_QJL_INDEX, &polar_framed),
        ],
    )
    .expect("attach shuffled");
    assert_eq!(
        attached_asc, attached_shuffled,
        "section attachment order must canonicalize deterministically"
    );

    let inf_opts = BuildOptions {
        pack_facets: facets,
    }
    .with_summary_dag(dag_framed.clone())
    .with_bitemporal_epoch(epoch_framed.clone())
    .with_polar_qjl_index(polar_framed.clone())
    .with_suffix_automaton(suffix_framed.clone());
    assert!(inf_opts.has_any_infinite_sections());

    let compiled_direct =
        compile_to_bytes_with_infinite(&store, &index, &tok, &inf_opts).expect("compile infinite");
    assert_eq!(
        compiled_direct, attached_asc,
        "BuildOptions infinite compile must match attach_infinite_sections_to_bpack bit-for-bit"
    );

    let mut builder = InfiniteSectionBuilder::new();
    builder
        .add_payload(TAG_SUMMARY_DAG, 0x0007, 128, &dag_payload)
        .unwrap()
        .add_payload(TAG_BITEMPORAL_EPOCH, 0x0001, n_facts, &epoch_payload)
        .unwrap()
        .add_payload(TAG_POLAR_QJL_INDEX, 0x0301, 1024, &polar_payload)
        .unwrap()
        .add_payload(TAG_SUFFIX_AUTOMATON, 0x0040, 6_144, &suffix_payload)
        .unwrap();
    let built_via_builder = builder.attach_to_bpack(&base_v2).expect("builder attach");
    assert_eq!(built_via_builder, attached_asc);

    // Also verify compile_to_bytes_with_source_and_infinite preserves both TAG_SPAN_SCOPE and Tags 21..=24.
    let with_src =
        compile_to_bytes_with_source_and_infinite(&store, &index, &tok, &inf_opts, &full_source)
            .expect("compile with source + infinite");
    let pack_with_src = Bpack::from_bytes(with_src).expect("open pack_with_src");
    assert!(pack_with_src.has_span_scope());
    assert_eq!(pack_with_src.summary_dag_payload(), dag_payload.as_slice());

    // 3. Compress with BPACKZ, inspect report, and verify exact bit-for-bit decompression!
    let (compressed, report) =
        compress_bpack_bytes_with_report(&attached_asc).expect("compress infinite .bpack");
    assert_eq!(
        compress_bpack(&attached_asc).expect("compress_bpack alias"),
        compressed
    );
    assert_eq!(
        inspect_bpackz_infinite_tags(&compressed).expect("inspect infinite tags"),
        vec![21, 22, 23, 24]
    );
    assert_eq!(
        inspect_bpackz_report(&compressed).expect("inspect report"),
        report
    );

    let inf_stats = report.infinite_section_stats();
    assert_eq!(inf_stats.len(), 4);
    assert_eq!(inf_stats[0].tag, TAG_SUMMARY_DAG);
    assert_eq!(inf_stats[0].name, "SUMMARY_DAG");
    assert_eq!(inf_stats[0].raw_bytes, dag_framed.len());
    assert_eq!(inf_stats[1].tag, TAG_BITEMPORAL_EPOCH);
    assert_eq!(inf_stats[1].name, "BITEMPORAL_EPOCH");
    assert_eq!(inf_stats[1].raw_bytes, epoch_framed.len());
    assert_eq!(inf_stats[2].tag, TAG_POLAR_QJL_INDEX);
    assert_eq!(inf_stats[2].name, "POLAR_QJL_INDEX");
    assert_eq!(inf_stats[2].raw_bytes, polar_framed.len());
    assert!(
        inf_stats[2].chunk_count >= 2 && inf_stats[2].raw_chunks >= 1,
        "high-entropy PolarQuant+QJL multi-chunk section should fall back to CODEC_RAW"
    );
    assert_eq!(inf_stats[3].tag, TAG_SUFFIX_AUTOMATON);
    assert_eq!(inf_stats[3].name, "SUFFIX_AUTOMATON");
    assert_eq!(inf_stats[3].raw_bytes, suffix_framed.len());
    assert!(
        inf_stats[3].chunk_count >= 2 && inf_stats[3].deflate_chunks >= 2,
        "structured SuffixAutomaton multi-chunk section should compress via CODEC_DEFLATE_FIXED"
    );

    let decompressed = decompress_bpack(&compressed).expect("decompress_bpack");
    assert_eq!(decompressed.len(), attached_asc.len());
    assert_eq!(
        decompressed, attached_asc,
        "BPACKZ roundtrip with Tags 21..=24 must be bit-for-bit identical"
    );
    assert_eq!(fnv1a(&decompressed), fnv1a(&attached_asc));
    assert_eq!(crc32_ieee(&decompressed), crc32_ieee(&attached_asc));

    // Also verify uncompressed pass-through on decompress_bpack_bytes with Tags 21..=24.
    assert_eq!(
        decompress_bpack_bytes(&attached_asc).expect("passthrough attached_asc"),
        attached_asc
    );

    // 4. Persist both uncompressed `.bpack` and compressed `.bpackz` to disk and verify zero-copy readers!
    let raw_path = unique_temp_path("infinite_v2", "bpack");
    let comp_path = unique_temp_path("infinite_v2", "bpackz");
    let written_len =
        write_bpack_with_infinite(&raw_path, &store, &index, &tok, &inf_opts).expect("write");
    assert_eq!(written_len, attached_asc.len());
    fs::write(&comp_path, &compressed).expect("write bpackz");

    let opened_variants = [
        Bpack::from_bytes(attached_asc.clone()).expect("from_bytes"),
        Bpack::open(&raw_path).expect("mmap open"),
        open_bpack_auto(&raw_path).expect("auto open raw"),
        open_bpack_auto(&comp_path).expect("auto open bpackz"),
        open_bpack_auto_bytes(compressed).expect("auto open bpackz bytes"),
    ];
    let _ = fs::remove_file(&raw_path);
    let _ = fs::remove_file(&comp_path);

    for pack in &opened_variants {
        assert_eq!(pack.version(), BPACK_VERSION);
        pack.verify_integrity().expect("verify_integrity");

        assert!(pack.has_summary_dag());
        assert!(pack.has_bitemporal_epoch());
        assert!(pack.has_polar_qjl_index());
        assert!(pack.has_polar_qjl());
        assert!(pack.has_suffix_automaton());
        for tag in ALL_INFINITE_SECTION_TAGS {
            assert!(pack.has_infinite_section(tag));
        }

        assert_eq!(pack.summary_dag_section(), dag_framed.as_slice());
        assert_eq!(pack.bitemporal_epoch_section(), epoch_framed.as_slice());
        assert_eq!(pack.polar_qjl_section(), polar_framed.as_slice());
        assert_eq!(pack.polar_qjl_index_section(), polar_framed.as_slice());
        assert_eq!(pack.suffix_automaton_section(), suffix_framed.as_slice());

        assert_eq!(pack.summary_dag_payload(), dag_payload.as_slice());
        assert_eq!(pack.bitemporal_epoch_payload(), epoch_payload.as_slice());
        assert_eq!(pack.polar_qjl_payload(), polar_payload.as_slice());
        assert_eq!(pack.suffix_automaton_payload(), suffix_payload.as_slice());

        let v21 = SummaryDagSectionView::from_bpack(pack).expect("view 21");
        assert_eq!(v21.flags(), 0x0007);
        assert_eq!(v21.record_count(), 128);
        assert_eq!(v21.payload(), dag_payload.as_slice());

        let v22 = BitemporalEpochSectionView::from_bpack(pack).expect("view 22");
        assert_eq!(v22.flags(), 0x0001);
        assert_eq!(v22.record_count(), n_facts);

        let v23 = PolarQjlSectionView::from_bpack(pack).expect("view 23");
        assert_eq!(v23.flags(), 0x0301);
        assert_eq!(v23.record_count(), 1024);
        assert_eq!(v23.payload(), polar_payload.as_slice());

        let v24 = SuffixAutomatonSectionView::from_bpack(pack).expect("view 24");
        assert_eq!(v24.flags(), 0x0040);
        assert_eq!(v24.record_count(), 6_144);
        assert_eq!(v24.payload(), suffix_payload.as_slice());

        // Verify per-fact bi-temporal window lookup from Tag 22.
        for dense_id in 0..n_facts {
            let expected_from = dense_id % 5;
            let expected_invalid = if dense_id % 3 == 0 {
                expected_from + 10
            } else {
                u32::MAX
            };
            assert_eq!(
                pack.fact_bitemporal_window_or_default(dense_id),
                Some(BitemporalEpochWindow {
                    valid_from: expected_from,
                    invalid_at: expected_invalid,
                })
            );
        }

        // Verify core Block-Max WAND retrieval and token decoding are 100% unchanged vs base_pack!
        for q in [
            "SHA-256 commitment lossless summary DAG",
            "Walsh-Hadamard PolarQuant Johnson-Lindenstrauss popcount",
            "suffix automaton twenty-four-bit token arenas L0Staging",
        ] {
            let q_toks = tok.encode_text(q);
            let (hits_base, stats_base) =
                base_pack.search_block_max_wand(&q_toks, None, None, 10);
            let (hits_ext, stats_ext) = pack.search_block_max_wand(&q_toks, None, None, 10);
            assert!(!hits_base.is_empty());
            assert_eq!(stats_base, stats_ext);
            assert_eq!(hits_base.len(), hits_ext.len());
            for (hb, he) in hits_base.iter().zip(hits_ext.iter()) {
                assert_eq!(hb.dense_id, he.dense_id);
                assert_eq!(hb.fact_id, he.fact_id);
                assert_eq!(hb.score.to_bits(), he.score.to_bits());
            }
        }
    }
}

#[test]
fn unframed_payload_auto_wrapping_and_incremental_replacement() {
    let (store, index, tok, _) = build_multi_domain_corpus();
    let base_v2 = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());

    // Passing unframed raw payload bytes auto-wraps in a canonical 16B `BINF` v1 envelope.
    let step1 = attach_infinite_sections_to_bpack(
        &base_v2,
        &[(TAG_SUMMARY_DAG, b"raw-unframed-dag-v1")],
    )
    .expect("auto-wrap tag 21");
    let p1 = Bpack::from_bytes(step1.clone()).expect("open step1");
    assert!(p1.has_summary_dag());
    assert!(!p1.has_suffix_automaton());
    assert_eq!(p1.summary_dag_payload(), b"raw-unframed-dag-v1");
    assert_eq!(
        p1.summary_dag_section().len(),
        INFINITE_SECTION_HEADER_BYTES + b"raw-unframed-dag-v1".len()
    );
    assert_eq!(&p1.summary_dag_section()[0..4], b"BINF");

    // Incremental attachment replaces TAG_SUMMARY_DAG in place and adds TAG_SUFFIX_AUTOMATON.
    let step2 = attach_infinite_sections_to_bpack(
        &step1,
        &[
            (TAG_SUMMARY_DAG, b"raw-unframed-dag-v2-updated"),
            (TAG_SUFFIX_AUTOMATON, b""), // zero-byte payload (16B header only) is valid!
        ],
    )
    .expect("incremental update");
    let p2 = Bpack::from_bytes(step2).expect("open step2");
    assert_eq!(p2.summary_dag_payload(), b"raw-unframed-dag-v2-updated");
    assert!(p2.has_suffix_automaton());
    assert_eq!(
        p2.suffix_automaton_section().len(),
        INFINITE_SECTION_HEADER_BYTES
    );
    assert!(p2.suffix_automaton_payload().is_empty());

    // `attach_framed_infinite_sections_to_bpack` strictly rejects unframed raw bytes.
    let err = attach_framed_infinite_sections_to_bpack(
        &base_v2,
        &[(TAG_SUMMARY_DAG, b"unframed-payload")],
    )
    .expect_err("strict framed attach must reject unframed bytes");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
}

#[test]
fn corrupt_or_truncated_infinite_sections_fail_closed_across_bpack_and_bpackz() {
    let (store, index, tok, _) = build_multi_domain_corpus();
    let base_v2 = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let base_v1 = compile_to_bytes_v1(&store, &index, &tok, &BuildOptions::default());

    // 1. Attachment builder rejects v1 packs, out-of-range tags, duplicate tags, and corrupt BINF inputs.
    assert_eq!(
        attach_infinite_sections_to_bpack(&base_v1, &[(TAG_SUMMARY_DAG, b"x")])
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
    for bad_tag in [0u32, 1, 15, 19, 20, 25, 99, u32::MAX] {
        assert_eq!(
            attach_infinite_sections_to_bpack(&base_v2, &[(bad_tag, b"x")])
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            encode_infinite_section(bad_tag, 0, 0, b"x")
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
    }
    assert_eq!(
        attach_infinite_sections_to_bpack(
            &base_v2,
            &[(TAG_SUMMARY_DAG, b"a"), (TAG_SUMMARY_DAG, b"b")]
        )
        .unwrap_err()
        .kind(),
        io::ErrorKind::InvalidData
    );
    // Truncated BINF-prefixed input (< 16 bytes) must NOT be silently wrapped!
    assert_eq!(
        attach_infinite_sections_to_bpack(&base_v2, &[(TAG_SUMMARY_DAG, b"BINF\x01")])
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
    // Wrong tag inside BINF header passed to BuildOptions compile must fail closed!
    let wrong_tag_framed =
        encode_infinite_section(TAG_BITEMPORAL_EPOCH, 0, 1, b"epoch").expect("encode 22");
    let bad_opts = InfiniteBuildOptions::new().with_summary_dag(wrong_tag_framed);
    assert_eq!(
        compile_to_bytes_with_infinite(&store, &index, &tok, &bad_opts)
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );

    let base_n_facts = Bpack::from_bytes(base_v2.clone()).unwrap().num_facts();
    let valid_epoch_bytes = vec![0u8; (base_n_facts as usize) * 8];

    // Build a valid 4-tag .bpack v2 image to mutate adversarially.
    let valid_ext = attach_infinite_sections_to_bpack(
        &base_v2,
        &[
            (
                TAG_SUMMARY_DAG,
                &encode_infinite_section(TAG_SUMMARY_DAG, 0, 3, b"dag-alpha-beta").unwrap(),
            ),
            (
                TAG_BITEMPORAL_EPOCH,
                &encode_infinite_section(
                    TAG_BITEMPORAL_EPOCH,
                    0,
                    base_n_facts,
                    &valid_epoch_bytes,
                )
                .unwrap(),
            ),
            (
                TAG_POLAR_QJL_INDEX,
                &encode_infinite_section(TAG_POLAR_QJL_INDEX, 0, 4, b"polar-qjl-bits").unwrap(),
            ),
            (
                TAG_SUFFIX_AUTOMATON,
                &encode_infinite_section(TAG_SUFFIX_AUTOMATON, 0, 8, b"suffix-states").unwrap(),
            ),
        ],
    )
    .expect("valid 4-tag bpack");

    // Helper: assert that a mutated .bpack buffer (even with freshly forged outer v2 checksums!)
    // is rejected fail-closed by `Bpack::from_bytes`, `Bpack::open`, `compress_bpack`, and `open_bpack_auto`.
    let assert_rejected_everywhere = |mutated: Vec<u8>, label: &str| {
        let err_mem = Bpack::from_bytes(mutated.clone())
            .err()
            .unwrap_or_else(|| panic!("{label}: Bpack::from_bytes must reject"));
        assert_eq!(
            err_mem.kind(),
            io::ErrorKind::InvalidData,
            "{label}: expected InvalidData, got {err_mem:?}"
        );

        assert!(
            matches!(
                compress_bpack(&mutated),
                Err(BpackCompressError::InvalidBpack(_))
            ),
            "{label}: compress_bpack must reject invalid Tag 21..=24 envelope"
        );
        assert!(
            matches!(
                decompress_bpack(&mutated),
                Err(BpackCompressError::InvalidBpack(_))
            ),
            "{label}: decompress_bpack passthrough must reject"
        );

        let disk_path = unique_temp_path(label, "bpack");
        fs::write(&disk_path, &mutated).unwrap();
        let err_mmap = Bpack::open(&disk_path)
            .err()
            .unwrap_or_else(|| panic!("{label}: Bpack::open must reject"));
        assert_eq!(err_mmap.kind(), io::ErrorKind::InvalidData);
        assert!(
            open_bpack_auto(&disk_path).is_err(),
            "{label}: open_bpack_auto must reject"
        );
        let _ = fs::remove_file(&disk_path);
    };

    // 2a. Bad magic in Tag 21 (`b"BINX"` instead of `b"BINF"`), with recomputed outer v2 checksums.
    {
        let mut bad = valid_ext.clone();
        let (_, off, _) = find_raw_section_entry(&bad, TAG_SUMMARY_DAG).unwrap();
        bad[off + 3] = b'X';
        recompute_outer_bpack_v2_checksums(&mut bad);
        assert_rejected_everywhere(bad, "bad_magic_tag21");
    }

    // 2b. Unsupported envelope version (`version = 2`) in Tag 22.
    {
        let mut bad = valid_ext.clone();
        let (_, off, _) = find_raw_section_entry(&bad, TAG_BITEMPORAL_EPOCH).unwrap();
        bad[off + 4] = 2;
        recompute_outer_bpack_v2_checksums(&mut bad);
        assert_rejected_everywhere(bad, "bad_version_tag22");
    }

    // 2c. Cross-tag mismatch (`tag_u8 = 24` inside Tag 23 directory slot).
    {
        let mut bad = valid_ext.clone();
        let (_, off, _) = find_raw_section_entry(&bad, TAG_POLAR_QJL_INDEX).unwrap();
        bad[off + 5] = TAG_SUFFIX_AUTOMATON as u8;
        recompute_outer_bpack_v2_checksums(&mut bad);
        assert_rejected_everywhere(bad, "cross_tag_mismatch_tag23");
    }

    // Helper for inner payload CRC-32 corruptions (where the 16B `BINF` header structure is
    // syntactically valid): lazy `Bpack::open` / `Bpack::from_bytes` skip full extension CRC
    // scans on open, while `Bpack::open_verified`, `verify_integrity`, `compress_bpack`,
    // `decompress_bpack`, and section payload/view getters fail closed without leaking bytes.
    let assert_lazy_crc_rejected_on_verify_and_access =
        |mutated: Vec<u8>, corrupt_tag: u32, label: &str| {
            assert!(
                matches!(
                    compress_bpack(&mutated),
                    Err(BpackCompressError::InvalidBpack(_))
                ),
                "{label}: compress_bpack must reject invalid Tag {corrupt_tag} payload CRC"
            );
            assert!(
                matches!(
                    decompress_bpack(&mutated),
                    Err(BpackCompressError::InvalidBpack(_))
                ),
                "{label}: decompress_bpack passthrough must reject invalid Tag {corrupt_tag} payload CRC"
            );

            let disk_path = unique_temp_path(label, "bpack");
            fs::write(&disk_path, &mutated).unwrap();
            assert_eq!(
                Bpack::open_verified(&disk_path).err().unwrap().kind(),
                io::ErrorKind::InvalidData,
                "{label}: Bpack::open_verified must reject corrupted extension CRC"
            );

            let lazy_mmap = Bpack::open(&disk_path).expect("lazy mmap open skips cold CRC scan");
            assert!(!lazy_mmap.is_infinite_section_crc_checked(corrupt_tag));
            assert_eq!(
                lazy_mmap
                    .try_infinite_section_view(corrupt_tag)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidData
            );
            assert_eq!(
                lazy_mmap
                    .try_infinite_section_payload(corrupt_tag)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidData
            );
            assert!(lazy_mmap.infinite_section_view(corrupt_tag).is_none());
            assert_eq!(
                lazy_mmap.verify_integrity().unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
            let _ = fs::remove_file(&disk_path);

            let lazy_mem = Bpack::from_bytes(mutated).expect("from_bytes validates header O(1)");
            assert!(!lazy_mem.is_infinite_section_crc_checked(corrupt_tag));
            assert_eq!(
                lazy_mem
                    .try_infinite_section_view(corrupt_tag)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidData
            );
            assert_eq!(
                lazy_mem.verify_integrity().unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
        };

    // 2d. 1-bit payload corruption inside Tag 24 (with recomputed outer v2 FNV-1a checksums!).
    {
        let mut bad = valid_ext.clone();
        let (_, off, len) = find_raw_section_entry(&bad, TAG_SUFFIX_AUTOMATON).unwrap();
        assert!(len > 16);
        bad[off + 16] ^= 0x01;
        recompute_outer_bpack_v2_checksums(&mut bad);
        assert_lazy_crc_rejected_on_verify_and_access(
            bad,
            TAG_SUFFIX_AUTOMATON,
            "payload_bitflip_tag24",
        );
    }

    // 2e. 1-bit CRC-32 header field corruption inside Tag 21.
    {
        let mut bad = valid_ext.clone();
        let (_, off, _) = find_raw_section_entry(&bad, TAG_SUMMARY_DAG).unwrap();
        bad[off + 12] ^= 0x80;
        recompute_outer_bpack_v2_checksums(&mut bad);
        assert_lazy_crc_rejected_on_verify_and_access(
            bad,
            TAG_SUMMARY_DAG,
            "crc_field_flip_tag21",
        );
    }

    // 2f. Truncated section directory length (`15` bytes < `16` bytes) on Tag 23.
    {
        let mut bad = valid_ext.clone();
        let (dir_off, _, _) = find_raw_section_entry(&bad, TAG_POLAR_QJL_INDEX).unwrap();
        bad[dir_off + 16..dir_off + 24].copy_from_slice(&15u64.to_le_bytes());
        recompute_outer_bpack_v2_checksums(&mut bad);

        // Also verify `PagedBpackEdgeView` (wasm32 4KiB paged view) rejects truncated Tag 23 on open!
        let hashes: Vec<u64> = bad.chunks(PAGE_SIZE).map(fnv1a).collect();
        let fetcher = VirtualByteFetcher::new(bad.clone());
        let paged_backing = PagedCacheBacking::with_wasm32_budget(fetcher, hashes).unwrap();
        let paged_err = match PagedBpackEdgeView::open(paged_backing) {
            Ok(_) => panic!("PagedBpackEdgeView must reject < 16B Tag 23"),
            Err(e) => e,
        };
        assert_eq!(paged_err.kind(), io::ErrorKind::InvalidData);

        assert_rejected_everywhere(bad, "truncated_15b_tag23");
    }

    // 2g. Zero-length section (`0` bytes) on Tag 22.
    {
        let mut bad = valid_ext.clone();
        let (dir_off, _, _) = find_raw_section_entry(&bad, TAG_BITEMPORAL_EPOCH).unwrap();
        bad[dir_off + 16..dir_off + 24].copy_from_slice(&0u64.to_le_bytes());
        recompute_outer_bpack_v2_checksums(&mut bad);
        assert_rejected_everywhere(bad, "zero_len_tag22");
    }

    // 2h. Out-of-bounds / overflowing section length (`u64::MAX`) on Tag 24.
    {
        let mut bad = valid_ext.clone();
        let (dir_off, _, _) = find_raw_section_entry(&bad, TAG_SUFFIX_AUTOMATON).unwrap();
        bad[dir_off + 16..dir_off + 24].copy_from_slice(&u64::MAX.to_le_bytes());
        recompute_outer_bpack_v2_checksums(&mut bad);
        assert_rejected_everywhere(bad, "overflow_u64_max_tag24");
    }

    // 2i. Forged `.bpack` v1 carrying a valid Tag 21 envelope -> rejected because Tags 21..=24 are v2-only!
    {
        let mut forged_v1 = base_v1;
        // Overwrite the last directory entry's tag (TAG_FACET_TABLE = 12) with TAG_SUMMARY_DAG = 21
        // and point it to a valid 16B BINF header appended at the end, then recompute v1 checksum.
        let valid_21 = encode_infinite_section(TAG_SUMMARY_DAG, 0, 0, b"").unwrap();
        let appended_off = forged_v1.len() as u64;
        forged_v1.extend_from_slice(&valid_21);
        let num_sec = u32::from_le_bytes(forged_v1[32..36].try_into().unwrap()) as usize;
        let last_dir = 64 + (num_sec - 1) * 24;
        forged_v1[last_dir..last_dir + 4].copy_from_slice(&TAG_SUMMARY_DAG.to_le_bytes());
        forged_v1[last_dir + 8..last_dir + 16].copy_from_slice(&appended_off.to_le_bytes());
        forged_v1[last_dir + 16..last_dir + 24]
            .copy_from_slice(&(valid_21.len() as u64).to_le_bytes());
        recompute_outer_bpack_v1_checksum(&mut forged_v1);
        assert_rejected_everywhere(forged_v1, "forged_v1_with_tag21");
    }

    // 2j. Direct unit checks on `validate_infinite_section_envelope`.
    let good = encode_infinite_section(TAG_SUMMARY_DAG, 0, 1, b"ok").unwrap();
    assert!(validate_infinite_section_envelope(TAG_SUMMARY_DAG, &good).is_ok());
    assert_eq!(
        validate_infinite_section_envelope(TAG_BITEMPORAL_EPOCH, &good)
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(
        validate_infinite_section_envelope(99, &good)
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
}

#[test]
fn forged_bpackz_wrapping_corrupt_infinite_section_fails_closed() {
    use babelea::bpack_compress::{
        BPACKZ_MAGIC, BPACKZ_VERSION, BPACK_FLAG_COMPRESSED_SECTIONS, CODEC_RAW,
        TAG_COMPRESSED_SECTION_TABLE,
    };

    let (store, index, tok, _) = build_multi_domain_corpus();
    let base_v2 = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let mut bad_bpack = attach_infinite_sections_to_bpack(
        &base_v2,
        &[(
            TAG_SUMMARY_DAG,
            &encode_infinite_section(TAG_SUMMARY_DAG, 0, 2, b"forged-bpackz-inner-dag").unwrap(),
        )],
    )
    .expect("attach valid tag 21");

    // Corrupt a payload byte inside TAG_SUMMARY_DAG and recompute outer .bpack v2 checksums.
    let (_, sec_off, _) = find_raw_section_entry(&bad_bpack, TAG_SUMMARY_DAG).unwrap();
    bad_bpack[sec_off + 16] ^= 0x42;
    recompute_outer_bpack_v2_checksums(&mut bad_bpack);

    // Manually wrap `bad_bpack` into a syntactically valid 1-entry CODEC_RAW BPACKZ container
    // with valid header_table_crc32, payload_crc32, raw_crc32, full_raw_crc32, and full_raw_fnv1a!
    let table_end = 64 + 40;
    let mut forged_bpackz = vec![0u8; table_end + bad_bpack.len()];
    forged_bpackz[0..9].copy_from_slice(&BPACKZ_MAGIC);
    forged_bpackz[9] = BPACKZ_VERSION;
    forged_bpackz[12..16].copy_from_slice(&BPACK_FLAG_COMPRESSED_SECTIONS.to_le_bytes());
    forged_bpackz[16..24].copy_from_slice(&(bad_bpack.len() as u64).to_le_bytes());
    forged_bpackz[24..28].copy_from_slice(&1u32.to_le_bytes());
    forged_bpackz[28..32].copy_from_slice(&TAG_COMPRESSED_SECTION_TABLE.to_le_bytes());
    forged_bpackz[32..40].copy_from_slice(&64u64.to_le_bytes());
    let full_crc = crc32_ieee(&bad_bpack);
    let full_fnv = fnv1a(&bad_bpack);
    forged_bpackz[40..44].copy_from_slice(&full_crc.to_le_bytes());
    forged_bpackz[48..56].copy_from_slice(&full_fnv.to_le_bytes());

    // Single CODEC_RAW entry covering `[0, bad_bpack.len())`.
    forged_bpackz[64..68].copy_from_slice(&0u32.to_le_bytes());
    forged_bpackz[68..72].copy_from_slice(&CODEC_RAW.to_le_bytes());
    forged_bpackz[72..80].copy_from_slice(&0u64.to_le_bytes());
    forged_bpackz[80..88].copy_from_slice(&(bad_bpack.len() as u64).to_le_bytes());
    forged_bpackz[88..96].copy_from_slice(&(table_end as u64).to_le_bytes());
    forged_bpackz[96..100].copy_from_slice(&(bad_bpack.len() as u32).to_le_bytes());
    forged_bpackz[100..104].copy_from_slice(&full_crc.to_le_bytes());
    forged_bpackz[table_end..].copy_from_slice(&bad_bpack);

    let pay_crc = crc32_ieee(&forged_bpackz[table_end..]);
    forged_bpackz[56..60].copy_from_slice(&pay_crc.to_le_bytes());
    let mut hdr_tbl = Vec::with_capacity(table_end - 4);
    hdr_tbl.extend_from_slice(&forged_bpackz[0..44]);
    hdr_tbl.extend_from_slice(&forged_bpackz[48..table_end]);
    let hdr_tbl_crc = crc32_ieee(&hdr_tbl);
    forged_bpackz[44..48].copy_from_slice(&hdr_tbl_crc.to_le_bytes());

    // Every BPACKZ reader and decompressor must fail closed with `InvalidBpack`!
    assert!(matches!(
        decompress_bpack(&forged_bpackz),
        Err(BpackCompressError::InvalidBpack(_))
    ));
    assert!(matches!(
        open_bpack_auto_bytes(forged_bpackz.clone()),
        Err(BpackCompressError::InvalidBpack(_))
    ));
    let p = unique_temp_path("forged_inner_tag21", "bpackz");
    fs::write(&p, &forged_bpackz).unwrap();
    let res = open_bpack_auto(&p);
    let _ = fs::remove_file(&p);
    assert!(matches!(res, Err(BpackCompressError::InvalidBpack(_))));
}

#[test]
fn mixed_legacy_v1_v2_and_infinite_shards_multi_shard_wand_and_merge_interop() {
    use babelea::bpack::{
        merge_bpacks_to_bytes, search_multi_shard_block_max_wand, write_bpack_with_source_and_infinite,
    };

    let tok = O200kTokenizer::default();
    let atom = SentenceAtomizer;

    // Shard 0: Legacy .bpack v1
    let mut s0 = Store::new();
    let mut i0 = Index::new();
    ingest_with_title(
        &mut s0,
        &mut i0,
        &atom,
        &tok,
        "Legacy shard zero indexes deterministic Raft quorum heartbeats.",
        "Shard 0 v1",
        "raft",
        20_000,
    );
    let p0 = Bpack::from_bytes(compile_to_bytes_v1(&s0, &i0, &tok, &BuildOptions::default()))
        .expect("v1 shard");

    // Shard 1: Legacy .bpack v2 (without Tags 21..=24)
    let mut s1 = Store::new();
    let mut i1 = Index::new();
    ingest_with_title(
        &mut s1,
        &mut i1,
        &atom,
        &tok,
        "Legacy shard one indexes Block-Max WAND separated skip tables.",
        "Shard 1 v2",
        "wand",
        20_001,
    );
    let p1 = Bpack::from_bytes(compile_to_bytes(&s1, &i1, &tok, &BuildOptions::default()))
        .expect("v2 shard");

    // Shard 2: Phase 21 .bpack v2 carrying Tags 21..=24 via BuildOptions::compile_with_infinite_sections
    let mut s2 = Store::new();
    let mut i2 = Index::new();
    let src2 = "Phase twenty-one shard two indexes PolarQuant residual popcount sketches.";
    ingest_with_title(&mut s2, &mut i2, &atom, &tok, src2, "Shard 2 ext", "polar", 20_002);
    let ext_bytes = BuildOptions::default()
        .compile_with_infinite_sections(
            &s2,
            &i2,
            &tok,
            &[
                (TAG_SUMMARY_DAG, b"dag-shard2"),
                (TAG_POLAR_QJL_INDEX, b"polar-shard2"),
            ],
        )
        .expect("compile_with_infinite_sections");
    let p2 = Bpack::from_bytes(ext_bytes).expect("ext shard");
    assert!(p2.has_summary_dag());
    assert!(p2.has_polar_qjl_index());
    assert!(!p2.has_bitemporal_epoch());
    assert!(!p2.has_suffix_automaton());

    // Also test write_bpack_with_source_and_infinite + PagedBpackEdgeView open on valid Tag 21..=24 pack.
    let disk_p2 = unique_temp_path("shard2_with_src", "bpack");
    let opts2 = BuildOptions::default()
        .with_summary_dag(b"dag-shard2".to_vec())
        .with_suffix_automaton(b"sam-shard2".to_vec());
    write_bpack_with_source_and_infinite(&disk_p2, &s2, &i2, &tok, &opts2, src2)
        .expect("write with source and infinite");
    let raw_disk_p2 = fs::read(&disk_p2).unwrap();
    let _ = fs::remove_file(&disk_p2);
    let page_hashes: Vec<u64> = raw_disk_p2.chunks(PAGE_SIZE).map(fnv1a).collect();
    let paged = PagedBpackEdgeView::open_with_wasm32_budget(
        VirtualByteFetcher::new(raw_disk_p2),
        page_hashes,
    )
    .expect("PagedBpackEdgeView open valid Tag 21+24 pack");
    assert_eq!(paged.num_facts(), p2.num_facts());

    // Multi-shard Block-Max WAND across [v1, legacy v2, Tag 21..=24 v2].
    let q_toks = tok.encode_text("Raft quorum Block-Max WAND PolarQuant popcount");
    let (hits, mstats) = search_multi_shard_block_max_wand(
        &[(&p0, None), (&p1, None), (&p2, None)],
        &q_toks,
        None,
        10,
    );
    assert_eq!(mstats.shards_evaluated, 3);
    assert_eq!(hits.len(), 3);

    // Default K-way merge across [v1, legacy v2, opaque Tag 21+23 v2] fails closed with
    // `Unsupported` so opaque shard-global extensions are NEVER silently dropped!
    let merge_err = merge_bpacks_to_bytes(
        &[(&p0, None), (&p1, None), (&p2, None)],
        &BuildOptions::default(),
    )
    .expect_err("default merge must fail closed rather than silently dropping Tags 21 & 23");
    assert_eq!(merge_err.kind(), io::ErrorKind::Unsupported);

    // Explicit opt-in `DropOpaqueWhenRemapped` allows merging when caller rebuilds opaque indexes.
    let merged_bytes = babelea::bpack::merge_bpacks_to_bytes_with_policy::<O200kTokenizer>(
        &[(&p0, None), (&p1, None), (&p2, None)],
        None,
        &BuildOptions::default(),
        babelea::bpack::OpaqueExtensionMergePolicy::DropOpaqueWhenRemapped,
    )
    .expect("opt-in merge dropping opaque extensions");
    let merged = Bpack::from_bytes(merged_bytes).expect("open merged");
    assert_eq!(
        merged.num_facts(),
        p0.num_facts() + p1.num_facts() + p2.num_facts()
    );
    assert!(!merged.has_summary_dag());
    assert!(!merged.has_polar_qjl_index());
    merged.verify_integrity().expect("merged integrity");
}

#[test]
fn devin_finding1_overlay_compaction_preserves_extensions_or_fails_closed_before_overwrite() {
    use babelea::bpack::{
        merge_bpacks, merge_bpacks_partitioned_with_tokenizer, OpaqueExtensionMergePolicy,
        Tombstone,
    };
    use babelea::OverlayEngine;

    let (store, index, tok, _) = build_multi_domain_corpus();
    let base_bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let base_pack = Bpack::from_bytes(base_bytes).unwrap();
    let n_facts = base_pack.num_facts();

    let mut epoch_payload = Vec::with_capacity((n_facts as usize) * 8);
    for d in 0..n_facts {
        let vf = 10 + d;
        let ia = 100 + d * 2;
        epoch_payload.extend_from_slice(&vf.to_le_bytes());
        epoch_payload.extend_from_slice(&ia.to_le_bytes());
    }
    let inf_opts = BuildOptions::default()
        .with_summary_dag(
            encode_infinite_section(TAG_SUMMARY_DAG, 0x11, 5, b"compaction-preserved-dag").unwrap(),
        )
        .with_bitemporal_epoch(
            encode_infinite_section(TAG_BITEMPORAL_EPOCH, 0x22, n_facts, &epoch_payload).unwrap(),
        )
        .with_polar_qjl_index(
            encode_infinite_section(TAG_POLAR_QJL_INDEX, 0x33, 9, b"compaction-preserved-polar")
                .unwrap(),
        )
        .with_suffix_automaton(
            encode_infinite_section(TAG_SUFFIX_AUTOMATON, 0x44, 12, b"compaction-preserved-sam")
                .unwrap(),
        );
    let ext_bytes = compile_to_bytes_with_infinite(&store, &index, &tok, &inf_opts).unwrap();

    // 1. Single-shard identity compaction via OverlayEngine::compact preserves ALL Tags 21..=24!
    let pack_path = unique_temp_path("compact_identity", "bpack");
    fs::write(&pack_path, &ext_bytes).unwrap();
    {
        let mut eng = OverlayEngine::open(&pack_path, None).expect("open OverlayEngine");
        eng.compact_to_path(&tok, &pack_path)
            .expect("single-shard identity compact must preserve Tags 21..=24");
    }
    let reopened = Bpack::open_verified(&pack_path).expect("reopen compacted pack");
    assert_eq!(reopened.num_facts(), n_facts);
    assert!(reopened.has_summary_dag());
    assert!(reopened.has_bitemporal_epoch());
    assert!(reopened.has_polar_qjl_index());
    assert!(reopened.has_suffix_automaton());
    assert_eq!(reopened.summary_dag_payload(), b"compaction-preserved-dag");
    assert_eq!(reopened.polar_qjl_payload(), b"compaction-preserved-polar");
    assert_eq!(reopened.suffix_automaton_payload(), b"compaction-preserved-sam");
    assert_eq!(reopened.summary_dag_view().unwrap().flags(), 0x11);
    assert_eq!(reopened.bitemporal_epoch_view().unwrap().flags(), 0x22);
    assert_eq!(reopened.polar_qjl_view().unwrap().flags(), 0x33);
    assert_eq!(reopened.suffix_automaton_view().unwrap().flags(), 0x44);
    for d in 0..n_facts {
        assert_eq!(
            reopened.fact_bitemporal_window(d),
            Some(BitemporalEpochWindow {
                valid_from: 10 + d,
                invalid_at: 100 + d * 2,
            })
        );
    }
    let _ = fs::remove_file(&pack_path);
    let _ = fs::remove_file(pack_path.with_extension("btomb"));
    let _ = fs::remove_file(pack_path.with_extension("bmanifest"));

    // 2. Tombstone deletion on a pack carrying opaque Tags 21/23/24 fails closed BEFORE overwriting!
    let guarded_dir = unique_temp_path("compact_guarded_dir", "d");
    fs::create_dir_all(&guarded_dir).unwrap();
    let guarded_path = guarded_dir.join("compact_guarded_tomb.bpack");
    let export_path = guarded_dir.join("standalone_export.bpack");
    fs::write(&guarded_path, &ext_bytes).unwrap();
    let before_bytes = fs::read(&guarded_path).unwrap();
    let opened_guard = Bpack::open(&guarded_path).unwrap();
    let mut tomb = Tombstone::new(n_facts);
    tomb.mark_dead(0);
    let err = merge_bpacks(
        &[(&opened_guard, Some(&tomb))],
        &guarded_path,
        &BuildOptions::default(),
    )
    .expect_err("tombstone merge on opaque tags must fail closed before writing");
    assert_eq!(err.kind(), io::ErrorKind::Unsupported);
    drop(opened_guard);
    assert_eq!(
        fs::read(&guarded_path).unwrap(),
        before_bytes,
        "source .bpack on disk must remain byte-for-byte untouched when merge fails closed"
    );

    // 3a. Exporting (`compact_to_path` to a *different* standalone `.bpack` path) with delta facts
    //     on an opaque-extension pack fails closed BEFORE creating `export_path`.
    // 3b. In-place store compaction (`compact_to_path` to the bound anchor `guarded_path`) preserves
    //     `guarded_path` byte-for-byte untouched while durably persisting delta facts via `.bmanifest`!
    {
        let mut eng = OverlayEngine::open(&guarded_path, None).expect("open guarded overlay");
        eng.upsert_fact(
            &tok,
            "Delta overlay ingestion adds a brand new post-index fact.",
            "delta-pack",
            None,
            vec![],
            None,
        )
        .expect("upsert delta fact");
        let export_err = eng
            .compact_to_path(&tok, &export_path)
            .expect_err("standalone export compact_to_path with delta facts + opaque tags must fail closed");
        assert_eq!(export_err.kind(), io::ErrorKind::Unsupported);
        assert!(!export_path.exists(), "failed export must not create target file");

        let stats = eng
            .compact_to_path(&tok, &guarded_path)
            .expect("in-place compact_to_path must preserve opaque base shard and persist delta via manifest");
        assert_eq!(stats.total_live, (n_facts as usize) + 1);
    }
    assert_eq!(
        fs::read(&guarded_path).unwrap(),
        before_bytes,
        "in-place OverlayEngine::compact_to_path must keep opaque base .bpack byte-for-byte untouched"
    );
    let reopened_guarded = OverlayEngine::open(&guarded_path, None).unwrap();
    assert_eq!(reopened_guarded.stats().total_live, (n_facts as usize) + 1);
    assert!(reopened_guarded.base().has_summary_dag());
    drop(reopened_guarded);
    let still_intact = Bpack::open_verified(&guarded_path).unwrap();
    assert!(still_intact.has_summary_dag());
    assert_eq!(
        still_intact.summary_dag_payload(),
        b"compaction-preserved-dag"
    );

    // 4. Size-capped multi-partition split also fails closed when opaque tags are present.
    let part_err = merge_bpacks_partitioned_with_tokenizer(
        &[(&still_intact, None)],
        4, // forces n_facts >= 24 to split into multiple partitions
        Some(&tok),
        &BuildOptions::default(),
    )
    .expect_err("multi-partition split must fail closed on opaque tags");
    assert_eq!(part_err.kind(), io::ErrorKind::Unsupported);

    // 5. Explicit DropOpaqueWhenRemapped drops 21/23/24 on tombstone compaction while STILL
    //    losslessly remapping TAG_BITEMPORAL_EPOCH (22)!
    let remapped_bytes = babelea::bpack::merge_bpacks_to_bytes_with_policy::<O200kTokenizer>(
        &[(&still_intact, Some(&tomb))],
        None,
        &BuildOptions::default(),
        OpaqueExtensionMergePolicy::DropOpaqueWhenRemapped,
    )
    .expect("opt-in tombstone merge remaps Tag 22 and drops opaque 21/23/24");
    let remapped_pack = Bpack::from_bytes(remapped_bytes).unwrap();
    remapped_pack.verify_integrity().unwrap();
    assert_eq!(remapped_pack.num_facts(), n_facts - 1);
    assert!(!remapped_pack.has_summary_dag());
    assert!(!remapped_pack.has_polar_qjl_index());
    assert!(!remapped_pack.has_suffix_automaton());
    assert!(remapped_pack.has_bitemporal_epoch());
    for new_d in 0..(n_facts - 1) {
        let old_d = new_d + 1;
        assert_eq!(
            remapped_pack.fact_bitemporal_window(new_d),
            Some(BitemporalEpochWindow {
                valid_from: 10 + old_d,
                invalid_at: 100 + old_d * 2,
            })
        );
    }

    let _ = fs::remove_dir_all(&guarded_dir);
}

#[test]
fn devin_finding1_bitemporal_epoch_tag22_remaps_across_mixed_merges_collisions_and_partitions() {
    use babelea::bpack::{
        merge_bpacks_partitioned_with_tokenizer, merge_bpacks_to_bytes, Tombstone,
    };
    use babelea::OverlayEngine;

    let tok = O200kTokenizer::default();
    let atom = SentenceAtomizer;

    // Shard A (older, has Tag 22): 2 facts ("alpha", "shared"). We will tombstone or supersede!
    let mut s_a = Store::new();
    let mut i_a = Index::new();
    ingest_with_title(
        &mut s_a,
        &mut i_a,
        &atom,
        &tok,
        "Alpha node maintains epoch ten consensus quorum. Shared service listens on port eighty.",
        "Shared Doc",
        "cluster",
        20_100,
    );
    let raw_a = compile_to_bytes(&s_a, &i_a, &tok, &BuildOptions::default());
    let bp_a_base = Bpack::from_bytes(raw_a.clone()).unwrap();
    assert_eq!(bp_a_base.num_facts(), 2);
    let mut fid_to_expected: HashMap<u64, BitemporalEpochWindow> = HashMap::new();
    let mut ep_a = Vec::new();
    for d in 0..bp_a_base.num_facts() {
        let fid = bp_a_base.fact_meta_v2(d).unwrap().fact_id_hash;
        let win = BitemporalEpochWindow {
            valid_from: 10 + d * 5,
            invalid_at: 50 + d * 5,
        };
        fid_to_expected.insert(fid, win);
        ep_a.extend_from_slice(&win.valid_from.to_le_bytes());
        ep_a.extend_from_slice(&win.invalid_at.to_le_bytes());
    }
    let bp_a = Bpack::from_bytes(
        attach_infinite_sections_to_bpack(&raw_a, &[(TAG_BITEMPORAL_EPOCH, &ep_a)]).unwrap(),
    )
    .unwrap();

    // Shard B (middle, legacy v2 WITHOUT Tag 22): 1 fact -> should receive default `[0, u32::MAX)`.
    let mut s_b = Store::new();
    let mut i_b = Index::new();
    ingest_with_title(
        &mut s_b,
        &mut i_b,
        &atom,
        &tok,
        "Legacy beta storage node operates without explicit epoch metadata.",
        "Shard B",
        "cluster",
        20_101,
    );
    let bp_b =
        Bpack::from_bytes(compile_to_bytes(&s_b, &i_b, &tok, &BuildOptions::default())).unwrap();
    assert_eq!(bp_b.num_facts(), 1);
    let fid_b = bp_b.fact_meta_v2(0).unwrap().fact_id_hash;
    fid_to_expected.insert(fid_b, BitemporalEpochWindow::default());

    // Shard C (newest, has Tag 22): re-states "Shared service listens on port eighty." (same FactId!)
    // with a newer window `[200, u32::MAX)`, plus adds "Gamma gateway enforces TLS."
    let mut s_c = Store::new();
    let mut i_c = Index::new();
    ingest_with_title(
        &mut s_c,
        &mut i_c,
        &atom,
        &tok,
        "Shared service listens on port eighty. Gamma gateway enforces strict mutual TLS.",
        "Shared Doc",
        "cluster",
        20_102,
    );
    let raw_c = compile_to_bytes(&s_c, &i_c, &tok, &BuildOptions::default());
    let bp_c_base = Bpack::from_bytes(raw_c.clone()).unwrap();
    assert_eq!(bp_c_base.num_facts(), 2);
    let mut ep_c = Vec::new();
    for d in 0..bp_c_base.num_facts() {
        let fid = bp_c_base.fact_meta_v2(d).unwrap().fact_id_hash;
        let win = BitemporalEpochWindow {
            valid_from: 200 + d * 10,
            invalid_at: u32::MAX,
        };
        // Newer Shard C overwrites any colliding FactId from Shard A!
        fid_to_expected.insert(fid, win);
        ep_c.extend_from_slice(&win.valid_from.to_le_bytes());
        ep_c.extend_from_slice(&win.invalid_at.to_le_bytes());
    }
    let bp_c = Bpack::from_bytes(
        attach_infinite_sections_to_bpack(
            &raw_c,
            &[(
                TAG_BITEMPORAL_EPOCH,
                &encode_infinite_section(TAG_BITEMPORAL_EPOCH, 0x05, 2, &ep_c).unwrap(),
            )],
        )
        .unwrap(),
    )
    .unwrap();

    // Tombstone the non-colliding fact in Shard A to exercise tombstone filtering simultaneously!
    let shared_fid = (0..2)
        .map(|d| bp_a.fact_meta_v2(d).unwrap().fact_id_hash)
        .find(|&fid| bp_c.contains_fact_id(fid))
        .expect("Shared service sentence must collide on FactId");
    let dead_d_in_a = (0..2)
        .find(|&d| bp_a.fact_meta_v2(d).unwrap().fact_id_hash != shared_fid)
        .unwrap();
    let removed_fid = bp_a.fact_meta_v2(dead_d_in_a).unwrap().fact_id_hash;
    fid_to_expected.remove(&removed_fid);
    let mut tomb_a = Tombstone::new(bp_a.num_facts());
    tomb_a.mark_dead(dead_d_in_a);

    let merged_bytes = merge_bpacks_to_bytes(
        &[(&bp_a, Some(&tomb_a)), (&bp_b, None), (&bp_c, None)],
        &BuildOptions::default(),
    )
    .expect("K-way merge with Tag 22 + legacy + tombstone + collision");
    let merged = Bpack::from_bytes(merged_bytes).unwrap();
    merged.verify_integrity().unwrap();
    assert_eq!(merged.num_facts(), 3);
    assert!(merged.has_bitemporal_epoch());
    assert_eq!(merged.bitemporal_epoch_view().unwrap().flags(), 0x05);
    assert_eq!(merged.bitemporal_epoch_view().unwrap().record_count(), 3);

    for d in 0..merged.num_facts() {
        let fid = merged.fact_meta_v2(d).unwrap().fact_id_hash;
        assert_eq!(
            merged.fact_bitemporal_window(d),
            Some(fid_to_expected[&fid]),
            "merged dense_id {d} window mismatch"
        );
    }

    // Partitioned merge (`max_facts_per_shard = 2` -> splits 3 surviving facts into 2 partitions)
    // must ALSO emit valid per-partition Tag 22 tables!
    let parts = merge_bpacks_partitioned_with_tokenizer(
        &[(&bp_a, Some(&tomb_a)), (&bp_b, None), (&bp_c, None)],
        2,
        Some(&tok),
        &BuildOptions::default(),
    )
    .expect("partitioned Tag 22 merge");
    assert_eq!(parts.len(), 2);
    let mut seen_across_parts = 0u32;
    for part_raw in parts {
        let p = Bpack::from_bytes(part_raw).unwrap();
        p.verify_integrity().unwrap();
        assert!(p.has_bitemporal_epoch());
        assert_eq!(p.bitemporal_epoch_view().unwrap().record_count(), p.num_facts());
        for d in 0..p.num_facts() {
            let fid = p.fact_meta_v2(d).unwrap().fact_id_hash;
            assert_eq!(p.fact_bitemporal_window(d), Some(fid_to_expected[&fid]));
            seen_across_parts += 1;
        }
    }
    assert_eq!(seen_across_parts, 3);

    // OverlayEngine::compact on a Tag-22-only pack WITH delta ingestion succeeds and fills `[0, u32::MAX)`
    // for new delta facts while preserving existing Tag-22 fact windows!
    let ov_path = unique_temp_path("overlay_tag22_delta", "bpack");
    fs::write(
        &ov_path,
        attach_infinite_sections_to_bpack(&raw_c, &[(TAG_BITEMPORAL_EPOCH, &ep_c)]).unwrap(),
    )
    .unwrap();
    {
        let mut eng = OverlayEngine::open(&ov_path, None).unwrap();
        eng.upsert_fact(
            &tok,
            "Delta omega node joins the cluster at open-ended default epoch.",
            "cluster",
            None,
            vec![],
            None,
        )
        .unwrap();
        eng.compact_to_path(&tok, &ov_path)
            .expect("OverlayEngine::compact_to_path must remap Tag 22 cleanly with new delta facts");
    }
    let compacted_ov = Bpack::open_verified(&ov_path).unwrap();
    assert_eq!(compacted_ov.num_facts(), 3);
    assert!(compacted_ov.has_bitemporal_epoch());
    for d in 0..compacted_ov.num_facts() {
        let fid = compacted_ov.fact_meta_v2(d).unwrap().fact_id_hash;
        let expected = fid_to_expected
            .get(&fid)
            .copied()
            .unwrap_or_else(BitemporalEpochWindow::default);
        assert_eq!(compacted_ov.fact_bitemporal_window(d), Some(expected));
    }
    let _ = fs::remove_file(&ov_path);
    let _ = fs::remove_file(ov_path.with_extension("btomb"));
    let _ = fs::remove_file(ov_path.with_extension("bmanifest"));
}

#[test]
fn devin_finding2_incomplete_bitemporal_epoch_table_fails_closed_and_never_defaults_missing_rows() {
    let tok = O200kTokenizer::default();
    let atom = SentenceAtomizer;
    let mut store = Store::new();
    let mut index = Index::new();
    ingest_with_title(
        &mut store,
        &mut index,
        &atom,
        &tok,
        "Fact zero runs first. Fact one runs second. Fact two runs third.",
        "Three Facts",
        "epoch-test",
        20_300,
    );
    let base_v2 = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let base_pack = Bpack::from_bytes(base_v2.clone()).unwrap();
    assert_eq!(base_pack.num_facts(), 3);

    // 1. Attaching a 2-row Tag 22 table (`record_count = 2`, 16B) to a 3-fact pack fails closed!
    let short_framed = encode_infinite_section(TAG_BITEMPORAL_EPOCH, 0, 2, &[0u8; 16]).unwrap();
    assert_eq!(
        attach_infinite_sections_to_bpack(&base_v2, &[(TAG_BITEMPORAL_EPOCH, &short_framed)])
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
    // Unframed 16B raw table on 3-fact pack -> rejected!
    assert_eq!(
        attach_infinite_sections_to_bpack(&base_v2, &[(TAG_BITEMPORAL_EPOCH, &[0u8; 16])])
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
    // Unframed 25B non-8B-multiple raw table -> rejected!
    assert_eq!(
        attach_infinite_sections_to_bpack(&base_v2, &[(TAG_BITEMPORAL_EPOCH, &[0u8; 25])])
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );

    // 2. Unframed 24B (`3 * 8`) raw table auto-sets `record_count = 3` and roundtrips cleanly!
    let mut raw_24 = Vec::with_capacity(24);
    for d in 0..3u32 {
        raw_24.extend_from_slice(&(d + 1).to_le_bytes());
        raw_24.extend_from_slice(&(d + 10).to_le_bytes());
    }
    let valid_3 =
        attach_infinite_sections_to_bpack(&base_v2, &[(TAG_BITEMPORAL_EPOCH, &raw_24)]).unwrap();
    let p_valid = Bpack::from_bytes(valid_3.clone()).unwrap();
    assert_eq!(p_valid.bitemporal_epoch_view().unwrap().record_count(), 3);
    for d in 0..3u32 {
        assert_eq!(
            p_valid.fact_bitemporal_window(d),
            Some(BitemporalEpochWindow {
                valid_from: d + 1,
                invalid_at: d + 10,
            })
        );
    }
    assert_eq!(p_valid.fact_bitemporal_window(3), None);

    // 3. Forged raw .bpack on disk where Tag 22 has `record_count = 2` & length `16 + 16 = 32`
    //    on a 3-fact pack (even with freshly recomputed outer v2 checksums!) must fail closed
    //    on `Bpack::from_bytes`, `Bpack::open`, `open_bpack_auto`, AND `PagedBpackEdgeView::open`!
    let mut forged_short = valid_3.clone();
    let (dir_off, sec_off, _) = find_raw_section_entry(&forged_short, TAG_BITEMPORAL_EPOCH).unwrap();
    forged_short[dir_off + 16..dir_off + 24].copy_from_slice(&32u64.to_le_bytes());
    let forged_hdr = InfiniteSectionHeader::new(TAG_BITEMPORAL_EPOCH, 0, 2, &raw_24[..16]).unwrap();
    forged_short[sec_off..sec_off + 16].copy_from_slice(&forged_hdr.to_bytes());
    recompute_outer_bpack_v2_checksums(&mut forged_short);

    assert_eq!(
        Bpack::from_bytes(forged_short.clone()).err().unwrap().kind(),
        io::ErrorKind::InvalidData
    );
    let p_short = unique_temp_path("forged_short_tag22", "bpack");
    fs::write(&p_short, &forged_short).unwrap();
    assert_eq!(
        Bpack::open(&p_short).err().unwrap().kind(),
        io::ErrorKind::InvalidData
    );
    assert!(open_bpack_auto(&p_short).is_err());
    let _ = fs::remove_file(&p_short);

    let hashes: Vec<u64> = forged_short.chunks(PAGE_SIZE).map(fnv1a).collect();
    let paged_res = PagedBpackEdgeView::open_with_wasm32_budget(
        VirtualByteFetcher::new(forged_short),
        hashes,
    );
    assert!(paged_res.is_err());

    // 4. Forged raw .bpack where Tag 22 has corrupted payload CRC-32: lazy `Bpack::open` succeeds,
    //    and `fact_bitemporal_window(d)` / `fact_bitemporal_window_or_default(d)` MUST return `None`
    //    (NEVER falling back to `[0, u32::MAX)`)!
    let mut corrupt_crc_22 = valid_3;
    let (_, off22, _) = find_raw_section_entry(&corrupt_crc_22, TAG_BITEMPORAL_EPOCH).unwrap();
    corrupt_crc_22[off22 + 16] ^= 0x55;
    recompute_outer_bpack_v2_checksums(&mut corrupt_crc_22);
    let p_corrupt22 = unique_temp_path("corrupt_crc_tag22", "bpack");
    fs::write(&p_corrupt22, &corrupt_crc_22).unwrap();
    let lazy_p22 = Bpack::open(&p_corrupt22).expect("lazy open skips Tag 22 payload scan");
    assert!(lazy_p22.has_bitemporal_epoch());
    for d in 0..3u32 {
        assert_eq!(
            lazy_p22.fact_bitemporal_window(d),
            None,
            "corrupted Tag 22 must return None, never default [0, u32::MAX)"
        );
        assert_eq!(lazy_p22.fact_bitemporal_window_or_default(d), None);
    }
    let _ = fs::remove_file(&p_corrupt22);
}

#[test]
fn devin_finding3_lazy_mmap_open_skips_extension_crc_scan_during_normal_keyword_queries() {
    let (store, index, tok, _) = build_multi_domain_corpus();
    let base_v2 = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let n_facts = Bpack::from_bytes(base_v2.clone()).unwrap().num_facts();

    let polar_82kb = splitmix64_bytes(0xDEAD_BEEF_CAFE_0023, 82_000);
    let sam_98kb = splitmix64_bytes(0xDEAD_BEEF_CAFE_0024, 98_304);
    let epoch_bytes = vec![0u8; (n_facts as usize) * 8];
    let ext_bpack = attach_infinite_sections_to_bpack(
        &base_v2,
        &[
            (TAG_SUMMARY_DAG, b"small-summary-dag"),
            (TAG_BITEMPORAL_EPOCH, &epoch_bytes),
            (TAG_POLAR_QJL_INDEX, &polar_82kb),
            (TAG_SUFFIX_AUTOMATON, &sam_98kb),
        ],
    )
    .unwrap();

    // 1. Valid pack on disk: `Bpack::open` + `search_block_max_wand` leaves ALL 4 extension
    //    CRC `OnceLock` slots completely cold/unchecked!
    let path = unique_temp_path("lazy_mmap_valid", "bpack");
    fs::write(&path, &ext_bpack).unwrap();
    let pack = Bpack::open(&path).expect("mmap open");
    for tag in ALL_INFINITE_SECTION_TAGS {
        assert!(
            !pack.is_infinite_section_crc_checked(tag),
            "tag {tag} must NOT be CRC-scanned during Bpack::open"
        );
    }

    let q_toks = tok.encode_text("Walsh-Hadamard PolarQuant Johnson-Lindenstrauss popcount");
    let (hits, _) = pack.search_block_max_wand(&q_toks, None, None, 5);
    assert!(!hits.is_empty());
    for tag in ALL_INFINITE_SECTION_TAGS {
        assert!(
            !pack.is_infinite_section_crc_checked(tag),
            "tag {tag} must remain cold/unscanned across normal Block-Max WAND keyword search"
        );
    }

    // Accessing ONLY Tag 21 checks ONLY Tag 21, leaving the 82 KB Tag 23 & 98 KB Tag 24 cold!
    assert_eq!(
        pack.try_summary_dag_payload().unwrap(),
        Some(b"small-summary-dag".as_slice())
    );
    assert!(pack.is_infinite_section_crc_checked(TAG_SUMMARY_DAG));
    assert!(!pack.is_infinite_section_crc_checked(TAG_BITEMPORAL_EPOCH));
    assert!(!pack.is_infinite_section_crc_checked(TAG_POLAR_QJL_INDEX));
    assert!(!pack.is_infinite_section_crc_checked(TAG_SUFFIX_AUTOMATON));
    drop(pack);
    let _ = fs::remove_file(&path);

    // 2. Corrupt a deep interior byte (+65,536) inside the 82 KB Tag 23 payload WITHOUT touching
    //    the 64B header, directory, or Tag 21: `Bpack::open` + keyword search + Tag 21 read all
    //    succeed cleanly, while Tag 23 access & `verify_integrity` fail closed!
    let mut deep_corrupt = ext_bpack;
    let (_, off23, len23) = find_raw_section_entry(&deep_corrupt, TAG_POLAR_QJL_INDEX).unwrap();
    assert!(len23 > 65_600);
    deep_corrupt[off23 + 65_536] ^= 0xFF;

    let corrupt_path = unique_temp_path("lazy_mmap_deep_corrupt", "bpack");
    fs::write(&corrupt_path, &deep_corrupt).unwrap();
    let lazy_pack = Bpack::open(&corrupt_path).expect("O(1) mmap open skips 82KB Tag 23 payload");
    let (hits2, _) = lazy_pack.search_block_max_wand(&q_toks, None, None, 5);
    assert_eq!(hits.len(), hits2.len());
    assert!(!lazy_pack.is_infinite_section_crc_checked(TAG_POLAR_QJL_INDEX));
    assert_eq!(
        lazy_pack.try_summary_dag_payload().unwrap(),
        Some(b"small-summary-dag".as_slice())
    );

    // Now access Tag 23 -> fails closed and never leaks corrupt bytes!
    assert_eq!(
        lazy_pack.try_polar_qjl_payload().unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    assert!(lazy_pack.is_infinite_section_crc_checked(TAG_POLAR_QJL_INDEX));
    assert!(lazy_pack.polar_qjl_payload().is_empty());
    assert!(lazy_pack.polar_qjl_section().is_empty());
    assert!(lazy_pack.polar_qjl_view().is_none());
    assert_eq!(
        lazy_pack.verify_integrity().unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    drop(lazy_pack);
    assert!(Bpack::open_verified(&corrupt_path).is_err());
    let _ = fs::remove_file(&corrupt_path);
}

#[test]
fn devin_round2_auto_compact_treats_opaque_base_as_boundary_and_persists_manifest() {
    use babelea::ingest::biba_manifest::BmanifestV3;
    use babelea::overlay::manifest_path_for;
    use babelea::OverlayEngine;

    let tok = O200kTokenizer::default();
    let atom = SentenceAtomizer;

    // 1. Build an exact 8-fact base .bpack carrying opaque TAG_SUMMARY_DAG (21) (plus 23 & 24).
    let mut store = Store::new();
    let mut index = Index::new();
    let base_sentences = [
        "Base shard fact zero anchors deterministic summary hierarchy.",
        "Base shard fact one tracks SHA-256 commitment verification.",
        "Base shard fact two indexes PolarQuant residual bitpacks.",
        "Base shard fact three maintains Walsh-Hadamard isotropic signs.",
        "Base shard fact four stores suffix automaton transition links.",
        "Base shard fact five enforces twenty-four-bit arena alignment.",
        "Base shard fact six isolates Biba L2Verified trust provenance.",
        "Base shard fact seven seals sixty-four-byte FactMetaV2 cache lines.",
    ];
    for (idx, stmt) in base_sentences.iter().enumerate() {
        ingest_with_title(
            &mut store,
            &mut index,
            &atom,
            &tok,
            stmt,
            &format!("BaseDoc{idx}"),
            "core",
            20_600 + idx as i64,
        );
    }
    let raw_base = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let plain_base = Bpack::from_bytes(raw_base.clone()).unwrap();
    assert_eq!(plain_base.num_facts(), 8);
    assert!(!plain_base.has_opaque_infinite_extensions());

    // Tag-22-only pack is dense-ID remappable and MUST NOT be classified as opaque!
    let epoch_8 = vec![0u8; 8 * 8];
    let tag22_only_bytes =
        attach_infinite_sections_to_bpack(&raw_base, &[(TAG_BITEMPORAL_EPOCH, &epoch_8)]).unwrap();
    let tag22_only_pack = Bpack::from_bytes(tag22_only_bytes.clone()).unwrap();
    assert!(tag22_only_pack.has_bitemporal_epoch());
    assert!(!tag22_only_pack.has_opaque_infinite_extensions());

    let dag_payload = b"round2-8fact-base-summary-dag-payload";
    let polar_payload = b"round2-8fact-base-polar-qjl-payload";
    let sam_payload = b"round2-8fact-base-suffix-automaton-payload";
    let opaque_base_bytes = attach_infinite_sections_to_bpack(
        &raw_base,
        &[
            (
                TAG_SUMMARY_DAG,
                &encode_infinite_section(TAG_SUMMARY_DAG, 0x07, 8, dag_payload).unwrap(),
            ),
            (TAG_BITEMPORAL_EPOCH, &epoch_8),
            (
                TAG_POLAR_QJL_INDEX,
                &encode_infinite_section(TAG_POLAR_QJL_INDEX, 0x03, 8, polar_payload).unwrap(),
            ),
            (
                TAG_SUFFIX_AUTOMATON,
                &encode_infinite_section(TAG_SUFFIX_AUTOMATON, 0x09, 8, sam_payload).unwrap(),
            ),
        ],
    )
    .unwrap();
    let opaque_check = Bpack::from_bytes(opaque_base_bytes.clone()).unwrap();
    assert_eq!(opaque_check.num_facts(), 8);
    assert!(opaque_check.has_opaque_infinite_extensions());

    // Isolate in a dedicated temp directory so we can also audit for zero orphaned shard files!
    let dir = unique_temp_path("round2_autocompact_dir", "d");
    fs::create_dir_all(&dir).unwrap();
    let base_path = dir.join("knowledge.bpack");
    fs::write(&base_path, &opaque_base_bytes).unwrap();

    // 2. Open OverlayEngine with `--auto-compact 1` (threshold = 1, default fanout = 4, ratio = 4)
    //    and ingest 5 distinct facts in the same L2Verified trust tier.
    //    On the 4th flush, `combined_live * ratio = 4 * 4 = 16 >= 8 (base.live_facts())`:
    //    automatic tiered merge MUST stop at the opaque base boundary, tier-merge the 4 plain
    //    delta shards among themselves, and persist `.bmanifest` cleanly!
    let delta_sentences = [
        "Delta flush one adds distributed Raft lease heartbeat telemetry.",
        "Delta flush two adds zero-copy mmap page-cache residency metrics.",
        "Delta flush three adds submodular Lin-Bilmes knapsack budget bounds.",
        "Delta flush four triggers fanout four tiered delta shard compaction.",
        "Delta flush five appends post-merge trailing L1 overlay knowledge.",
    ];
    {
        let mut eng = OverlayEngine::open(&base_path, None).expect("open base overlay");
        eng.set_auto_compact(1, base_path.clone());
        for (idx, stmt) in delta_sentences.iter().enumerate() {
            let ids = eng
                .upsert_fact(
                    &tok,
                    stmt,
                    "core",
                    Some(&format!("DeltaDoc{}", idx + 1)),
                    vec![],
                    None,
                )
                .unwrap_or_else(|e| panic!("delta flush {} failed: {e}", idx + 1));
            assert_eq!(ids.len(), 1);
        }
        assert_eq!(eng.stats().total_live, 13);
        assert_eq!(eng.stats().delta_facts, 0);
        // 8-fact opaque base shard[0] + tier-merged 4-fact delta shard[1] + 5th 1-fact delta shard[2]!
        assert_eq!(
            eng.num_shards(),
            3,
            "4 plain delta shards after opaque base boundary should tier-merge among themselves"
        );
        assert_eq!(eng.base().num_facts(), 8);
        assert!(eng.base().has_summary_dag());
        assert_eq!(eng.base().summary_dag_payload(), dag_payload.as_slice());
        assert_eq!(eng.base().polar_qjl_payload(), polar_payload.as_slice());
        assert_eq!(eng.base().suffix_automaton_payload(), sam_payload.as_slice());
    }

    // 3. Verify anchor .bpack bytes are 100% intact and zero orphaned .bpack shards exist on disk!
    assert_eq!(
        fs::read(&base_path).unwrap(),
        opaque_base_bytes,
        "opaque base .bpack on disk must remain byte-for-byte untouched across auto-compact flushes"
    );
    let mpath = manifest_path_for(&base_path);
    assert!(mpath.exists(), ".bmanifest must be persisted after 4th & 5th auto-compact flushes");
    let manifest = BmanifestV3::load_from_path(&mpath).expect("load persisted .bmanifest");
    assert_eq!(manifest.entries.len(), 3);
    let registered_bpacks: std::collections::HashSet<String> = manifest
        .entries
        .iter()
        .map(|e| e.bpack_rel.clone())
        .collect();
    for entry in fs::read_dir(&dir).unwrap() {
        let entry = entry.unwrap();
        let fname = entry.file_name().to_string_lossy().to_string();
        if fname.ends_with(".bpack") {
            assert!(
                registered_bpacks.contains(&fname),
                "found orphaned unregistered .bpack shard on disk: {fname} (registered: {registered_bpacks:?})"
            );
        }
    }

    // 4. Reopen OverlayEngine from disk: `.bmanifest` loads all 8 + 5 = 13 live facts AND Tag 21..=24!
    let mut reopened = OverlayEngine::open(&base_path, None).expect("reopen overlay from manifest");
    assert_eq!(reopened.stats().total_live, 13);
    assert_eq!(reopened.num_shards(), 3);
    assert!(reopened.base().has_summary_dag());
    assert_eq!(reopened.base().summary_dag_payload(), dag_payload.as_slice());
    assert_eq!(reopened.base().polar_qjl_payload(), polar_payload.as_slice());
    assert_eq!(reopened.base().suffix_automaton_payload(), sam_payload.as_slice());

    for sh in reopened.shards() {
        sh.bpack.verify_integrity().expect("every reopened shard valid");
    }
    let mut found_all_statements = 0usize;
    for sh in reopened.shards() {
        for d in 0..sh.bpack.num_facts() {
            if !sh.tombstone.is_dead(d) {
                found_all_statements += 1;
            }
        }
    }
    assert_eq!(found_all_statements, 13);

    // 5a. Exporting across opaque base + delta shards to a *different* standalone `.bpack` path
    //     STILL fails closed with `io::ErrorKind::Unsupported` without creating `export_path`.
    let export_path = dir.join("standalone_export.bpack");
    let explicit_err = reopened
        .compact_to_path(&tok, &export_path)
        .expect_err("standalone export across opaque base + delta must fail closed");
    assert_eq!(explicit_err.kind(), io::ErrorKind::Unsupported);
    assert!(!export_path.exists());

    // 5b. In-place `compact_to_path(&tok, &base_path)` keeps `base_path` byte-for-byte untouched
    //     and consolidates the 2 non-opaque trailing delta shards (4 + 1 = 5 facts) into 1 shard!
    let compacted_stats = reopened
        .compact_to_path(&tok, &base_path)
        .expect("in-place compact_to_path must preserve opaque base and consolidate trailing shards");
    assert_eq!(compacted_stats.total_live, 13);
    assert_eq!(
        reopened.num_shards(),
        2,
        "trailing non-opaque delta shards must consolidate down to 1 shard behind opaque base shard"
    );
    drop(reopened);
    assert_eq!(fs::read(&base_path).unwrap(), opaque_base_bytes);
    let reopened_after = OverlayEngine::open(&base_path, None).unwrap();
    assert_eq!(reopened_after.stats().total_live, 13);
    assert_eq!(reopened_after.num_shards(), 2);
    assert!(reopened_after.base().has_summary_dag());
    assert!(reopened_after.base().has_polar_qjl_index());
    assert!(reopened_after.base().has_suffix_automaton());
    drop(reopened_after);

    // 6. Contrast check: when the 8-fact base pack carries ONLY remappable TAG_BITEMPORAL_EPOCH (22)
    //    (no opaque 21/23/24), `--auto-compact 1` DOES sweep the base shard into L2 on the 4th flush
    //    and remaps TAG_BITEMPORAL_EPOCH cleanly across all merged facts!
    let tag22_dir = unique_temp_path("round2_tag22_merge_dir", "d");
    fs::create_dir_all(&tag22_dir).unwrap();
    let tag22_path = tag22_dir.join("epoch_only.bpack");
    fs::write(&tag22_path, &tag22_only_bytes).unwrap();
    {
        let mut eng22 = OverlayEngine::open(&tag22_path, None).unwrap();
        eng22.set_auto_compact(1, tag22_path.clone());
        for (idx, stmt) in delta_sentences.iter().enumerate() {
            eng22
                .upsert_fact(
                    &tok,
                    stmt,
                    "core",
                    Some(&format!("EpochDelta{}", idx + 1)),
                    vec![],
                    None,
                )
                .unwrap();
        }
        assert_eq!(eng22.stats().total_live, 13);
        // Base (8) + 4 delta flushes swept into 12-fact L2 base shard[0], plus 5th flush shard[1]!
        assert_eq!(eng22.num_shards(), 2);
        assert_eq!(eng22.base().num_facts(), 12);
        assert!(eng22.base().has_bitemporal_epoch());
        assert_eq!(eng22.base().bitemporal_epoch_view().unwrap().record_count(), 12);
    }

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&tag22_dir);
}

#[test]
fn devin_round3_redirected_auto_compact_on_tombstoned_opaque_pack_is_crash_consistent() {
    use babelea::overlay::manifest_path_for;
    use babelea::OverlayEngine;

    let tok = O200kTokenizer::default();
    let atom = SentenceAtomizer;

    let mut store = Store::new();
    let mut index = Index::new();
    let fact_a_stmt = "Fact Alpha holds revoked legacy credential rotation key.";
    let fact_keep_stmt = "Fact Bravo holds active verified quorum certificate.";
    ingest_with_title(
        &mut store,
        &mut index,
        &atom,
        &tok,
        fact_a_stmt,
        "CredDocA",
        "security",
        20_700,
    );
    ingest_with_title(
        &mut store,
        &mut index,
        &atom,
        &tok,
        fact_keep_stmt,
        "CredDocB",
        "security",
        20_701,
    );
    let raw_base = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let dag_payload = b"round3-crash-safe-summary-dag";
    let opaque_bytes = attach_infinite_sections_to_bpack(
        &raw_base,
        &[(
            TAG_SUMMARY_DAG,
            &encode_infinite_section(TAG_SUMMARY_DAG, 0x15, 2, dag_payload).unwrap(),
        )],
    )
    .unwrap();

    let dir = unique_temp_path("round3_crash_consistency", "d");
    fs::create_dir_all(&dir).unwrap();
    let old_path = dir.join("old.bpack");
    let old_tomb = dir.join("old.btomb");
    let new_path = dir.join("new.bpack");
    fs::write(&old_path, &opaque_bytes).unwrap();

    // Locate Fact A's FactId and surviving Fact Bravo's FactId.
    let base_bp = Bpack::open(&old_path).unwrap();
    assert_eq!(base_bp.num_facts(), 2);
    let mut fact_a_id = None;
    let mut fact_keep_id = None;
    for d in 0..base_bp.num_facts() {
        let decoded = tok.decode(&base_bp.fact_tokens(d));
        let fid = base_bp.fact_meta_v2(d).unwrap().fact_id_hash;
        if decoded.contains("Fact Alpha") {
            fact_a_id = Some(fid);
        } else if decoded.contains("Fact Bravo") {
            fact_keep_id = Some(fid);
        }
    }
    let fact_a_id = fact_a_id.expect("locate Fact Alpha");
    let fact_keep_id = fact_keep_id.expect("locate Fact Bravo");
    drop(base_bp);

    // 1. Open `old.bpack`, tombstone Fact A, redirect `set_auto_compact(1, new.bpack)`, and
    //    ingest Fact B to trigger anchor migration + flush!
    let fact_b_id = {
        let mut eng = OverlayEngine::open(&old_path, Some(&old_tomb)).expect("open old.bpack");
        assert!(eng.tombstone_fact(fact_a_id).expect("tombstone Fact A"));
        assert!(!eng.is_fact_alive(fact_a_id));

        eng.set_auto_compact(1, new_path.clone());
        let ids = eng
            .upsert_fact(
                &tok,
                "Fact Charlie introduces post-rotation Ed25519 hardware attestation.",
                "security",
                Some("CredDocC"),
                vec![],
                None,
            )
            .expect("redirected auto-compact flush must succeed");
        assert_eq!(ids.len(), 1);
        ids[0]
    };

    // `new.bmanifest` is committed FIRST, and `new.bpack` is materialized AFTERWARD as a valid
    // 0-fact anchor stub so `new_path.exists()` is `true` for CLI callers (`babelea sync`, peer mounts)
    // while holding ZERO dead facts even if opened directly without `new.bmanifest`!
    let new_mpath = manifest_path_for(&new_path);
    assert!(new_mpath.exists(), "new.bmanifest must be atomically committed");
    assert!(
        new_path.exists(),
        "0-fact anchor stub must exist at new.bpack after manifest commit"
    );
    let stub_bp = Bpack::open_verified(&new_path).expect("valid 0-fact anchor stub");
    assert_eq!(
        stub_bp.num_facts(),
        0,
        "anchor stub at new.bpack must contain 0 facts so dead facts can never revive"
    );

    // 2. Reopen `OverlayEngine::open(&new_path, None)` (NO explicit tombstone path passed!):
    //    must load `new.bmanifest`, keep Fact A dead, see Fact Bravo + Fact Charlie live, and
    //    preserve `TAG_SUMMARY_DAG (21)`!
    {
        let reopened = OverlayEngine::open(&new_path, None).expect("open redirected new.bpack");
        assert!(
            !reopened.is_fact_alive(fact_a_id),
            "tombstoned Fact A must NEVER revive on OverlayEngine::open(new_path, None)"
        );
        assert!(reopened.is_fact_alive(fact_keep_id));
        assert!(reopened.is_fact_alive(fact_b_id));
        assert_eq!(reopened.stats().total_live, 2);
        assert!(reopened.base().has_summary_dag());
        assert_eq!(reopened.base().summary_dag_payload(), dag_payload.as_slice());
    }

    // 3a. Simulate deletion/absence of `new.bmanifest` AFTER Step C (0-fact stub present):
    //     Fact A STILL cannot revive because `new.bpack` has 0 facts!
    let saved_manifest_bytes = fs::read(&new_mpath).unwrap();
    let saved_stub_bytes = fs::read(&new_path).unwrap();
    fs::remove_file(&new_mpath).unwrap();
    let stub_only_eng = OverlayEngine::open(&new_path, None).unwrap();
    assert!(!stub_only_eng.is_fact_alive(fact_a_id));
    assert_eq!(stub_only_eng.stats().total_live, 0);
    drop(stub_only_eng);

    // 3b. Simulate a true pre-manifest crash state (BEFORE Step B `new.bmanifest` and Step C
    //     `new.bpack` stub are written, while staged `.s00000001.bpack`/`.btomb` exist):
    //     `OverlayEngine::open(&new_path, None)` fails cleanly with `NotFound`!
    fs::remove_file(&new_path).unwrap();
    assert_eq!(
        OverlayEngine::open(&new_path, None).err().unwrap().kind(),
        io::ErrorKind::NotFound
    );

    // Restoring `new.bmanifest` + `new.bpack` stub recovers full state, and
    // `open_or_create_with_wal` respects `new.bmanifest` without overwriting it!
    fs::write(&new_mpath, &saved_manifest_bytes).unwrap();
    fs::write(&new_path, &saved_stub_bytes).unwrap();
    let wal_path = dir.join("new.bwal");
    let recovered =
        OverlayEngine::open_or_create_with_wal(&new_path, None, Some(&wal_path), &tok)
            .expect("open_or_create_with_wal on manifest-backed redirected anchor");
    assert!(!recovered.is_fact_alive(fact_a_id));
    assert!(recovered.is_fact_alive(fact_keep_id));
    assert!(recovered.is_fact_alive(fact_b_id));
    assert_eq!(recovered.stats().total_live, 2);
    assert!(recovered.base().has_summary_dag());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn devin_round4_explicit_tombstone_cli_flag_mirrors_into_manifest_btomb_without_wal() {
    use babelea::OverlayEngine;

    let tok = O200kTokenizer::default();
    let atom = SentenceAtomizer;

    let mut store = Store::new();
    let mut index = Index::new();
    for (idx, stmt) in [
        "Fact Alpha carries revoked session token one.",
        "Fact Bravo carries active session token two.",
        "Fact Charlie carries active session token three.",
    ]
    .iter()
    .enumerate()
    {
        ingest_with_title(
            &mut store,
            &mut index,
            &atom,
            &tok,
            stmt,
            &format!("SessDoc{idx}"),
            "auth",
            20_800 + idx as i64,
        );
    }
    let raw_base = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let opaque_bytes = attach_infinite_sections_to_bpack(
        &raw_base,
        &[(
            TAG_SUMMARY_DAG,
            &encode_infinite_section(TAG_SUMMARY_DAG, 0, 3, b"round4-mirror-tomb-dag").unwrap(),
        )],
    )
    .unwrap();

    let dir = unique_temp_path("round4_mirror_tomb", "d");
    fs::create_dir_all(&dir).unwrap();
    let old_path = dir.join("old.bpack");
    let old_tomb = dir.join("old.btomb");
    let new_path = dir.join("new.bpack");
    let explicit_new_tomb = dir.join("new.btomb");
    fs::write(&old_path, &opaque_bytes).unwrap();

    let bp = Bpack::open(&old_path).unwrap();
    let mut id_alpha = 0u64;
    let mut id_bravo = 0u64;
    let mut id_charlie = 0u64;
    for d in 0..bp.num_facts() {
        let txt = tok.decode(&bp.fact_tokens(d));
        let fid = bp.fact_meta_v2(d).unwrap().fact_id_hash;
        if txt.contains("Fact Alpha") {
            id_alpha = fid;
        } else if txt.contains("Fact Bravo") {
            id_bravo = fid;
        } else if txt.contains("Fact Charlie") {
            id_charlie = fid;
        }
    }
    drop(bp);
    assert_ne!(id_alpha, 0);
    assert_ne!(id_bravo, 0);
    assert_ne!(id_charlie, 0);

    // 1. Tombstone Fact Alpha on `old.bpack` and redirect auto-compact to `new.bpack`.
    let id_delta = {
        let mut eng = OverlayEngine::open(&old_path, Some(&old_tomb)).unwrap();
        assert!(eng.tombstone_fact(id_alpha).unwrap());
        eng.set_auto_compact(1, new_path.clone());
        let ids = eng
            .upsert_fact(
                &tok,
                "Fact Delta registers hardware-backed passkey four.",
                "auth",
                Some("SessDocDelta"),
                vec![],
                None,
            )
            .unwrap();
        ids[0]
    };

    // 2. Open redirected `new.bpack` WITH explicit `--tombstone new.btomb` (NO WAL!) and
    //    tombstone Fact Bravo in base shard 0.
    {
        let mut eng_with_flag =
            OverlayEngine::open(&new_path, Some(&explicit_new_tomb)).expect("open with explicit btomb");
        assert!(!eng_with_flag.is_fact_alive(id_alpha));
        assert!(eng_with_flag.is_fact_alive(id_bravo));
        assert!(eng_with_flag.tombstone_fact(id_bravo).expect("tombstone Fact Bravo"));
        assert!(!eng_with_flag.is_fact_alive(id_bravo));
    }
    assert!(
        explicit_new_tomb.exists(),
        "explicit --tombstone new.btomb must also be written"
    );

    // 3. Reopen WITHOUT `--tombstone` (`None`) and WITHOUT WAL -> BOTH Fact Alpha and Fact Bravo
    //    MUST stay dead while Fact Charlie, Fact Delta, and Tag 21 remain intact!
    {
        let eng_no_flag = OverlayEngine::open(&new_path, None).expect("open without btomb flag");
        assert!(
            !eng_no_flag.is_fact_alive(id_alpha),
            "Fact Alpha must remain dead on OverlayEngine::open(new.bpack, None)"
        );
        assert!(
            !eng_no_flag.is_fact_alive(id_bravo),
            "Fact Bravo tombstoned under --tombstone new.btomb must ALSO remain dead on open(new.bpack, None)"
        );
        assert!(eng_no_flag.is_fact_alive(id_charlie));
        assert!(eng_no_flag.is_fact_alive(id_delta));
        assert_eq!(eng_no_flag.stats().total_live, 2);
        assert!(eng_no_flag.base().has_summary_dag());
    }

    // 4. Reopen WITH `--tombstone new.btomb` (NO WAL) -> identical view (both dead, 2 live)!
    {
        let eng_flag_again =
            OverlayEngine::open(&new_path, Some(&explicit_new_tomb)).expect("reopen with btomb flag");
        assert!(!eng_flag_again.is_fact_alive(id_alpha));
        assert!(!eng_flag_again.is_fact_alive(id_bravo));
        assert!(eng_flag_again.is_fact_alive(id_charlie));
        assert!(eng_flag_again.is_fact_alive(id_delta));
        assert_eq!(eng_flag_again.stats().total_live, 2);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn devin_round4_babelea_sync_cli_recognizes_redirected_store_via_anchor_stub() {
    use babelea::OverlayEngine;
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_babelea");
    let tok = O200kTokenizer::default();

    let dir = unique_temp_path("round4_cli_sync", "d");
    let src_dir = dir.join("src");
    fs::create_dir_all(&src_dir).unwrap();

    let policy_rs = src_dir.join("policy.rs");
    fs::write(
        &policy_rs,
        "pub fn enforce_old_quota_v1() -> u32 {
    100
}

pub fn obsolete_helper_v1() -> bool {
    true
}
",
    )
    .unwrap();

    let old_pack = dir.join("old.bpack");
    let sync_manifest = dir.join("sync.json");

    // 1. Initial `babelea sync` builds `old.bpack` + `sync.json` from `src/policy.rs`.
    let out1 = Command::new(bin)
        .args([
            "sync",
            src_dir.to_str().unwrap(),
            old_pack.to_str().unwrap(),
            "--manifest",
            sync_manifest.to_str().unwrap(),
        ])
        .output()
        .expect("spawn babelea sync initial");
    assert!(
        out1.status.success(),
        "initial sync failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );

    // Attach opaque Tag 21 to `old.bpack`, tombstone one fact, and redirect auto-compact to `new.bpack`.
    let old_with_dag = attach_infinite_sections_to_bpack(
        &fs::read(&old_pack).unwrap(),
        &[(TAG_SUMMARY_DAG, b"round4-sync-dag")],
    )
    .unwrap();
    fs::write(&old_pack, &old_with_dag).unwrap();

    let bp_old = Bpack::open(&old_pack).unwrap();
    assert!(bp_old.num_facts() >= 2);
    let dead_fid = bp_old.fact_meta_v2(0).unwrap().fact_id_hash;
    drop(bp_old);

    let new_pack = dir.join("new.bpack");
    let old_tomb = dir.join("old.btomb");
    let retained_delta_fid = {
        let mut eng = OverlayEngine::open(&old_pack, Some(&old_tomb)).unwrap();
        assert!(eng.tombstone_fact(dead_fid).unwrap());
        eng.set_auto_compact(1, new_pack.clone());
        let ids = eng
            .upsert_fact(
                &tok,
                "External runtime audit fact survives incremental source sync.",
                "runtime-audit",
                Some("AuditNote"),
                vec![],
                None,
            )
            .unwrap();
        ids[0]
    };
    assert!(new_pack.exists(), "0-fact anchor stub must exist at new.bpack");

    // 2. Modify `src/policy.rs` (replacing `enforce_old_quota_v1` & `obsolete_helper_v1` with
    //    `enforce_updated_quota_v2`) and run `babelea sync ./src new.bpack --manifest sync.json`!
    //    Because `new.bpack` exists, `babelea sync` takes the incremental `OverlayEngine` path
    //    (`initial = false`), retires all old `policy.rs` facts from the redirected manifest shard,
    //    preserves `retained_delta_fid` from the overlay delta shard, and indexes `enforce_updated_quota_v2`!
    fs::write(
        &policy_rs,
        "pub fn enforce_updated_quota_v2() -> u32 {
    250
}
",
    )
    .unwrap();

    let out2 = Command::new(bin)
        .args([
            "sync",
            src_dir.to_str().unwrap(),
            new_pack.to_str().unwrap(),
            "--manifest",
            sync_manifest.to_str().unwrap(),
        ])
        .output()
        .expect("spawn babelea sync incremental on redirected new.bpack");
    assert!(
        out2.status.success(),
        "incremental sync on redirected new.bpack failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );

    let synced_eng = OverlayEngine::open(&new_pack, None).expect("open synced new.bpack");
    assert!(
        synced_eng.is_fact_alive(retained_delta_fid),
        "incremental sync must open redirected manifest (preserving overlay runtime-audit shard), not overwrite as initial build!"
    );

    let mut all_live_decoded = String::new();
    for sh in synced_eng.shards() {
        for d in 0..sh.bpack.num_facts() {
            if !sh.tombstone.is_dead(d) {
                all_live_decoded.push_str(&tok.decode(&sh.bpack.fact_tokens(d)));
                all_live_decoded.push('\n');
            }
        }
    }
    assert!(
        all_live_decoded.contains("enforce_updated_quota_v2"),
        "modified policy.rs symbol must be live after babelea sync, got:\n{all_live_decoded}"
    );
    assert!(
        !all_live_decoded.contains("enforce_old_quota_v1")
            && !all_live_decoded.contains("obsolete_helper_v1"),
        "stale policy.rs symbols must be retired after incremental babelea sync, got:\n{all_live_decoded}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn devin_round5_relative_bare_filename_sync_and_compact_never_deletes_output_bpack() {
    use babelea::overlay::manifest_path_for;
    use babelea::OverlayEngine;
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_babelea");
    let tok = O200kTokenizer::default();

    let dir = unique_temp_path("round5_rel_filename", "d");
    let src_dir = dir.join("src");
    fs::create_dir_all(&src_dir).unwrap();

    let alpha_rs = src_dir.join("alpha.rs");
    let bravo_rs = src_dir.join("bravo.rs");
    fs::write(
        &alpha_rs,
        "pub fn compute_alpha_checksum_v1() -> u64 {\n    11\n}\n",
    )
    .unwrap();
    fs::write(
        &bravo_rs,
        "pub fn verify_bravo_signature_v1() -> bool {\n    true\n}\n",
    )
    .unwrap();

    // 1. Run `babelea sync src db.bpack` inside `current_dir(&dir)` using a bare relative filename
    //    with NO directory component (`Path::new("db.bpack")` -> `anchor_parent_dir` returns `"."`).
    let out1 = Command::new(bin)
        .current_dir(&dir)
        .args(["sync", "src", "db.bpack", "--manifest", "sync.json"])
        .output()
        .expect("initial relative babelea sync");
    assert!(
        out1.status.success(),
        "initial relative sync failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let db_abs = dir.join("db.bpack");
    assert!(db_abs.exists(), "db.bpack must exist after initial sync");

    // 2. Flush an overlay delta shard so `db.bmanifest` exists on disk with `bpack_rel = "db.bpack"`
    //    (causing `tdir.join(&e.bpack_rel)` to produce `"./db.bpack"` during post-compact cleanup!).
    let overlay_fid = {
        let mut eng = OverlayEngine::open(&db_abs, None).unwrap();
        let ids = eng
            .upsert_fact(
                &tok,
                "Runtime telemetry overlay note survives relative-path sync compaction.",
                "telemetry",
                Some("TelemetryDoc"),
                vec![],
                None,
            )
            .unwrap();
        eng.flush_delta_shard(&tok).unwrap();
        ids[0]
    };
    assert!(
        manifest_path_for(&db_abs).exists(),
        "db.bmanifest must exist before incremental relative sync"
    );

    // 3. Modify `src/alpha.rs` and run `babelea sync src db.bpack` in `current_dir(&dir)`!
    //    Previously `"./db.bpack" != "db.bpack"` unlinked the freshly compacted `db.bpack`!
    fs::write(
        &alpha_rs,
        "pub fn compute_alpha_checksum_v2() -> u64 {\n    22\n}\n",
    )
    .unwrap();
    let out2 = Command::new(bin)
        .current_dir(&dir)
        .args(["sync", "src", "db.bpack", "--manifest", "sync.json"])
        .output()
        .expect("incremental relative babelea sync");
    assert!(
        out2.status.success(),
        "incremental relative sync failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    assert!(
        db_abs.exists(),
        "db.bpack MUST NOT be deleted by post-compaction retirement when invoked with bare relative 'db.bpack'"
    );

    // 4. Also test `./db.bpack` -> `db.bpack` oscillation across another flush + incremental sync.
    {
        let mut eng = OverlayEngine::open(&db_abs, None).unwrap();
        assert!(eng.is_fact_alive(overlay_fid));
        eng.upsert_fact(
            &tok,
            "Second runtime telemetry fact tests dot-slash path equivalence.",
            "telemetry",
            Some("TelemetryDoc2"),
            vec![],
            None,
        )
        .unwrap();
        eng.flush_delta_shard(&tok).unwrap();
    }
    fs::write(
        &alpha_rs,
        "pub fn compute_alpha_checksum_v3() -> u64 {\n    33\n}\n",
    )
    .unwrap();
    let out3 = Command::new(bin)
        .current_dir(&dir)
        .args(["sync", "src", "./db.bpack", "--manifest", "sync.json"])
        .output()
        .expect("dot-slash incremental sync");
    assert!(out3.status.success());
    assert!(db_abs.exists(), "db.bpack must exist after ./db.bpack sync");

    let reopened = OverlayEngine::open(&db_abs, None).expect("reopen compacted db.bpack");
    assert!(reopened.is_fact_alive(overlay_fid));
    let mut live_text = String::new();
    for sh in reopened.shards() {
        for d in 0..sh.bpack.num_facts() {
            if !sh.tombstone.is_dead(d) {
                live_text.push_str(&tok.decode(&sh.bpack.fact_tokens(d)));
                live_text.push('\n');
            }
        }
    }
    assert!(live_text.contains("compute_alpha_checksum_v3"));
    assert!(!live_text.contains("compute_alpha_checksum_v1"));
    assert!(!live_text.contains("compute_alpha_checksum_v2"));
    assert!(live_text.contains("verify_bravo_signature_v1"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn devin_round5_incremental_sync_on_opaque_store_with_surviving_base_facts_persists_updates() {
    use babelea::OverlayEngine;
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_babelea");
    let tok = O200kTokenizer::default();

    // Case A: Non-redirected bare relative `db.bpack` carrying opaque `TAG_SUMMARY_DAG (21)`
    // with TWO indexed files (`src/policy.rs` modified, `src/audit.rs` untouched & surviving!).
    let dir = unique_temp_path("round5_opaque_partial_sync", "d");
    let src_dir = dir.join("src");
    fs::create_dir_all(&src_dir).unwrap();

    let policy_rs = src_dir.join("policy.rs");
    let audit_rs = src_dir.join("audit.rs");
    fs::write(
        &policy_rs,
        "pub fn enforce_old_quota_v1() -> u32 {\n    100\n}\n",
    )
    .unwrap();
    fs::write(
        &audit_rs,
        "pub fn verify_immutable_audit_trail_v1() -> bool {\n    true\n}\n",
    )
    .unwrap();

    let out1 = Command::new(bin)
        .current_dir(&dir)
        .args(["sync", "src", "db.bpack", "--manifest", "sync.json"])
        .output()
        .expect("initial sync");
    assert!(out1.status.success());

    let db_abs = dir.join("db.bpack");
    let dag_payload = b"round5-surviving-base-summary-dag";
    let opaque_db_bytes = attach_infinite_sections_to_bpack(
        &fs::read(&db_abs).unwrap(),
        &[(TAG_SUMMARY_DAG, dag_payload)],
    )
    .unwrap();
    fs::write(&db_abs, &opaque_db_bytes).unwrap();

    // 1. Modify ONLY `src/policy.rs` (`src/audit.rs` stays untouched in the opaque base shard!)
    //    and run `babelea sync src db.bpack` in `current_dir(&dir)`.
    fs::write(
        &policy_rs,
        "pub fn enforce_updated_quota_v2() -> u32 {\n    250\n}\n",
    )
    .unwrap();
    let out2 = Command::new(bin)
        .current_dir(&dir)
        .args(["sync", "src", "db.bpack", "--manifest", "sync.json"])
        .output()
        .expect("incremental sync 1 on opaque store with surviving base facts");
    assert!(
        out2.status.success(),
        "incremental sync on opaque store with surviving base facts MUST succeed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    assert!(db_abs.exists(), "db.bpack must remain on disk");
    assert_eq!(
        fs::read(&db_abs).unwrap(),
        opaque_db_bytes,
        "opaque base db.bpack must remain byte-for-byte untouched so internal dense_ids stay valid"
    );

    let collect_live = |eng: &OverlayEngine| -> String {
        let mut s = String::new();
        for sh in eng.shards() {
            for d in 0..sh.bpack.num_facts() {
                if !sh.tombstone.is_dead(d) {
                    s.push_str(&tok.decode(&sh.bpack.fact_tokens(d)));
                    s.push('\n');
                }
            }
        }
        s
    };

    {
        let eng1 = OverlayEngine::open(&db_abs, None).expect("open after sync 1");
        assert!(eng1.base().has_summary_dag());
        assert_eq!(eng1.base().summary_dag_payload(), dag_payload.as_slice());
        assert_eq!(eng1.num_shards(), 2);
        let live1 = collect_live(&eng1);
        assert!(
            live1.contains("enforce_updated_quota_v2"),
            "updated policy.rs v2 must be persisted, got:\n{live1}"
        );
        assert!(
            !live1.contains("enforce_old_quota_v1"),
            "old policy.rs v1 must remain tombstoned, got:\n{live1}"
        );
        assert!(
            live1.contains("verify_immutable_audit_trail_v1"),
            "unmodified audit.rs in opaque base shard must remain live, got:\n{live1}"
        );
    }

    // 2. Modify `src/policy.rs` a SECOND time (`v2` -> `v3`): trailing non-opaque shards must
    //    consolidate so `num_shards()` stays 2 (O(1), no dead trailing shard accumulation!).
    fs::write(
        &policy_rs,
        "pub fn enforce_updated_quota_v3() -> u32 {\n    500\n}\n",
    )
    .unwrap();
    let out3 = Command::new(bin)
        .current_dir(&dir)
        .args(["sync", "src", "db.bpack", "--manifest", "sync.json"])
        .output()
        .expect("incremental sync 2 on opaque store");
    assert!(out3.status.success());
    assert_eq!(fs::read(&db_abs).unwrap(), opaque_db_bytes);
    {
        let eng2 = OverlayEngine::open(&db_abs, None).expect("open after sync 2");
        assert_eq!(
            eng2.num_shards(),
            2,
            "repeated incremental syncs must consolidate trailing non-opaque shards to O(1)"
        );
        assert!(eng2.base().has_summary_dag());
        let live2 = collect_live(&eng2);
        assert!(live2.contains("enforce_updated_quota_v3"));
        assert!(!live2.contains("enforce_updated_quota_v2"));
        assert!(!live2.contains("enforce_old_quota_v1"));
        assert!(live2.contains("verify_immutable_audit_trail_v1"));
    }

    // 3. Delete `src/policy.rs` (`0` new delta facts, pure deletion): trailing dead delta shard
    //    is reclaimed (`num_shards() == 1`) while `audit.rs` and `TAG_SUMMARY_DAG` survive!
    fs::remove_file(&policy_rs).unwrap();
    let out4 = Command::new(bin)
        .current_dir(&dir)
        .args(["sync", "src", "db.bpack", "--manifest", "sync.json"])
        .output()
        .expect("delete-only sync on opaque store");
    assert!(out4.status.success());
    assert_eq!(fs::read(&db_abs).unwrap(), opaque_db_bytes);
    {
        let eng3 = OverlayEngine::open(&db_abs, None).expect("open after delete sync");
        assert_eq!(eng3.num_shards(), 1);
        assert!(eng3.base().has_summary_dag());
        let live3 = collect_live(&eng3);
        assert!(!live3.contains("enforce_updated_quota_v3"));
        assert!(!live3.contains("enforce_old_quota_v1"));
        assert!(live3.contains("verify_immutable_audit_trail_v1"));
    }

    // Case B: Redirected store (`new.bpack` 0-fact anchor stub + `new.s00000001.bpack` opaque base)
    // invoked with bare relative `"new.bpack"` while `audit.rs` survives in the redirected base shard!
    let rdir = unique_temp_path("round5_redirected_partial_sync", "d");
    let rsrc = rdir.join("src");
    fs::create_dir_all(&rsrc).unwrap();
    fs::write(
        rsrc.join("policy.rs"),
        "pub fn redirected_quota_v1() -> u32 {\n    10\n}\n\npub fn retired_bootstrap_v1() -> u32 {\n    1\n}\n",
    )
    .unwrap();
    fs::write(
        rsrc.join("audit.rs"),
        "pub fn redirected_audit_anchor_v1() -> bool {\n    true\n}\n",
    )
    .unwrap();
    let r_init = Command::new(bin)
        .current_dir(&rdir)
        .args(["sync", "src", "old.bpack", "--manifest", "sync.json"])
        .output()
        .unwrap();
    assert!(r_init.status.success());

    let old_abs = rdir.join("old.bpack");
    let r_opaque = attach_infinite_sections_to_bpack(
        &fs::read(&old_abs).unwrap(),
        &[(TAG_SUMMARY_DAG, b"round5-redirected-dag")],
    )
    .unwrap();
    fs::write(&old_abs, &r_opaque).unwrap();

    // Tombstone `retired_bootstrap_v1` and redirect auto-compact to `new.bpack`.
    let bp_old = Bpack::open(&old_abs).unwrap();
    let mut bootstrap_fid = 0u64;
    for d in 0..bp_old.num_facts() {
        if tok.decode(&bp_old.fact_tokens(d)).contains("retired_bootstrap_v1") {
            bootstrap_fid = bp_old.fact_meta_v2(d).unwrap().fact_id_hash;
        }
    }
    drop(bp_old);
    assert_ne!(bootstrap_fid, 0);

    let new_abs = rdir.join("new.bpack");
    let runtime_fid = {
        let mut eng = OverlayEngine::open(&old_abs, Some(&rdir.join("old.btomb"))).unwrap();
        assert!(eng.tombstone_fact(bootstrap_fid).unwrap());
        eng.set_auto_compact(1, new_abs.clone());
        let ids = eng
            .upsert_fact(
                &tok,
                "Redirected runtime security attestation survives partial sync.",
                "security",
                Some("RuntimeAttest"),
                vec![],
                None,
            )
            .unwrap();
        ids[0]
    };
    assert!(new_abs.exists());

    // Modify ONLY `policy.rs` (`audit.rs` untouched!) and run `babelea sync src new.bpack` in `rdir`.
    fs::write(
        rsrc.join("policy.rs"),
        "pub fn redirected_quota_v2() -> u32 {\n    99\n}\n",
    )
    .unwrap();
    let r_sync = Command::new(bin)
        .current_dir(&rdir)
        .args(["sync", "src", "new.bpack", "--manifest", "sync.json"])
        .output()
        .unwrap();
    assert!(
        r_sync.status.success(),
        "redirected partial sync failed: {}",
        String::from_utf8_lossy(&r_sync.stderr)
    );
    assert!(
        new_abs.exists(),
        "0-fact anchor stub at bare relative 'new.bpack' must never be unlinked"
    );

    let r_eng = OverlayEngine::open(&new_abs, None).expect("open redirected new.bpack");
    assert!(r_eng.is_fact_alive(runtime_fid));
    assert!(r_eng.base().has_summary_dag());
    assert_eq!(r_eng.base().summary_dag_payload(), b"round5-redirected-dag");
    let r_live = collect_live(&r_eng);
    assert!(r_live.contains("redirected_quota_v2"));
    assert!(!r_live.contains("redirected_quota_v1"));
    assert!(!r_live.contains("retired_bootstrap_v1"));
    assert!(r_live.contains("redirected_audit_anchor_v1"));

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&rdir);
}
