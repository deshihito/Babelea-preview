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
                &encode_infinite_section(TAG_BITEMPORAL_EPOCH, 0, 2, &[0u8; 16]).unwrap(),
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

    // 2d. 1-bit payload corruption inside Tag 24 (with recomputed outer v2 FNV-1a checksums!).
    {
        let mut bad = valid_ext.clone();
        let (_, off, len) = find_raw_section_entry(&bad, TAG_SUFFIX_AUTOMATON).unwrap();
        assert!(len > 16);
        bad[off + 16] ^= 0x01;
        recompute_outer_bpack_v2_checksums(&mut bad);
        assert_rejected_everywhere(bad, "payload_bitflip_tag24");
    }

    // 2e. 1-bit CRC-32 header field corruption inside Tag 21.
    {
        let mut bad = valid_ext.clone();
        let (_, off, _) = find_raw_section_entry(&bad, TAG_SUMMARY_DAG).unwrap();
        bad[off + 12] ^= 0x80;
        recompute_outer_bpack_v2_checksums(&mut bad);
        assert_rejected_everywhere(bad, "crc_field_flip_tag21");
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

    // K-way zero-retokenize merge across [v1, legacy v2, Tag 21..=24 v2] succeeds cleanly.
    let merged_bytes = merge_bpacks_to_bytes(
        &[(&p0, None), (&p1, None), (&p2, None)],
        &BuildOptions::default(),
    )
    .expect("merge mixed v1 + v2 + Tag 21..=24 shards");
    let merged = Bpack::from_bytes(merged_bytes).expect("open merged");
    assert_eq!(merged.num_facts(), p0.num_facts() + p1.num_facts() + p2.num_facts());
    merged.verify_integrity().expect("merged integrity");
}
