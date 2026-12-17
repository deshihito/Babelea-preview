//! Phase 17 (v0.5.0) Sub-issue #129 Test Suite:
//! Video Framing Control Tokens, Quantized PTS Reversible Token Codec,
//! Interleaved Video+Audio+Text `TokenBlock` in 3B/token `.bpack` v2,
//! and Exact Time-Range Retrieval via WAND & `.bfmi`.

use std::collections::HashSet;

use babelea::atomize::bfmi::BfmiIndex;
use babelea::bpack::{compile_to_bytes, merge_bpacks_to_bytes, Bpack, BuildOptions};
use babelea::fact::{Fact, FactId, FactKind, SourceRef, TokenBlock, TokenId};
use babelea::index::Index;
use babelea::store::Store;
use babelea::tokenizer::acoustic_rvq::{encode_pcm_frame, pack_rvq_default};
use babelea::tokenizer::multimodal::{
    decode_bsrc_media_anchor, encode_bsrc_media_anchor, encode_luma_patch_8x8,
    encode_rgb_patch_8x8, ModalityPlane, AUDIO_END, AUDIO_START, BBOX_ANCHOR,
    BSRC_MEDIA_ANCHOR_BASE, BSRC_MEDIA_REF, EXT_VQ_END, EXT_VQ_START, IMG_END,
    IMG_ROW, IMG_START, MODALITY_SENTINEL, SERIES_END, SERIES_START, U24_TOKEN_MAX, VOXEL_END,
    VOXEL_START,
};
use babelea::tokenizer::video_pts::{
    build_video_segment_tokens, decode_pts_token, encode_frame_index, encode_pts_coarse_10s,
    encode_pts_coarse_1s, encode_pts_fine_100ms, encode_pts_hierarchy_ms, encode_pts_ms,
    extract_segment_pts_ms, is_pts_token, is_video_framing_token, pts_range_query_tokens,
    pts_range_query_tokens_tiered, video_framing_tag, PtsGranularity, PTS_COARSE_10S_BASE,
    PTS_COARSE_10S_COUNT, PTS_COARSE_10S_END, PTS_COARSE_1S_BASE, PTS_COARSE_1S_COUNT,
    PTS_COARSE_1S_END, PTS_FINE_100MS_BASE, PTS_FINE_100MS_COUNT, PTS_FINE_100MS_END, PTS_MAX_MS,
    PTS_SUBRANGE_BASE, PTS_SUBRANGE_CAPACITY, PTS_SUBRANGE_END, VIDEO_END, VIDEO_FRAME_TS,
    VIDEO_FRAMING_BASE, VIDEO_FRAMING_END, VIDEO_KEYFRAME, VIDEO_SCENE_CUT, VIDEO_START,
    VIDEO_TRACK_AUDIO,
};
use babelea::tokenizer::{O200kTokenizer, Tokenizer};

fn make_video_fact(id: FactId, tokens: Vec<TokenId>) -> Fact {
    Fact {
        id,
        surface_tokens: tokens.clone(),
        block: TokenBlock { tokens },
        entities: Vec::new(),
        kind: FactKind::Event,
        valid_from: None,
        valid_to: None,
        validity_explicit: false,
        recorded_at: 20_805,
        supersedes: None,
        superseded_by: None,
        subject: None,
        predicate: None,
        source: SourceRef {
            pack: "phase17_video_pts".to_string(),
            span: (0, 0),
            title: None,
        },
        folded_tokens: Vec::new(),
        predicate_token_seqs: Vec::new(),
        predicate_ids: Vec::new(),
        relation: None,
        extra_relations: Vec::new(),
        typed_edges: Vec::new(),
        derived_from: Vec::new(),
        word_hashes: Vec::new(),
        derivation_depth: 0,
    }
}

#[test]
fn video_framing_and_pts_have_zero_collision_with_multimodal_framing() {
    let existing_framing = [
        IMG_START,
        IMG_END,
        IMG_ROW,
        AUDIO_START,
        AUDIO_END,
        BBOX_ANCHOR,
        VOXEL_START,
        VOXEL_END,
        SERIES_START,
        SERIES_END,
        EXT_VQ_START,
        EXT_VQ_END,
        BSRC_MEDIA_REF,
        MODALITY_SENTINEL,
    ];
    let video_framing = [
        VIDEO_START,
        VIDEO_END,
        VIDEO_FRAME_TS,
        VIDEO_SCENE_CUT,
        VIDEO_TRACK_AUDIO,
        VIDEO_KEYFRAME,
    ];

    // All video framing constants are distinct, inside 0xF0_0100..=0xF0_01FF, and in FramingMediaAnchor.
    let mut seen = HashSet::new();
    for &t in &video_framing {
        assert!(seen.insert(t), "duplicate video framing constant 0x{t:06X}");
        assert!(
            (VIDEO_FRAMING_BASE..=VIDEO_FRAMING_END).contains(&t),
            "0x{t:06X} outside 0xF0_0100..=0xF0_01FF"
        );
        assert!(is_video_framing_token(t));
        assert!(video_framing_tag(t).is_some());
        assert!(!is_pts_token(t));
        assert_eq!(
            ModalityPlane::classify(t),
            Some(ModalityPlane::FramingMediaAnchor)
        );
        assert!(ModalityPlane::is_framing_or_anchor(t));
        assert!(t < MODALITY_SENTINEL);
    }

    // Zero overlap between existing multimodal framing constants and video framing / PTS subranges.
    for &existing in &existing_framing {
        assert!(
            !is_video_framing_token(existing),
            "collision with video framing range at 0x{existing:06X}"
        );
        assert!(
            !is_pts_token(existing),
            "collision with PTS range at 0x{existing:06X}"
        );
        assert!(!video_framing.contains(&existing));
    }

    // PTS subrange covers exactly 0xF0_1000..=0xF0_EFFF (57,344 IDs), strictly below
    // video motion (0xF0_F000..=0xF0_FFFF) and .bsrc media anchors (0xF1_0000..=0xFF_FFFE).
    assert_eq!(PTS_SUBRANGE_BASE, 0x00F0_1000);
    assert_eq!(PTS_SUBRANGE_END, 0x00F0_EFFF);
    assert_eq!(PTS_SUBRANGE_CAPACITY, 57_344);
    assert_eq!(PTS_FINE_100MS_BASE, 0x00F0_1000);
    assert_eq!(PTS_FINE_100MS_END, 0x00F0_AFFF);
    assert_eq!(PTS_COARSE_1S_BASE, 0x00F0_B000);
    assert_eq!(PTS_COARSE_1S_END, 0x00F0_CFFF);
    assert_eq!(PTS_COARSE_10S_BASE, 0x00F0_D000);
    assert_eq!(PTS_COARSE_10S_END, 0x00F0_EFFF);
    const {
        assert!(PTS_SUBRANGE_END < 0x00F0_F000);
        assert!(PTS_SUBRANGE_END < BSRC_MEDIA_ANCHOR_BASE);
    }

    // Exhaustive check: zero video framing or PTS token ever decodes as a .bsrc media anchor.
    for tok in VIDEO_FRAMING_BASE..=VIDEO_FRAMING_END {
        assert_eq!(decode_bsrc_media_anchor(tok), None);
    }
    for tok in PTS_SUBRANGE_BASE..=PTS_SUBRANGE_END {
        assert_eq!(decode_bsrc_media_anchor(tok), None);
        assert!(is_pts_token(tok));
    }
    for idx in [0u32, 1, 1024, 65_535, 0x0001_0000, 0x0002_FFFF] {
        let anchor = encode_bsrc_media_anchor(idx).unwrap();
        assert!(!is_video_framing_token(anchor));
        assert!(!is_pts_token(anchor));
    }

    // Tier boundaries are strictly disjoint and ordered within u24 FramingMediaAnchor.
    const {
        assert!(PTS_FINE_100MS_BASE >= PTS_SUBRANGE_BASE);
        assert!(PTS_FINE_100MS_END < PTS_COARSE_1S_BASE);
        assert!(PTS_COARSE_1S_END < PTS_COARSE_10S_BASE);
        assert!(PTS_COARSE_10S_END <= PTS_SUBRANGE_END);
        assert!(PTS_SUBRANGE_END < U24_TOKEN_MAX);
    }
    assert_eq!(
        ModalityPlane::classify(PTS_FINE_100MS_BASE),
        Some(ModalityPlane::FramingMediaAnchor)
    );
    assert_eq!(
        ModalityPlane::classify(PTS_COARSE_10S_END),
        Some(ModalityPlane::FramingMediaAnchor)
    );
}

#[test]
fn pts_encode_decode_reversibility_monotonicity_and_boundaries() {
    // Boundary timestamps across 100ms, 1s, 10s, 1h, and PTS_MAX_MS.
    let samples_ms = [
        0u64,
        1,
        99,
        100,
        199,
        999,
        1_000,
        1_099,
        1_500,
        9_999,
        10_000,
        59_999,
        60_000,
        3_600_000,
        4_000_500,
        PTS_MAX_MS - 100,
        PTS_MAX_MS,
    ];

    let mut prev_fine = 0u32;
    let mut prev_1s = 0u32;
    let mut prev_10s = 0u32;

    for (i, &pts_ms) in samples_ms.iter().enumerate() {
        let [c1s, fine] = encode_pts_ms(pts_ms);
        let [c10s, c1s_h, fine_h] = encode_pts_hierarchy_ms(pts_ms);
        assert_eq!(c1s, c1s_h);
        assert_eq!(fine, fine_h);
        assert_eq!(c10s, encode_pts_coarse_10s(pts_ms));
        assert_eq!(c1s, encode_pts_coarse_1s(pts_ms));
        assert_eq!(fine, encode_pts_fine_100ms(pts_ms));

        let d_fine = decode_pts_token(fine).expect("decode fine 100ms");
        let d_1s = decode_pts_token(c1s).expect("decode coarse 1s");
        let d_10s = decode_pts_token(c10s).expect("decode coarse 10s");

        assert_eq!(d_fine.granularity, PtsGranularity::Fine100ms);
        assert_eq!(d_fine.duration_ms(), 100);
        assert!(d_fine.contains_ms(pts_ms));

        assert_eq!(d_1s.granularity, PtsGranularity::Coarse1s);
        assert_eq!(d_1s.duration_ms(), 1_000);
        assert!(d_1s.contains_ms(pts_ms));

        assert_eq!(d_10s.granularity, PtsGranularity::Coarse10s);
        assert_eq!(d_10s.duration_ms(), 10_000);
        assert!(d_10s.contains_ms(pts_ms));

        // Hierarchy consistency: 10s contains 1s contains 100ms.
        assert_eq!(d_fine.bucket_index / 10, d_1s.bucket_index);
        assert_eq!(d_1s.bucket_index / 10, d_10s.bucket_index);

        // Non-decreasing monotonicity across ascending timestamps.
        if i > 0 {
            assert!(fine >= prev_fine);
            assert!(c1s >= prev_1s);
            assert!(c10s >= prev_10s);
        }
        prev_fine = fine;
        prev_1s = c1s;
        prev_10s = c10s;
    }

    // Strict monotonicity across consecutive buckets.
    assert!(encode_pts_fine_100ms(100) > encode_pts_fine_100ms(99));
    assert!(encode_pts_coarse_1s(1_000) > encode_pts_coarse_1s(999));
    assert!(encode_pts_coarse_10s(10_000) > encode_pts_coarse_10s(9_999));

    // Coarse tiers extend beyond fine 100ms span (2.27h for 1s, 22.75h for 10s).
    let d_2h = decode_pts_token(encode_pts_coarse_1s(7_200_500)).unwrap();
    assert_eq!(d_2h.granularity, PtsGranularity::Coarse1s);
    assert!(d_2h.contains_ms(7_200_500));
    let d_20h = decode_pts_token(encode_pts_coarse_10s(72_000_000)).unwrap();
    assert_eq!(d_20h.granularity, PtsGranularity::Coarse10s);
    assert!(d_20h.contains_ms(72_000_000));

    // Saturation above each tier's maximum clamps deterministically to the last valid bucket.
    assert_eq!(
        encode_pts_fine_100ms(PTS_MAX_MS + 1),
        encode_pts_fine_100ms(PTS_MAX_MS)
    );
    assert_eq!(
        encode_pts_fine_100ms(u64::MAX),
        encode_pts_fine_100ms(PTS_MAX_MS)
    );
    assert_eq!(
        encode_pts_coarse_1s(8_192_000),
        encode_pts_coarse_1s(8_191_999)
    );
    assert_eq!(
        encode_pts_coarse_10s(81_920_000),
        encode_pts_coarse_10s(81_919_999)
    );
    assert_eq!(
        decode_pts_token(encode_pts_fine_100ms(u64::MAX))
            .unwrap()
            .bucket_index,
        PTS_FINE_100MS_COUNT - 1
    );
    assert_eq!(
        decode_pts_token(encode_pts_coarse_1s(u64::MAX))
            .unwrap()
            .bucket_index,
        PTS_COARSE_1S_COUNT - 1
    );
    assert_eq!(
        decode_pts_token(encode_pts_coarse_10s(u64::MAX))
            .unwrap()
            .bucket_index,
        PTS_COARSE_10S_COUNT - 1
    );

    // Adjacent tier boundaries are tightly packed with zero overlap; out-of-range tokens return None.
    assert_eq!(decode_pts_token(0), None);
    assert_eq!(decode_pts_token(VIDEO_START), None);
    assert_eq!(decode_pts_token(PTS_SUBRANGE_BASE - 1), None);
    assert_eq!(
        decode_pts_token(PTS_FINE_100MS_END + 1).unwrap().granularity,
        PtsGranularity::Coarse1s
    );
    assert_eq!(
        decode_pts_token(PTS_COARSE_1S_END + 1).unwrap().granularity,
        PtsGranularity::Coarse10s
    );
    assert_eq!(decode_pts_token(PTS_COARSE_10S_END + 1), None);
    assert_eq!(decode_pts_token(MODALITY_SENTINEL), None);
}

#[test]
fn frame_index_to_pts_rational_fps_conversion() {
    // 30 fps: frame 30 = 1,000 ms; frame 45 = 1,500 ms.
    assert_eq!(encode_frame_index(30, 30, 1), encode_pts_ms(1_000));
    assert_eq!(encode_frame_index(45, 30, 1), encode_pts_ms(1_500));

    // 29.97 fps (30000 / 1001): frame 3000 = 100,100 ms.
    let [c1s, fine] = encode_frame_index(3_000, 30_000, 1_001);
    assert_eq!(decode_pts_token(c1s).unwrap().start_ms, 100_000);
    assert_eq!(decode_pts_token(fine).unwrap().start_ms, 100_100);

    // Zero denominator guard (fps_num == 0) does not panic.
    assert_eq!(encode_frame_index(120, 0, 1), encode_pts_ms(0));
}

#[test]
fn pts_range_query_tokens_exact_coverage_and_compactness() {
    // Invalid / inverted / past-max windows return empty.
    assert!(pts_range_query_tokens(5_000, 1_000).is_empty());
    assert!(pts_range_query_tokens(PTS_MAX_MS + 1, PTS_MAX_MS + 1_000).is_empty());
    assert!(pts_range_query_tokens_tiered(5_000, 1_000).is_empty());

    // Single 100ms bucket -> 1 fine token.
    let single = pts_range_query_tokens(1_500, 1_550);
    assert_eq!(single, vec![encode_pts_fine_100ms(1_500)]);

    // Exact 1-second aligned window -> 1 coarse 1s token.
    let one_sec = pts_range_query_tokens(1_000, 1_999);
    assert_eq!(one_sec, vec![encode_pts_coarse_1s(1_000)]);

    // Exact 1-minute window in tiered mode -> only 6 coarse 10s tokens!
    let one_min_tiered = pts_range_query_tokens_tiered(0, 59_999);
    assert_eq!(one_min_tiered.len(), 6);
    for (i, &tok) in one_min_tiered.iter().enumerate() {
        let dec = decode_pts_token(tok).unwrap();
        assert_eq!(dec.granularity, PtsGranularity::Coarse10s);
        assert_eq!(dec.bucket_index, i as u32);
    }

    // Exhaustive exactness check across unaligned windows for both 2-tier and 3-tier helpers:
    // Every 100ms bucket overlapping [start_ms, end_ms] must match strictly one query token,
    // and zero buckets outside [start_ms, end_ms] may match.
    let test_windows = [
        (0u64, 0u64),
        (250, 750),
        (800, 3_200),
        (1_000, 2_000),
        (9_800, 23_200),
        (10_000, 30_000),
        (59_500, 121_300),
    ];

    for (start_ms, end_ms) in test_windows {
        let lo_b = start_ms / 100;
        let hi_b = end_ms / 100;
        let q2 = pts_range_query_tokens(start_ms, end_ms);
        let q3 = pts_range_query_tokens_tiered(start_ms, end_ms);
        let q2_set: HashSet<TokenId> = q2.iter().copied().collect();
        let q3_set: HashSet<TokenId> = q3.iter().copied().collect();
        // No duplicate tokens.
        assert_eq!(q2_set.len(), q2.len());
        assert_eq!(q3_set.len(), q3.len());

        let check_lo = lo_b.saturating_sub(15);
        let check_hi = hi_b + 15;
        for b in check_lo..=check_hi {
            let ms = b * 100;
            let [c10s, c1s, fine] = encode_pts_hierarchy_ms(ms);
            let inside = b >= lo_b && b <= hi_b;

            let matches_q2 = usize::from(q2_set.contains(&c1s)) + usize::from(q2_set.contains(&fine));
            let matches_q3 = usize::from(q3_set.contains(&c10s))
                + usize::from(q3_set.contains(&c1s))
                + usize::from(q3_set.contains(&fine));

            if inside {
                assert_eq!(
                    matches_q2, 1,
                    "q2 must match bucket {b} ({ms}ms) exactly once for [{start_ms}, {end_ms}]"
                );
                assert_eq!(
                    matches_q3, 1,
                    "q3 must match bucket {b} ({ms}ms) exactly once for [{start_ms}, {end_ms}]"
                );
            } else {
                assert_eq!(
                    matches_q2, 0,
                    "q2 false positive on bucket {b} ({ms}ms) for [{start_ms}, {end_ms}]"
                );
                assert_eq!(
                    matches_q3, 0,
                    "q3 false positive on bucket {b} ({ms}ms) for [{start_ms}, {end_ms}]"
                );
            }
        }
    }
}

#[test]
fn interleaved_video_audio_text_bpack_v2_wand_and_bfmi_time_range_retrieval() {
    let tok = O200kTokenizer::new();

    // Deterministic visual & audio tokens from Phase 16 multimodal codecs.
    let vis_intro = encode_rgb_patch_8x8(&[[20, 40, 200]; 64]);
    let vis_rocket = encode_rgb_patch_8x8(&[[230, 80, 20]; 64]);
    let vis_orbit = encode_luma_patch_8x8(&[15u8; 64]);
    let vis_landing = encode_rgb_patch_8x8(&[[40, 190, 90]; 64]);

    let (aud_speech, _) = encode_pcm_frame(&[400, -400, 350, -350, 400, -400, 350, -350], None);
    let (aud_roar, _) = encode_pcm_frame(
        &[18_000, -18_000, 20_000, -20_000, 17_500, -17_500, 19_000, -19_000],
        None,
    );
    let rvq_chime = pack_rvq_default(2, 777).unwrap();

    // Build 5 video segments spanning 00:00.500 -> 02:05.300 (125,300 ms).
    let seg0 = build_video_segment_tokens(
        &tok.encode_text("Countdown preflight check on launchpad"),
        500,
        true,
        &[vis_intro],
        &[aud_speech],
    );
    let seg1 = build_video_segment_tokens(
        &tok.encode_text("Main engine ignition and liftoff roar"),
        1_400,
        false,
        &[vis_rocket],
        &[aud_roar],
    );
    let seg2 = build_video_segment_tokens(
        &tok.encode_text("Tower cleared pitching downrange"),
        2_600,
        false,
        &[vis_rocket],
        &[aud_roar],
    );
    let seg3 = build_video_segment_tokens(
        &tok.encode_text("Stage separation in low earth orbit"),
        35_200,
        true,
        &[vis_orbit],
        &[rvq_chime],
    );
    let seg4 = build_video_segment_tokens(
        &tok.encode_text("Booster touchdown on recovery barge"),
        125_300,
        true,
        &[vis_landing],
        &[aud_speech, rvq_chime],
    );

    // Verify framing markers and PTS extraction on built segments.
    assert_eq!(seg0.first().copied(), Some(VIDEO_START));
    assert_eq!(seg0.last().copied(), Some(VIDEO_END));
    assert!(seg0.contains(&VIDEO_FRAME_TS));
    assert!(seg0.contains(&VIDEO_SCENE_CUT));
    assert!(seg0.contains(&VIDEO_KEYFRAME));
    assert!(seg0.contains(&VIDEO_TRACK_AUDIO));
    assert!(!seg1.contains(&VIDEO_SCENE_CUT));
    assert_eq!(extract_segment_pts_ms(&seg0), vec![500]);
    assert_eq!(extract_segment_pts_ms(&seg3), vec![35_200]);
    assert_eq!(extract_segment_pts_ms(&seg4), vec![125_300]);

    // Store segments 0..3 in Shard A and segment 4 in Shard B, compile to 3B/token .bpack v2,
    // then K-way merge to verify zero-retokenize preservation.
    let mut store_a = Store::new();
    let mut index_a = Index::new();
    for (i, seg) in [&seg0, &seg1, &seg2, &seg3].into_iter().enumerate() {
        let fact = make_video_fact(100 + i as FactId, seg.clone());
        index_a.add(&fact);
        store_a.insert(fact);
    }
    let bytes_a = compile_to_bytes(&store_a, &index_a, &tok, &BuildOptions::default());
    let pack_a = Bpack::from_bytes(bytes_a).expect("open video shard A");
    assert!(pack_a.is_u24_arena(), "video .bpack v2 must use 3B/token u24 arena");

    let mut store_b = Store::new();
    let mut index_b = Index::new();
    let fact4 = make_video_fact(104, seg4.clone());
    index_b.add(&fact4);
    store_b.insert(fact4);
    let bytes_b = compile_to_bytes(&store_b, &index_b, &tok, &BuildOptions::default());
    let pack_b = Bpack::from_bytes(bytes_b).expect("open video shard B");
    assert!(pack_b.is_u24_arena());

    let merged_bytes =
        merge_bpacks_to_bytes(&[(&pack_a, None), (&pack_b, None)], &BuildOptions::default())
            .expect("K-way merge video shards");
    let merged = Bpack::from_bytes(merged_bytes).expect("open merged video .bpack");
    assert!(merged.is_u24_arena());
    assert_eq!(merged.num_facts(), 5);

    // Verify bit-exact round-trip of all 5 interleaved TokenBlocks through 3B/token arena.
    let expected_segs = [&seg0, &seg1, &seg2, &seg3, &seg4];
    for expected in &expected_segs {
        let found = (0..merged.num_facts()).any(|d| merged.fact_tokens(d) == expected.as_slice());
        assert!(found, "expected interleaved video segment missing from merged .bpack");
    }

    // 1) Exact fine-window WAND retrieval: [1,000 ms, 2,999 ms] must hit seg1 (1,400ms) and seg2 (2,600ms) only.
    let q_liftoff = pts_range_query_tokens(1_000, 2_999);
    let (hits_liftoff, _) = merged.search_cross_modal_wand(
        &q_liftoff,
        Some(ModalityPlane::FramingMediaAnchor),
        None,
        None,
        10,
    );
    let pts_liftoff: HashSet<u64> = hits_liftoff
        .iter()
        .flat_map(|h| extract_segment_pts_ms(&merged.fact_tokens(h.dense_id)))
        .collect();
    assert_eq!(pts_liftoff, HashSet::from([1_400, 2_600]));

    // 2) Sub-second WAND retrieval with plane_filter = None (all-framing query auto-preserved):
    //    [1,300 ms, 1,500 ms] must hit ONLY seg1 (1,400 ms).
    let q_exact = pts_range_query_tokens(1_300, 1_500);
    let (hits_exact, _) = merged.search_cross_modal_wand(&q_exact, None, None, None, 10);
    assert_eq!(hits_exact.len(), 1);
    assert_eq!(
        extract_segment_pts_ms(&merged.fact_tokens(hits_exact[0].dense_id)),
        vec![1_400]
    );

    // 3) Tiered 10s WAND retrieval over long window [30,000 ms, 130,000 ms]:
    //    must hit seg3 (35,200 ms) and seg4 (125,300 ms) only.
    let q_long = pts_range_query_tokens_tiered(30_000, 130_000);
    assert!(
        q_long.len() <= 12,
        "tiered 100s window query should be compact (got {} tokens)",
        q_long.len()
    );
    let (hits_long, _) = merged.search_cross_modal_wand(
        &q_long,
        Some(ModalityPlane::FramingMediaAnchor),
        None,
        None,
        10,
    );
    let pts_long: HashSet<u64> = hits_long
        .iter()
        .flat_map(|h| extract_segment_pts_ms(&merged.fact_tokens(h.dense_id)))
        .collect();
    assert_eq!(pts_long, HashSet::from([35_200, 125_300]));

    // 4) Scene-cut WAND query retrieves only the 3 scene-cut segments (500, 35_200, 125_300).
    let (hits_cuts, _) = merged.search_cross_modal_wand(
        &[VIDEO_SCENE_CUT],
        Some(ModalityPlane::FramingMediaAnchor),
        None,
        None,
        10,
    );
    let pts_cuts: HashSet<u64> = hits_cuts
        .iter()
        .flat_map(|h| extract_segment_pts_ms(&merged.fact_tokens(h.dense_id)))
        .collect();
    assert_eq!(pts_cuts, HashSet::from([500, 35_200, 125_300]));

    // 5) .bfmi BWT backward search over exact PTS framing subsequences & cross-modal anchors.
    let bfmi_bytes = BfmiIndex::compile_from_bpack_u24_arena(&merged);
    let bfmi = BfmiIndex::from_bytes(bfmi_bytes).expect("open video .bfmi");

    let [c10s_35, c1s_35, fine_35] = encode_pts_hierarchy_ms(35_200);
    let bfmi_ts_hits = bfmi.locate_u24_subsequence(&[VIDEO_FRAME_TS, c10s_35, c1s_35, fine_35], 10);
    assert_eq!(bfmi_ts_hits.len(), 1);
    assert_eq!(merged.fact_tokens(bfmi_ts_hits[0]), seg3);

    // .bfmi exact keyframe visual token subsequence & audio track subsequence.
    let bfmi_vis_hits = bfmi.locate_u24_subsequence(&[VIDEO_KEYFRAME, vis_landing], 10);
    assert_eq!(bfmi_vis_hits.len(), 1);
    assert_eq!(merged.fact_tokens(bfmi_vis_hits[0]), seg4);

    let bfmi_aud_hits = bfmi.locate_u24_subsequence(&[VIDEO_TRACK_AUDIO, aud_roar], 10);
    assert_eq!(bfmi_aud_hits.len(), 2);
    let bfmi_aud_pts: HashSet<u64> = bfmi_aud_hits
        .iter()
        .flat_map(|&d| extract_segment_pts_ms(&merged.fact_tokens(d)))
        .collect();
    assert_eq!(bfmi_aud_pts, HashSet::from([1_400, 2_600]));

    // Non-existent timestamp subsequence returns empty.
    let [m10, m1, mf] = encode_pts_hierarchy_ms(99_900);
    assert!(bfmi
        .locate_u24_subsequence(&[VIDEO_FRAME_TS, m10, m1, mf], 10)
        .is_empty());
}

#[test]
fn pts_and_video_framing_never_collide_with_bsrc_media_anchors_in_bpack_v2() {
    let tok = O200kTokenizer::new();
    let vis = encode_rgb_patch_8x8(&[[120, 180, 60]; 64]);
    let (aud, _) = encode_pcm_frame(&[800, -800, 750, -750, 800, -800, 750, -750], None);

    // Build a video segment with framing + 3-tier PTS + caption + visual + audio (no .bsrc anchors).
    let video_seg = build_video_segment_tokens(
        &tok.encode_text("Regression check for PTS and bsrc anchor isolation"),
        12_300,
        true,
        &[vis],
        &[aud],
    );

    // Every emitted framing or PTS token must return None from decode_bsrc_media_anchor.
    for &t in &video_seg {
        if is_video_framing_token(t) || is_pts_token(t) {
            assert_eq!(
                decode_bsrc_media_anchor(t),
                None,
                "video framing/PTS token 0x{t:06X} collided with .bsrc media anchor range"
            );
        }
    }

    // Build a second fact containing genuine .bsrc media anchors, including 0xF2_0000 (index 0x1_0000)
    // which previously overlapped the old PTS range.
    let anchor_0 = encode_bsrc_media_anchor(0).unwrap();
    let anchor_42 = encode_bsrc_media_anchor(42).unwrap();
    let anchor_old_pts = encode_bsrc_media_anchor(0x0001_0000).unwrap();
    assert_eq!(anchor_old_pts, 0x00F2_0000);
    assert!(!is_pts_token(anchor_old_pts));
    assert!(!is_video_framing_token(anchor_old_pts));

    let mut media_fact_tokens = tok.encode_text("Raw media asset with bsrc anchors");
    media_fact_tokens.extend_from_slice(&[anchor_0, anchor_42, anchor_old_pts]);

    let mut store = Store::new();
    let mut index = Index::new();
    let f_video = make_video_fact(201, video_seg.clone());
    let f_media = make_video_fact(202, media_fact_tokens.clone());
    index.add(&f_video);
    index.add(&f_media);
    store.insert(f_video);
    store.insert(f_media);

    let bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let pack = Bpack::from_bytes(bytes).expect("open regression .bpack v2");
    assert!(pack.is_u24_arena());
    assert_eq!(pack.num_facts(), 2);

    let video_dense = (0..pack.num_facts())
        .find(|&d| pack.fact_tokens(d) == video_seg.as_slice())
        .expect("locate video segment in .bpack");
    let media_dense = (0..pack.num_facts())
        .find(|&d| pack.fact_tokens(d) == media_fact_tokens.as_slice())
        .expect("locate media anchor fact in .bpack");

    // bpack.fact_media_anchors must report ZERO anchors for the video segment (no false positives
    // from PTS or framing tokens), and all 3 genuine anchors for the media fact.
    assert!(
        pack.fact_media_anchors(video_dense).is_empty(),
        "fact_media_anchors falsely matched PTS or video framing tokens as .bsrc anchors"
    );
    let anchors = pack.fact_media_anchors(media_dense);
    let anchor_indices: Vec<Option<u32>> = anchors.iter().map(|a| a.media_index).collect();
    assert_eq!(anchor_indices, vec![Some(0), Some(42), Some(0x0001_0000)]);

    // PTS WAND queries must retrieve ONLY the video segment and never collide with .bsrc anchors.
    let q_pts = pts_range_query_tokens(12_000, 12_999);
    let (hits, _) = pack.search_cross_modal_wand(
        &q_pts,
        Some(ModalityPlane::FramingMediaAnchor),
        None,
        None,
        10,
    );
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].dense_id, video_dense);

    let q_pts_tiered = pts_range_query_tokens_tiered(10_000, 19_999);
    let (hits_tiered, _) = pack.search_cross_modal_wand(
        &q_pts_tiered,
        Some(ModalityPlane::FramingMediaAnchor),
        None,
        None,
        10,
    );
    assert_eq!(hits_tiered.len(), 1);
    assert_eq!(hits_tiered[0].dense_id, video_dense);
}

#[test]
fn pts_beyond_fine_range_extract_and_frame_index_regression() {
    // 2 hours = 7,200,000 ms (beyond ~68.26 min fine 100ms saturation, within 2.27h coarse 1s range).
    let two_hours_ms: u64 = 7_200_000;

    // 1) encode_pts_hierarchy_ms + extract_segment_pts_ms returns 7,200,000 ms (not saturated 4,095,900 ms).
    let hier_2h = encode_pts_hierarchy_ms(two_hours_ms);
    assert!(decode_pts_token(hier_2h[2]).unwrap().is_saturated());
    assert!(!decode_pts_token(hier_2h[1]).unwrap().is_saturated());
    assert_eq!(extract_segment_pts_ms(&hier_2h), vec![two_hours_ms]);

    // Full built video segment at 2 hours also extracts 7,200,000 ms accurately.
    let seg_2h = build_video_segment_tokens(&[1, 2, 3], two_hours_ms, false, &[], &[]);
    assert_eq!(extract_segment_pts_ms(&seg_2h), vec![two_hours_ms]);

    // Non-10s-aligned timestamp beyond 68 min (2h + 5.3s) preserves 1s resolution over 10s.
    let hier_2h_5s = encode_pts_hierarchy_ms(7_205_300);
    assert_eq!(extract_segment_pts_ms(&hier_2h_5s), vec![7_205_000]);

    // 2) encode_frame_index at 2 hours (216,000 frames @ 30 fps) matches encode_pts_ms(7_200_000)
    //    and preserves the accurate 1s coarse bucket instead of clamping to PTS_MAX_MS.
    let frame_2h = encode_frame_index(216_000, 30, 1);
    assert_eq!(frame_2h, encode_pts_ms(two_hours_ms));
    let dec_c1s = decode_pts_token(frame_2h[0]).unwrap();
    assert_eq!(dec_c1s.granularity, PtsGranularity::Coarse1s);
    assert_eq!(dec_c1s.start_ms, two_hours_ms);
    assert_eq!(extract_segment_pts_ms(&frame_2h), vec![two_hours_ms]);

    // 3) Beyond 2.27h (coarse 1s saturated) -> falls back to super-coarse 10s tier (up to 22.75h).
    let hier_10m = encode_pts_hierarchy_ms(10_000_000);
    assert!(decode_pts_token(hier_10m[1]).unwrap().is_saturated());
    assert!(decode_pts_token(hier_10m[2]).unwrap().is_saturated());
    assert_eq!(extract_segment_pts_ms(&hier_10m), vec![10_000_000]);

    let hier_20h = encode_pts_hierarchy_ms(72_000_000);
    assert_eq!(extract_segment_pts_ms(&hier_20h), vec![72_000_000]);

    // 4) Exact saturation boundaries where the coarser bucket starts earlier than the saturated
    //    finer bucket must keep the finer bucket's higher start timestamp.
    let hier_fine_max = encode_pts_hierarchy_ms(PTS_MAX_MS); // 4,095,999 ms -> fine=4,095,900, 1s=4,095,000
    assert_eq!(extract_segment_pts_ms(&hier_fine_max), vec![4_095_900]);

    let hier_1s_max = encode_pts_hierarchy_ms(8_191_500); // 1s=8,191,000, 10s=8,190,000
    assert_eq!(extract_segment_pts_ms(&hier_1s_max), vec![8_191_000]);

    // 5) Extreme frame index saturates cleanly without overflow.
    assert_eq!(encode_frame_index(u64::MAX, 1, 1), encode_pts_ms(u64::MAX));
}
