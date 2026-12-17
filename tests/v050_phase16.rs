//! Phase 16 (v0.5.0) Integration & Acceptance Test Suite:
//! - #121: `u24` upper 4-bit ModalityPlane specification & `BvocabView` O(1) sparse router
//! - #122: Zero-dep deterministic multimodal discrete tokenizers (pure integer / fixed-point)
//! - #123: Interleaved multimodal `TokenBlock` in `.bpack` v2 (3B/token), K-way compaction,
//!   4KiB `PagedBpackEdgeView`, `.bsrc` raw media anchor, cross-modal WAND & `.bfmi`
//! - #124: Decoder-bounded fail-closed `dfa_mask`, `ModalityVocabProjection` in `draft_tree`,
//!   and `libbabelea` C-ABI projection bridge (`< 10 µs` draft tree construction)

use babelea::atomize::bfmi::BfmiIndex;
use babelea::atomize::verbatim_proj::project_bsrc_media_spans;
use babelea::bpack::{
    compile_to_bytes, merge_bpacks_to_bytes, Bpack, BsrcStore, BuildOptions,
    PagedBpackEdgeView,
};
use babelea::fact::{Fact, FactId, FactKind, SourceRef, TokenBlock, TokenId};
use babelea::ffi::{
    babelea_dfa_handle_free, babelea_dfa_handle_new_bounded, babelea_dfa_vocab_mask,
    babelea_draft_handle_free, babelea_draft_handle_new, babelea_draft_handle_push_fact,
    babelea_draft_propose_projected, babelea_projection_from_decoder,
    babelea_projection_handle_free, babelea_projection_handle_new, babelea_projection_to_decoder,
    BabeleaDraftNode, BabeleaProjectionRule, BabeleaSpanInput, BABELEA_DFA_FREE_PROSE,
    BABELEA_DFA_GROUNDED_NUMERIC_OR_IDENTIFIER, BABELEA_DFA_VERBATIM_QUOTE,
    BABELEA_ERR_UNMAPPED_TOKEN, BABELEA_OK, BABELEA_VOCAB_200K_WORDS,
};
use babelea::index::Index;
use babelea::retrieve::{is_content_token, retrieve_multimodal_qbe};
use babelea::serialize::dfa_mask::{
    DfaState, GroundedDecodingDfa, GroundedSpanInput, VocabBitmask200k,
};
use babelea::serialize::draft_tree::{
    build_projected_continuation_draft_tree, build_projected_continuation_draft_tree_into,
    ContinuationDraftTree, DraftTreeArena, DraftTreeConfig, ModalityProjectionRule,
    ModalityVocabProjection,
};
use babelea::store::Store;
use babelea::tokenizer::acoustic_rvq::{
    decode_acoustic_fingerprint, encode_pcm_frame, encode_pcm_stream, pack_rvq_default,
    unpack_rvq_default, RvqCodebookPacker, AUDIO_FINGERPRINT_BASE, AUDIO_FINGERPRINT_END,
    AUDIO_RVQ_BASE, AUDIO_RVQ_END,
};
use babelea::tokenizer::bvocab::{BvocabCodec, BvocabError, BvocabView, PreTokenizerMode};
use babelea::tokenizer::multimodal::{
    decode_bsrc_media_anchor, decode_timeseries_shapelet, decode_visual_patch,
    encode_bsrc_media_anchor, encode_luma_patch_8x8, encode_rgb_image_patches,
    encode_rgb_patch_8x8, encode_timeseries_shapelet, encode_timeseries_windows, pack_external_vq,
    unpack_external_vq, ExternalVqProjector, ModalityPlane, ModalityTokenCodec, AUDIO_END,
    AUDIO_START, BBOX_ANCHOR, BSRC_MEDIA_REF, EXTERNAL_VQ_BASE, EXTERNAL_VQ_END, IMG_END, IMG_ROW,
    IMG_START, MODALITY_SENTINEL, SERIES_END, SERIES_START, TIMESERIES_SHAPELET_BASE,
    TIMESERIES_SHAPELET_END, VISUAL_PATCH_BASE, VISUAL_PATCH_END,
};
use babelea::tokenizer::paged_backing::{compute_page_fnv1a_list, VirtualByteFetcher};
use babelea::tokenizer::spatial_morton::{
    decode_bbox_grid5, decode_point2d_morton10, decode_voxel3d, encode_bbox_grid5,
    encode_bbox_norm_q16, encode_bbox_pixels, encode_point2d_morton10, encode_voxel3d,
    morton2d_decode, morton2d_encode, morton3d_decode, morton3d_encode, BBOX_MORTON_BASE,
    BBOX_MORTON_END, POINT2D_MORTON_BASE, POINT2D_MORTON_END, VOXEL3D_MORTON_BASE,
    VOXEL3D_MORTON_END,
};
use babelea::tokenizer::{
    CL100K_DELIMITER, DENSE_RANK_CAP, O200K_DELIMITER, O200kTokenizer, Tokenizer,
};
use std::time::Instant;

fn make_multimodal_fact(id: FactId, tokens: Vec<TokenId>, span: (usize, usize)) -> Fact {
    Fact {
        id,
        surface_tokens: tokens.clone(),
        block: TokenBlock { tokens },
        entities: Vec::new(),
        kind: FactKind::Event,
        valid_from: None,
        valid_to: None,
        validity_explicit: false,
        recorded_at: 20_804,
        supersedes: None,
        superseded_by: None,
        subject: None,
        predicate: None,
        source: SourceRef {
            pack: "phase16_mm".to_string(),
            span,
            title: None,
        },
        folded_tokens: Vec::new(),
        predicate_token_seqs: Vec::new(),
        predicate_ids: Vec::new(),
        relation: None,
        derived_from: Vec::new(),
        word_hashes: Vec::new(),
        derivation_depth: 0,
    }
}

fn make_base256_entries() -> Vec<(Vec<u8>, u32)> {
    let mut entries: Vec<(Vec<u8>, u32)> = (0u32..=255u32).map(|b| (vec![b as u8], b)).collect();
    entries.push((b"th".to_vec(), 256));
    entries.push((b"the".to_vec(), 257));
    entries.push((b"hello".to_vec(), 258));
    entries
}

// ============================================================================
// #121: ModalityPlane O(1) Specification & BvocabView Sparse Router
// ============================================================================

#[test]
fn issue121_modality_plane_branchless_classification_and_capacities() {
    assert_eq!(ModalityPlane::TextBpe.capacity(), 1_048_576);
    assert_eq!(ModalityPlane::VisualSpatial.capacity(), 3_145_728);
    assert_eq!(ModalityPlane::AudioRvq.capacity(), 3_145_728);
    assert_eq!(ModalityPlane::GeometryTimeSeries.capacity(), 3_145_728);
    assert_eq!(ModalityPlane::ExternalVqSlots.capacity(), 5_242_880);
    assert_eq!(ModalityPlane::FramingMediaAnchor.capacity(), 1_048_576);

    let total: u32 = [
        ModalityPlane::TextBpe,
        ModalityPlane::VisualSpatial,
        ModalityPlane::AudioRvq,
        ModalityPlane::GeometryTimeSeries,
        ModalityPlane::ExternalVqSlots,
        ModalityPlane::FramingMediaAnchor,
    ]
    .iter()
    .map(|p| p.capacity())
    .sum();
    assert_eq!(total, 16_777_216);

    for nibble in 0u32..16u32 {
        let lo = nibble << 20;
        let hi = lo | 0x0F_FFFF;
        let expected = match nibble {
            0x0 => ModalityPlane::TextBpe,
            0x1..=0x3 => ModalityPlane::VisualSpatial,
            0x4..=0x6 => ModalityPlane::AudioRvq,
            0x7..=0x9 => ModalityPlane::GeometryTimeSeries,
            0xA..=0xE => ModalityPlane::ExternalVqSlots,
            0xF => ModalityPlane::FramingMediaAnchor,
            _ => unreachable!(),
        };
        assert_eq!(ModalityPlane::from_u24_branchless(lo), expected);
        assert_eq!(ModalityPlane::from_u24_branchless(hi), expected);
        assert_eq!(ModalityPlane::classify(lo), Some(expected));
        assert_eq!(ModalityPlane::classify(hi), Some(expected));
    }

    assert_eq!(ModalityPlane::classify(0x0100_0000), None);
    assert_eq!(ModalityPlane::classify(u32::MAX), None);
    assert!(ModalityPlane::is_text_bpe(0x0F_FFFF));
    assert!(!ModalityPlane::is_text_bpe(0x10_0000));
    assert!(ModalityPlane::is_multimodal(0x10_0000));
    assert!(ModalityPlane::is_multimodal(0xFF_FFFE));
    assert!(!ModalityPlane::is_multimodal(MODALITY_SENTINEL));
    assert!(ModalityPlane::is_sentinel(MODALITY_SENTINEL));
}

#[test]
fn issue121_bvocab_sparse_router_zero_dense_expansion_and_boundary_guards() {
    let entries = make_base256_entries();

    // Delimiter or ordinary rank in >= 0x10_0000 must be rejected.
    assert_eq!(
        BvocabCodec::try_from_rank_entries(&entries, DENSE_RANK_CAP).unwrap_err(),
        BvocabError::ModalityPlaneCollision(DENSE_RANK_CAP)
    );
    let mut bad_entries = entries.clone();
    bad_entries.push((b"bad".to_vec(), IMG_START));
    assert_eq!(
        BvocabCodec::try_from_rank_entries(&bad_entries, O200K_DELIMITER).unwrap_err(),
        BvocabError::ModalityPlaneCollision(IMG_START)
    );

    // Valid codec preserves exact fingerprint and dense table strictly <= DENSE_RANK_CAP.
    let codec_o200k = BvocabCodec::try_from_rank_entries(&entries, O200K_DELIMITER)
        .unwrap()
        .with_pre_tokenizer(PreTokenizerMode::O200k);
    let codec_cl100k = BvocabCodec::try_from_rank_entries(&entries, CL100K_DELIMITER)
        .unwrap()
        .with_pre_tokenizer(PreTokenizerMode::Cl100k);
    assert_eq!(
        codec_o200k.rank_table_fingerprint(),
        codec_cl100k.rank_table_fingerprint()
    );
    assert!(codec_o200k.dense_table_len() <= DENSE_RANK_CAP as usize);
    assert_eq!(codec_o200k.dense_table_len(), 259);

    let bvocab_bytes = codec_o200k.to_bvocab_bytes();
    let view = BvocabView::from_bytes(&bvocab_bytes).unwrap();
    assert_eq!(view.dense_rank_limit(), 259);

    // Interleaved text + every upper u24 modality plane decodes cleanly without panic or dense expansion.
    let mut mixed = view.encode_text("hello");
    let vis_tok = encode_luma_patch_8x8(&[128u8; 64]);
    let bbox_tok = encode_bbox_grid5(4, 8, 12, 16);
    let (aud_tok, _) = encode_pcm_frame(&[1000, -1000, 1000, -1000], None);
    let rvq_tok = pack_rvq_default(3, 512).unwrap();
    let vox_tok = encode_voxel3d(10, 20, 30);
    let ts_tok = encode_timeseries_shapelet(&[0, 10, 20, 30, 40, 50]);
    let vq_tok = pack_external_vq(5, 1024).unwrap();
    let media_tok = encode_bsrc_media_anchor(7).unwrap();

    mixed.extend_from_slice(&[
        IMG_START,
        vis_tok,
        IMG_END,
        BBOX_ANCHOR,
        bbox_tok,
        AUDIO_START,
        aud_tok,
        rvq_tok,
        AUDIO_END,
        vox_tok,
        ts_tok,
        vq_tok,
        media_tok,
        MODALITY_SENTINEL,
    ]);

    let decoded_view = view.decode_tokens(&mixed);
    let decoded_codec = codec_o200k.decode_tokens(&mixed);
    assert_eq!(decoded_view, decoded_codec);
    assert!(decoded_view.starts_with("hello<|img_start|><|vis:"));
    assert!(decoded_view.contains("<|img_end|><|bbox_anchor|><|bbox:4,8,12,16|>"));
    assert!(decoded_view.contains("<|audio_start|><|aud:"));
    assert!(decoded_view.contains("<|rvq:3:512|><|audio_end|>"));
    assert!(decoded_view.contains("<|vox:10,20,30|>"));
    assert!(decoded_view.contains("<|ts:"));
    assert!(decoded_view.contains("<|vq:5:1024|>"));
    assert!(decoded_view.contains("<|bsrc_media:7|>"));
    assert!(decoded_view.ends_with("<|u24_sentinel|>"));

    // Zero-allocation single-token stack router check.
    let mut stack_buf = [0u8; 64];
    let tag_bytes = view
        .decode_token_zero_alloc(bbox_tok, &mut stack_buf)
        .expect("bbox tag");
    assert_eq!(tag_bytes, b"<|bbox:4,8,12,16|>");
    assert_eq!(
        ModalityTokenCodec::decode_inspection_tag(IMG_START).as_deref(),
        Some("<|img_start|>")
    );
    assert_eq!(ModalityTokenCodec::decode_inspection_tag(42), None);
}

// ============================================================================
// #122: Zero-Dep Deterministic Multimodal Discrete Tokenizers
// ============================================================================

#[test]
fn issue122_deterministic_multimodal_tokenizers_plane_bounds_and_roundtrips() {
    // 1. Visual 8x8 integer DCT + OKLab patch encoder
    let mut grad_rgb = [[0u8; 3]; 64];
    for y in 0..8 {
        for x in 0..8 {
            grad_rgb[y * 8 + x] = [(x * 32) as u8, (y * 32) as u8, 120];
        }
    }
    let p1 = encode_rgb_patch_8x8(&grad_rgb);
    let p2 = encode_rgb_patch_8x8(&grad_rgb);
    assert_eq!(p1, p2, "bit-exact determinism required");
    assert!((VISUAL_PATCH_BASE..=VISUAL_PATCH_END).contains(&p1));
    assert_eq!(ModalityPlane::classify(p1), Some(ModalityPlane::VisualSpatial));
    let dec_p = decode_visual_patch(p1).unwrap();
    assert!(dec_p.l_q <= 15 && dec_p.a_q <= 7 && dec_p.b_q <= 7);

    // 16x16 RGB image tiling -> 2x2 patches + IMG_START + IMG_ROW + IMG_END = 7 tokens
    let img = vec![180u8; 16 * 16 * 3];
    let img_toks = encode_rgb_image_patches(&img, 16, 16);
    assert_eq!(img_toks.len(), 7);
    assert_eq!(img_toks[0], IMG_START);
    assert_eq!(img_toks[3], IMG_ROW);
    assert_eq!(img_toks[6], IMG_END);

    // 2. 2D Morton Z-order BBox & 10-bit point round-trip
    assert_eq!(morton2d_decode(morton2d_encode(19, 27)), (19, 27));
    let b_tok = encode_bbox_grid5(3, 7, 15, 29);
    assert!((BBOX_MORTON_BASE..=BBOX_MORTON_END).contains(&b_tok));
    let b_dec = decode_bbox_grid5(b_tok).unwrap();
    assert_eq!((b_dec.x, b_dec.y, b_dec.w, b_dec.h), (3, 7, 15, 29));

    let b_q16 = encode_bbox_norm_q16(32768, 16384, 8192, 49152);
    assert!((BBOX_MORTON_BASE..=BBOX_MORTON_END).contains(&b_q16));
    let b_px = encode_bbox_pixels(640, 360, 320, 180, 1920, 1080);
    assert!((BBOX_MORTON_BASE..=BBOX_MORTON_END).contains(&b_px));

    let pt = encode_point2d_morton10(777, 333);
    assert!((POINT2D_MORTON_BASE..=POINT2D_MORTON_END).contains(&pt));
    assert_eq!(decode_point2d_morton10(pt), Some((777, 333)));

    // 3. Audio PCM fingerprint + RVQ packer
    let pcm: Vec<i16> = (0..512)
        .map(|i| if (i / 8) % 2 == 0 { 12000 } else { -12000 })
        .collect();
    let audio_toks = encode_pcm_stream(&pcm, 160, 160);
    assert_eq!(audio_toks.first(), Some(&AUDIO_START));
    assert_eq!(audio_toks.last(), Some(&AUDIO_END));
    for &t in &audio_toks[1..audio_toks.len() - 1] {
        assert!((AUDIO_FINGERPRINT_BASE..=AUDIO_FINGERPRINT_END).contains(&t));
        assert_eq!(ModalityPlane::classify(t), Some(ModalityPlane::AudioRvq));
        let fp = decode_acoustic_fingerprint(t).unwrap();
        assert!(fp.log_energy_q > 0);
    }

    let rvq_def = pack_rvq_default(127, 16_383).unwrap();
    assert!((AUDIO_RVQ_BASE..=AUDIO_RVQ_END).contains(&rvq_def));
    assert_eq!(unpack_rvq_default(rvq_def), Some((127, 16_383)));

    let rvq_encodec = RvqCodebookPacker::new(32, 2048).unwrap();
    let frame = rvq_encodec.pack_frame(&[12, 345, 678, 2047]).unwrap();
    for (stage, &tok) in frame.iter().enumerate() {
        assert!((AUDIO_RVQ_BASE..=AUDIO_RVQ_END).contains(&tok));
        let (cb, code) = rvq_encodec.unpack(tok).unwrap();
        assert_eq!(cb, stage as u32);
        assert_eq!(code, [12, 345, 678, 2047][stage]);
    }

    // 4. 3D Voxel Morton & 1D Time-Series Shapelet
    assert_eq!(morton3d_decode(morton3d_encode(99, 42, 127)), (99, 42, 127));
    let vox = encode_voxel3d(99, 42, 127);
    assert!((VOXEL3D_MORTON_BASE..=VOXEL3D_MORTON_END).contains(&vox));
    assert_eq!(
        ModalityPlane::classify(vox),
        Some(ModalityPlane::GeometryTimeSeries)
    );
    let vdec = decode_voxel3d(vox).unwrap();
    assert_eq!((vdec.x, vdec.y, vdec.z), (99, 42, 127));

    let ramp = [10, 20, 30, 40, 50, 60, 70, 80];
    let ts_toks = encode_timeseries_windows(&ramp, 6, 4);
    assert_eq!(ts_toks.first(), Some(&SERIES_START));
    assert_eq!(ts_toks.last(), Some(&SERIES_END));
    let s0 = ts_toks[1];
    assert!((TIMESERIES_SHAPELET_BASE..=TIMESERIES_SHAPELET_END).contains(&s0));
    let slopes = decode_timeseries_shapelet(s0).unwrap();
    assert!(slopes.iter().all(|&d| d > 0));

    // 5. External VQ Slots
    let ext = pack_external_vq(79, 65_535).unwrap();
    assert_eq!(ext, EXTERNAL_VQ_END);
    assert_eq!(unpack_external_vq(ext), Some((79, 65_535)));
    assert_eq!(pack_external_vq(80, 0), None);

    let proj = ExternalVqProjector::new(16, 16_384).unwrap();
    let etok = proj.encode(7, 9999).unwrap();
    assert!((EXTERNAL_VQ_BASE..=EXTERNAL_VQ_END).contains(&etok));
    assert_eq!(proj.decode(etok), Some((7, 9999)));

    // 6. Media anchor round-trip
    let ma = encode_bsrc_media_anchor(12345).unwrap();
    assert_eq!(decode_bsrc_media_anchor(ma), Some(12345));
    assert_eq!(
        ModalityPlane::classify(ma),
        Some(ModalityPlane::FramingMediaAnchor)
    );
}

// ============================================================================
// #123: Interleaved u24 .bpack v2, K-way Compaction, PagedBpackEdgeView,
//       .bsrc Media Anchor, Cross-Modal WAND & .bfmi Subsequence Search
// ============================================================================

#[test]
fn issue123_interleaved_u24_bpack_compaction_paged_bsrc_wand_and_bfmi() {
    let tok = O200kTokenizer::new();

    // Build deterministic visual, spatial, and acoustic token sequences.
    let mut red_patch = [[0u8; 3]; 64];
    red_patch.fill([240, 20, 20]);
    let mut blue_patch = [[0u8; 3]; 64];
    blue_patch.fill([20, 40, 240]);
    let vis_red = encode_rgb_patch_8x8(&red_patch);
    let vis_blue = encode_rgb_patch_8x8(&blue_patch);
    let bbox_chart = encode_bbox_grid5(2, 4, 20, 14);
    let (aud_siren, _) = encode_pcm_frame(&[15000, -15000, 14000, -14000, 15000, -15000], None);
    let rvq_voice = pack_rvq_default(1, 777).unwrap();
    let media_anchor_0 = encode_bsrc_media_anchor(0).unwrap();

    // Raw binary media payload stored in .bsrc media sidecar (e.g., PNG header + SVG + PCM bytes).
    let raw_media_blob: Vec<u8> = [
        b"\x89PNG\r\n\x1a\nFAKE_RED_PATCH_0001".as_slice(),
        b"<svg><rect x='2' y='4' width='20' height='14'/></svg>".as_slice(),
    ]
    .concat();
    let span0 = (0usize, 27usize);
    let span1 = (27usize, raw_media_blob.len());
    let bsrc_bytes = BsrcStore::to_media_bytes(&raw_media_blob);
    let bsrc = BsrcStore::from_bytes(bsrc_bytes).expect("valid binary media .bsrc");
    assert!(bsrc.is_binary_media());
    assert_eq!(bsrc.raw_span(span0), Some(&raw_media_blob[span0.0..span0.1]));

    // Build Shard A with interleaved text + visual + bbox + .bsrc media anchor facts.
    let mut store_a = Store::new();
    let mut index_a = Index::new();

    let mut f0_tokens = tok.encode_text("Thermal camera alert red hotspot detected");
    f0_tokens.extend_from_slice(&[
        IMG_START,
        vis_red,
        vis_red,
        IMG_END,
        BBOX_ANCHOR,
        bbox_chart,
        BSRC_MEDIA_REF,
        media_anchor_0,
    ]);
    let f0_id: FactId = 1001;
    let fact0 = make_multimodal_fact(f0_id, f0_tokens.clone(), span0);
    index_a.add(&fact0);
    store_a.insert(fact0);

    let mut f1_tokens = tok.encode_text("Acoustic alarm siren triggered in hall");
    f1_tokens.extend_from_slice(&[AUDIO_START, aud_siren, rvq_voice, AUDIO_END]);
    let f1_id: FactId = 1002;
    let fact1 = make_multimodal_fact(f1_id, f1_tokens.clone(), span1);
    index_a.add(&fact1);
    store_a.insert(fact1);

    // Verify in-memory retrieve_multimodal_qbe and is_content_token.
    assert!(is_content_token(&tok, vis_red));
    assert!(is_content_token(&tok, aud_siren));
    assert!(!is_content_token(&tok, IMG_START));
    assert!(!is_content_token(&tok, MODALITY_SENTINEL));

    let qbe_inmem = retrieve_multimodal_qbe(
        &index_a,
        &store_a,
        &[IMG_START, vis_red, IMG_END],
        Some(ModalityPlane::VisualSpatial),
        5,
    );
    assert_eq!(qbe_inmem.first().map(|(id, _)| *id), Some(f0_id));

    // Compile Shard A to .bpack v2 and verify 3B/token BPACK_FLAG_ARENA_U24.
    let bytes_a = compile_to_bytes(&store_a, &index_a, &tok, &BuildOptions::default());
    let pack_a = Bpack::from_bytes(bytes_a.clone()).expect("open pack_a");
    assert!(pack_a.is_u24_arena(), "must stay in 3B/token u24 arena");
    let expected_arena_bytes = (f0_tokens.len() + f1_tokens.len()) * 3;
    assert!(pack_a.token_arena_byte_len() == expected_arena_bytes || pack_a.token_arena_byte_len() == expected_arena_bytes + 1);
    assert_eq!(pack_a.fact_tokens(0), f0_tokens);
    assert_eq!(pack_a.fact_tokens(1), f1_tokens);

    // Verify .bsrc media anchor extraction & zero-copy media span projection.
    let anchors = pack_a.fact_media_anchors(0);
    assert_eq!(anchors.len(), 2);
    assert_eq!(anchors[0].anchor_token, BSRC_MEDIA_REF);
    assert_eq!(anchors[1].media_index, Some(0));
    assert_eq!(anchors[1].bsrc_span, Some(span0));
    assert_eq!(
        pack_a.resolve_media_span(0, &bsrc),
        Some(&raw_media_blob[span0.0..span0.1])
    );
    let projected = project_bsrc_media_spans(&pack_a, &bsrc, &[0, 1]);
    assert_eq!(projected.len(), 1);
    assert_eq!(projected[0].0, 0);
    assert_eq!(projected[0].1, &raw_media_blob[span0.0..span0.1]);

    // Cross-modal Block-Max WAND & Query-by-Example on .bpack v2.
    let (vis_hits, _) = pack_a.search_cross_modal_wand(
        &[IMG_START, vis_red, bbox_chart, IMG_END],
        Some(ModalityPlane::VisualSpatial),
        None,
        None,
        5,
    );
    assert_eq!(vis_hits.len(), 1);
    assert_eq!(vis_hits[0].dense_id, 0);

    let (aud_hits, _) = pack_a.search_cross_modal_wand(
        &[AUDIO_START, aud_siren, rvq_voice, AUDIO_END],
        Some(ModalityPlane::AudioRvq),
        None,
        None,
        5,
    );
    assert_eq!(aud_hits.len(), 1);
    assert_eq!(aud_hits[0].dense_id, 1);

    // Build Shard B (blue visual patch) and run zero-retokenize K-way compaction.
    let mut store_b = Store::new();
    let mut index_b = Index::new();
    let mut f2_tokens = tok.encode_text("Blue cooling pipe normal state");
    f2_tokens.extend_from_slice(&[IMG_START, vis_blue, IMG_END]);
    let f2_id: FactId = 2001;
    let fact2 = make_multimodal_fact(f2_id, f2_tokens.clone(), (0, 0));
    index_b.add(&fact2);
    store_b.insert(fact2);
    let bytes_b = compile_to_bytes(&store_b, &index_b, &tok, &BuildOptions::default());
    let pack_b = Bpack::from_bytes(bytes_b).expect("open pack_b");

    let merged_bytes =
        merge_bpacks_to_bytes(&[(&pack_a, None), (&pack_b, None)], &BuildOptions::default())
            .expect("K-way zero-retokenize merge");
    let merged = Bpack::from_bytes(merged_bytes.clone()).expect("open merged");
    assert!(merged.is_u24_arena());
    assert_eq!(merged.num_facts(), 3);

    // 4KiB PagedBpackEdgeView read-back over compacted multimodal shard.
    let page_hashes = compute_page_fnv1a_list(&merged_bytes);
    let fetcher = VirtualByteFetcher::new(merged_bytes);
    let edge_view = PagedBpackEdgeView::open_with_wasm32_budget(fetcher, page_hashes)
        .expect("open PagedBpackEdgeView");
    let mut paged_toks = Vec::new();
    let mut found_all = [false; 3];
    for d in 0..3u32 {
        assert!(edge_view.fact_tokens_into(d, &mut paged_toks).unwrap());
        if paged_toks == f0_tokens {
            found_all[0] = true;
        } else if paged_toks == f1_tokens {
            found_all[1] = true;
        } else if paged_toks == f2_tokens {
            found_all[2] = true;
        }
    }
    assert_eq!(found_all, [true, true, true]);

    // .bfmi BWT backward search over u24 multimodal token subsequences.
    let bfmi_bytes = BfmiIndex::compile_from_bpack_u24_arena(&merged);
    let bfmi = BfmiIndex::from_bytes(bfmi_bytes).expect("open multimodal .bfmi");
    let vis_subseq_hits = bfmi.locate_u24_subsequence(&[IMG_START, vis_red, vis_red], 10);
    assert_eq!(vis_subseq_hits.len(), 1);
    assert_eq!(merged.fact_tokens(vis_subseq_hits[0]), f0_tokens);

    let aud_subseq_hits = bfmi.locate_u24_subsequence(&[aud_siren, rvq_voice], 10);
    assert_eq!(aud_subseq_hits.len(), 1);
    assert_eq!(merged.fact_tokens(aud_subseq_hits[0]), f1_tokens);

    let miss = bfmi.locate_u24_subsequence(&[vis_red, vis_blue], 10);
    assert!(miss.is_empty());
}

// ============================================================================
// #124: Decoder-Bounded Fail-Closed dfa_mask, ModalityVocabProjection in
//       draft_tree, and libbabelea C-ABI Projection Bridge (< 10 us)
// ============================================================================

#[test]
fn issue124_dfa_mask_fail_closed_on_upper_u24_and_decoder_vocab_bound() {
    let tok = O200kTokenizer::new();
    let text = "Sensor reading = 42.5 C at frame.";
    let vis_tok = encode_luma_patch_8x8(&[200u8; 64]);
    let mut mixed_toks = tok.encode_text(text);
    mixed_toks.extend_from_slice(&[IMG_START, vis_tok, IMG_END]);

    let spans = vec![GroundedSpanInput::new("#s0", mixed_toks.clone(), text)];
    // Text-only cl100k_base bound (100,277) and o200k_base bound (200,019).
    let dfa_o200k = GroundedDecodingDfa::build(&tok, &spans).with_decoder_vocab_size(200_019);
    let dfa_cl100k = GroundedDecodingDfa::build(&tok, &spans).with_decoder_vocab_size(100_277);

    let mut mask = VocabBitmask200k::new_empty();

    // Transitioning over an upper u24 multimodal token must fail closed in constrained slots.
    for state in [
        DfaState::SpanTagCitation,
        DfaState::VerbatimQuote,
        DfaState::GroundedNumericOrIdentifier,
    ] {
        dfa_o200k.compute_allowed_vocab_bitmask(state, &[IMG_START, vis_tok], &mut mask);
        assert!(
            mask.is_empty(),
            "constrained state {state:?} must fail-closed on upper u24 transition"
        );
        assert!(!mask.is_allowed(vis_tok));
        assert!(!mask.is_allowed(IMG_START));
    }

    // FreeProse with cl100k_base bound must clear all bits >= 100,277.
    dfa_cl100k.compute_allowed_vocab_bitmask(DfaState::FreeProse, &[vis_tok], &mut mask);
    assert!(mask.is_allowed(100_276));
    assert!(!mask.is_allowed(100_277));
    assert!(!mask.is_allowed(199_998));
    assert!(!mask.is_allowed(vis_tok));
}

#[test]
fn issue124_modality_vocab_projection_draft_tree_and_ffi_under_10us() {
    // Native multimodal decoder maps:
    //   Text BPE:     0..200_000 -> identity
    //   Visual patch: 0x10_0000..0x10_1000 -> 200_000..204_096
    //   Framing:      0xF0_0000..0xF0_0020 -> 204_096..204_128
    let vis_rule = ModalityProjectionRule::new(0x0010_0000, 200_000, 4096);
    let frame_rule = ModalityProjectionRule::new(0x00F0_0000, 204_096, 32);

    // Reject overlapping rules.
    let mut bad_proj = ModalityVocabProjection::new(200_000);
    assert!(bad_proj.add_rule(vis_rule));
    assert!(!bad_proj.add_rule(ModalityProjectionRule::new(0x0010_0500, 210_000, 100)));
    assert!(!bad_proj.add_rule(ModalityProjectionRule::new(0x0020_0000, 200_500, 100)));

    let proj = ModalityVocabProjection::new(200_000)
        .with_rule(vis_rule)
        .unwrap()
        .with_rule(frame_rule)
        .unwrap();

    // Exact bidirectional O(1) mapping check.
    assert_eq!(proj.to_decoder(42), Some(42));
    assert_eq!(proj.from_decoder(42), Some(42));
    assert_eq!(proj.to_decoder(0x0010_000A), Some(200_010));
    assert_eq!(proj.from_decoder(200_010), Some(0x0010_000A));
    assert_eq!(proj.to_decoder(IMG_START), Some(204_096));
    assert_eq!(proj.from_decoder(204_096), Some(IMG_START));
    assert_eq!(proj.to_decoder(0x0040_0001), None); // unmapped audio plane -> fail closed

    // Populate DraftTreeArena with interleaved text + mapped visual + unmapped audio tail.
    let mut arena = DraftTreeArena::new();
    let fact_seq: Vec<TokenId> = vec![
        100,
        200,
        IMG_START,
        0x0010_0001,
        0x0010_0002,
        0x0010_0003,
        IMG_END,
        0x0040_0099, // unmapped audio token -> must be pruned fail-closed
        0x0010_0004,
    ];
    arena.push_fact_tokens(&fact_seq).unwrap();

    let decoder_prefix = [100u32, 200u32, 204_096u32]; // [100, 200, IMG_START]
    let cfg = DraftTreeConfig::default();
    let tree = build_projected_continuation_draft_tree(&arena, &decoder_prefix, &proj, &cfg);
    assert_eq!(tree.len(), 4);
    let emitted: Vec<u32> = tree.nodes().iter().map(|n| n.token).collect();
    assert_eq!(emitted, vec![200_001, 200_002, 200_003, 204_097]);

    // Warm-path latency check (< 10 us per projected draft tree construction).
    let mut scratch_tree = ContinuationDraftTree::empty();
    let iters = 2_000u32;
    let start = Instant::now();
    for _ in 0..iters {
        build_projected_continuation_draft_tree_into(
            &arena,
            &decoder_prefix,
            &proj,
            &cfg,
            &mut scratch_tree,
        );
    }
    let avg_ns = start.elapsed().as_nanos() / (iters as u128);
    assert!(
        avg_ns < 10_000,
        "projected multimodal draft tree exceeded 10 us budget: avg {avg_ns} ns"
    );

    // End-to-end libbabelea C-ABI verification.
    unsafe {
        let draft_h = babelea_draft_handle_new();
        assert!(!draft_h.is_null());
        assert_eq!(
            babelea_draft_handle_push_fact(draft_h, fact_seq.as_ptr(), fact_seq.len()),
            BABELEA_OK
        );

        let c_rules = [
            BabeleaProjectionRule::new(0x0010_0000, 200_000, 4096),
            BabeleaProjectionRule::new(0x00F0_0000, 204_096, 32),
        ];
        let proj_h = babelea_projection_handle_new(200_000, c_rules.as_ptr(), c_rules.len());
        assert!(!proj_h.is_null());

        let mut mapped_dec = 0u32;
        assert_eq!(
            babelea_projection_to_decoder(proj_h, 0x0010_0002, &mut mapped_dec),
            BABELEA_OK
        );
        assert_eq!(mapped_dec, 200_002);
        let mut mapped_bab = 0u32;
        assert_eq!(
            babelea_projection_from_decoder(proj_h, 200_002, &mut mapped_bab),
            BABELEA_OK
        );
        assert_eq!(mapped_bab, 0x0010_0002);
        assert_eq!(
            babelea_projection_to_decoder(proj_h, 0x0040_0099, &mut mapped_dec),
            BABELEA_ERR_UNMAPPED_TOKEN
        );

        let mut out_nodes = [BabeleaDraftNode::default(); 32];
        let mut out_written = 0usize;
        assert_eq!(
            babelea_draft_propose_projected(
                draft_h,
                proj_h,
                decoder_prefix.as_ptr(),
                decoder_prefix.len(),
                std::ptr::null(),
                out_nodes.as_mut_ptr(),
                out_nodes.len(),
                &mut out_written,
            ),
            BABELEA_OK
        );
        assert_eq!(out_written, 4);
        let ffi_tokens: Vec<u32> = out_nodes[..out_written].iter().map(|n| n.token).collect();
        assert_eq!(ffi_tokens, vec![200_001, 200_002, 200_003, 204_097]);

        // Bounded DFA C-ABI check.
        let sid = b"#s0";
        let verbatim = b"Latency is 9.5 us.";
        let span = BabeleaSpanInput {
            span_id_ptr: sid.as_ptr(),
            span_id_len: sid.len(),
            tokens_ptr: fact_seq.as_ptr(),
            tokens_len: fact_seq.len(),
            verbatim_ptr: verbatim.as_ptr(),
            verbatim_len: verbatim.len(),
        };
        let dfa_h = babelea_dfa_handle_new_bounded(&span, 1, 100_277);
        assert!(!dfa_h.is_null());

        let mut words = vec![0u64; BABELEA_VOCAB_200K_WORDS];
        let upper_recent = [IMG_START, 0x0010_0001u32];
        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa_h,
                BABELEA_DFA_VERBATIM_QUOTE,
                upper_recent.as_ptr(),
                upper_recent.len(),
                words.as_mut_ptr(),
                words.len(),
            ),
            BABELEA_OK
        );
        assert!(words.iter().all(|&w| w == 0));

        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa_h,
                BABELEA_DFA_GROUNDED_NUMERIC_OR_IDENTIFIER,
                upper_recent.as_ptr(),
                upper_recent.len(),
                words.as_mut_ptr(),
                words.len(),
            ),
            BABELEA_OK
        );
        assert!(words.iter().all(|&w| w == 0));

        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa_h,
                BABELEA_DFA_FREE_PROSE,
                upper_recent.as_ptr(),
                upper_recent.len(),
                words.as_mut_ptr(),
                words.len(),
            ),
            BABELEA_OK
        );
        // Bit 100,277 must be 0.
        assert_eq!((words[100_277 >> 6] >> (100_277 & 63)) & 1, 0);

        babelea_dfa_handle_free(dfa_h);
        babelea_projection_handle_free(proj_h);
        babelea_draft_handle_free(draft_h);
    }
}
