//! Phase 17 (#127 / #129): Pure-Integer Deterministic 8x8 Block SAD
//! Motion-Vector & Scene-Cut Video Tokenizer Integration Tests.

use babelea::atomize::bfmi::BfmiIndex;
use babelea::bpack::{compile_to_bytes, Bpack, BuildOptions};
use babelea::fact::{Fact, FactId, FactKind, SourceRef, TokenBlock, TokenId};
use babelea::index::Index;
use babelea::store::Store;
use babelea::tokenizer::multimodal::{
    decode_bsrc_media_anchor, ModalityPlane, BSRC_MEDIA_ANCHOR_BASE, IMG_END, IMG_START,
    VISUAL_PATCH_BASE, VISUAL_PATCH_END,
};
use babelea::tokenizer::spatial_morton::{
    decode_point2d_morton10, BBOX_MORTON_BASE, BBOX_MORTON_END, POINT2D_MORTON_BASE,
    POINT2D_MORTON_END,
};
use babelea::tokenizer::video_motion::{
    decode_motion_token, encode_video_frame_diff, encode_video_sequence_diffs, is_motion_token,
    pack_motion_token, rgb_to_luma_bt601, MotionConfig, MotionDirection, MotionError,
    QuantizedMotionBlock, MAX_BLOCK_SAD, VIDEO_MOTION_BASE, VIDEO_MOTION_END,
};
use babelea::tokenizer::{O200kTokenizer, Tokenizer};

/// Generate a deterministic 2D-textured RGB24 frame evaluated at `(x - shift_x, y - shift_y)`.
///
/// Shifting `(shift_x, shift_y)` positively moves the image content right (`+x`, East)
/// and down (`+y`, South) across frames.
fn make_textured_frame(width: u32, height: u32, shift_x: i32, shift_y: i32) -> Vec<u8> {
    let mut rgb = vec![0u8; (width as usize) * (height as usize) * 3];
    for y in 0..height as i32 {
        for x in 0..width as i32 {
            let sx = x - shift_x;
            let sy = y - shift_y;
            // Distinct 2D periodic pattern with strong horizontal + vertical gradients
            // and non-aliased period (16x16) so 8x8 blocks have unambiguous motion minima.
            let gx = ((sx.rem_euclid(16)) * 16) as u8;
            let gy = ((sy.rem_euclid(16)) * 16) as u8;
            let checker = if ((sx.div_euclid(4) + sy.div_euclid(4)) & 1) == 0 {
                40u8
            } else {
                0u8
            };
            let v = gx.wrapping_div(2).saturating_add(gy.wrapping_div(2)).saturating_add(checker);
            let idx = ((y as usize) * (width as usize) + (x as usize)) * 3;
            rgb[idx] = v;
            rgb[idx + 1] = v;
            rgb[idx + 2] = v;
        }
    }
    rgb
}

fn make_solid_frame(width: u32, height: u32, r: u8, g: u8, b: u8) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
    for _ in 0..(width as usize * height as usize) {
        rgb.push(r);
        rgb.push(g);
        rgb.push(b);
    }
    rgb
}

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
            pack: "phase17_video_motion".to_string(),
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
fn token_range_non_collision_and_roundtrip() {
    let dirs = [
        MotionDirection::Static,
        MotionDirection::East,
        MotionDirection::SouthEast,
        MotionDirection::South,
        MotionDirection::SouthWest,
        MotionDirection::West,
        MotionDirection::NorthWest,
        MotionDirection::North,
        MotionDirection::NorthEast,
    ];

    for dir in dirs {
        let (dx, dy) = dir.to_dx_dy();
        assert_eq!(MotionDirection::from_dx_dy(dx, dy), dir);

        for mag in 0..=3u8 {
            for res in 0..=3u8 {
                let block = QuantizedMotionBlock {
                    direction: dir,
                    magnitude: mag,
                    residual: res,
                };
                let tok = pack_motion_token(block);
                assert!(
                    (0x00F0_F000..=0x00F0_FFFF).contains(&tok),
                    "token {tok:#X} outside reserved 0xF0_F000..=0xF0_FFFF visual-motion range"
                );
                assert!(
                    (VIDEO_MOTION_BASE..=VIDEO_MOTION_END).contains(&tok),
                    "token {tok:#X} outside reserved visual-motion range"
                );
                assert!(
                    !(VISUAL_PATCH_BASE..=VISUAL_PATCH_END).contains(&tok),
                    "token {tok:#X} collided with visual patch range"
                );
                assert!(
                    !(BBOX_MORTON_BASE..=BBOX_MORTON_END).contains(&tok),
                    "token {tok:#X} collided with BBox Morton range"
                );
                assert!(
                    !(POINT2D_MORTON_BASE..=POINT2D_MORTON_END).contains(&tok),
                    "token {tok:#X} collided with Point2D Morton range"
                );
                assert!(
                    decode_point2d_morton10(tok).is_none(),
                    "token {tok:#X} falsely decoded as Point2D Morton"
                );
                assert!(
                    decode_bsrc_media_anchor(tok).is_none(),
                    "token {tok:#X} falsely decoded as .bsrc media anchor"
                );
                assert!(
                    !(0x00F0_0100..=0x00F0_EFFF).contains(&tok),
                    "token {tok:#X} collided with video framing/PTS range"
                );
                assert_eq!(
                    ModalityPlane::classify(tok),
                    Some(ModalityPlane::FramingMediaAnchor)
                );
                assert_eq!(
                    ModalityPlane::from_u24_branchless(tok),
                    ModalityPlane::FramingMediaAnchor
                );
                assert!(is_motion_token(tok));
                assert_eq!(decode_motion_token(tok), Some(block));
            }
        }
    }

    // Invalid direction codes (9..=15), reserved upper bits, and out-of-range tokens must fail decode.
    assert_eq!(decode_motion_token(VIDEO_MOTION_BASE - 1), None);
    assert_eq!(decode_motion_token(VIDEO_MOTION_END + 1), None);
    assert_eq!(decode_motion_token(VIDEO_MOTION_BASE | (9 << 4)), None);
    assert_eq!(decode_motion_token(VIDEO_MOTION_BASE | (1 << 8)), None);
    assert_eq!(VIDEO_MOTION_BASE, 0x00F0_F000);
    assert_eq!(VIDEO_MOTION_END, 0x00F0_FFFF);
    assert!(!is_motion_token(VISUAL_PATCH_BASE));
    assert!(!is_motion_token(BBOX_MORTON_BASE));
    assert!(!is_motion_token(POINT2D_MORTON_BASE));
    assert!(!is_motion_token(BSRC_MEDIA_ANCHOR_BASE));
}

#[test]
fn motion_subrange_exhaustive_zero_collision_regression() {
    // Exhaustively verify all 4,096 IDs in 0xF0_F000..=0xF0_FFFF never collide with
    // Point2D Morton (0x30_0000..=0x3F_FFFF), video framing/PTS (0xF0_0100..=0xF0_EFFF),
    // or .bsrc media anchors (0xF1_0000..=0xFF_FFFE).
    for tok in VIDEO_MOTION_BASE..=VIDEO_MOTION_END {
        assert!((0x00F0_F000..=0x00F0_FFFF).contains(&tok));
        assert!(decode_point2d_morton10(tok).is_none());
        assert!(decode_bsrc_media_anchor(tok).is_none());
        assert!(!(0x00F0_0100..=0x00F0_EFFF).contains(&tok));
    }
}

#[test]
fn static_frames_suppressed_and_sequence_compresses() {
    let w = 32;
    let h = 32;
    let f0 = make_textured_frame(w, h, 0, 0);
    let mut f1_tiny_noise = f0.clone();
    // Perturb every pixel by +1 luma -> block SAD = 64 <= default static_frame_threshold (128).
    for b in &mut f1_tiny_noise {
        *b = b.saturating_add(1);
    }
    let f2_pan = make_textured_frame(w, h, 2, 0);

    let cfg = MotionConfig::default();

    // Exact duplicate frame -> static, zero tokens emitted.
    let dup = encode_video_frame_diff(&f0, &f0, w, h, cfg).unwrap();
    assert!(dup.is_static);
    assert!(!dup.is_scene_cut);
    assert_eq!(dup.mean_sad, 0);
    assert!(dup.motion_tokens.is_empty());

    // Sub-threshold noise -> still suppressed as static.
    let noisy = encode_video_frame_diff(&f0, &f1_tiny_noise, w, h, cfg).unwrap();
    assert!(noisy.is_static);
    assert!(!noisy.is_scene_cut);
    assert!(noisy.mean_sad <= cfg.static_frame_threshold);
    assert!(noisy.motion_tokens.is_empty());

    // Sequence of 5 static frames followed by 1 motion frame -> only 1 transition emits tokens.
    let seq = [
        f0.as_slice(),
        f0.as_slice(),
        f1_tiny_noise.as_slice(),
        f0.as_slice(),
        f0.as_slice(),
        f2_pan.as_slice(),
    ];
    let diffs = encode_video_sequence_diffs(&seq, w, h, cfg).unwrap();
    assert_eq!(diffs.len(), 5);
    let static_count = diffs.iter().filter(|d| d.is_static).count();
    let total_tokens: usize = diffs.iter().map(|d| d.motion_tokens.len()).sum();
    assert_eq!(static_count, 4);
    assert_eq!(total_tokens, 16); // 4x4 grid of 8x8 blocks from the single moving transition.
}

#[test]
fn horizontal_vertical_and_diagonal_pan_direction_classification() {
    let w = 32;
    let h = 32;
    let stride = 2i32;
    let cfg = MotionConfig {
        search_stride: stride as u32,
        block_static_threshold: 64,
        static_frame_threshold: 64,
        scene_cut_threshold: 12_000,
    };

    let base = make_textured_frame(w, h, 0, 0);

    let cases = [
        ("east", stride, 0, MotionDirection::East),
        ("west", -stride, 0, MotionDirection::West),
        ("south", 0, stride, MotionDirection::South),
        ("north", 0, -stride, MotionDirection::North),
        ("southeast", stride, stride, MotionDirection::SouthEast),
        ("northwest", -stride, -stride, MotionDirection::NorthWest),
    ];

    for (label, sx, sy, expected_dir) in cases {
        let shifted = make_textured_frame(w, h, sx, sy);
        let out = encode_video_frame_diff(&base, &shifted, w, h, cfg).unwrap();
        assert!(!out.is_static, "{label}: pan should not be static");
        assert!(!out.is_scene_cut, "{label}: pan should not be a scene cut");
        assert_eq!(out.motion_tokens.len(), 16, "{label}: 4x4 blocks expected");

        // Inspect the 2x2 interior blocks (bx in 1..3, by in 1..3) away from clamped frame borders.
        for by in 1..3usize {
            for bx in 1..3usize {
                let tok = out.motion_tokens[by * 4 + bx];
                let decoded = decode_motion_token(tok).expect("valid motion token");
                assert_eq!(
                    decoded.direction, expected_dir,
                    "{label}: block ({bx},{by}) expected {expected_dir:?}, got {:?}",
                    decoded.direction
                );
                assert!(
                    decoded.magnitude >= 1,
                    "{label}: moving block must have non-zero magnitude"
                );
                assert_eq!(
                    decoded.residual, 0,
                    "{label}: exact integer pan should have zero post-compensation residual"
                );
            }
        }
    }
}

#[test]
fn abrupt_scene_cut_detection_and_threshold_boundary() {
    let w = 24;
    let h = 24;
    let dark = make_solid_frame(w, h, 16, 16, 16);
    let bright = make_solid_frame(w, h, 232, 232, 232);

    let cfg = MotionConfig::default();
    let out = encode_video_frame_diff(&dark, &bright, w, h, cfg).unwrap();
    let expected_sad = (rgb_to_luma_bt601(232, 232, 232) - rgb_to_luma_bt601(16, 16, 16)) as u32 * 64;
    assert_eq!(out.mean_sad, expected_sad);
    assert!(out.mean_sad <= MAX_BLOCK_SAD);
    assert!(out.is_scene_cut);
    assert!(!out.is_static);
    assert_eq!(out.motion_tokens.len(), 9); // 3x3 blocks
    for &tok in &out.motion_tokens {
        let blk = decode_motion_token(tok).unwrap();
        assert_eq!(blk.residual, 3, "scene cut blocks must have max residual energy");
    }

    // Exact boundary check: mean_sad == scene_cut_threshold is NOT a scene cut; threshold - 1 IS.
    let at_threshold = MotionConfig {
        scene_cut_threshold: expected_sad,
        ..cfg
    };
    let below_threshold = MotionConfig {
        scene_cut_threshold: expected_sad - 1,
        ..cfg
    };
    assert!(!encode_video_frame_diff(&dark, &bright, w, h, at_threshold)
        .unwrap()
        .is_scene_cut);
    assert!(encode_video_frame_diff(&dark, &bright, w, h, below_threshold)
        .unwrap()
        .is_scene_cut);
}

#[test]
fn dimension_mismatch_overflow_and_invalid_config_fail_closed() {
    let cfg = MotionConfig::default();

    // Zero dimensions.
    assert_eq!(
        encode_video_frame_diff(&[], &[], 0, 16, cfg).unwrap_err(),
        MotionError::ZeroDimensions
    );
    assert_eq!(
        encode_video_frame_diff(&[], &[], 16, 0, cfg).unwrap_err(),
        MotionError::ZeroDimensions
    );

    // Overflowing dimensions (rejected fail-closed before any allocation).
    assert_eq!(
        encode_video_frame_diff(&[], &[], u32::MAX, u32::MAX, cfg).unwrap_err(),
        MotionError::DimensionOverflow
    );

    // Buffer length mismatches (short prev, short curr, extra trailing byte).
    let valid = vec![0u8; 8 * 8 * 3];
    let short = vec![0u8; 8 * 8 * 3 - 1];
    let long = vec![0u8; 8 * 8 * 3 + 1];
    assert_eq!(
        encode_video_frame_diff(&short, &valid, 8, 8, cfg).unwrap_err(),
        MotionError::BufferLengthMismatch {
            expected: 192,
            prev_len: 191,
            curr_len: 192,
        }
    );
    assert_eq!(
        encode_video_frame_diff(&valid, &long, 8, 8, cfg).unwrap_err(),
        MotionError::BufferLengthMismatch {
            expected: 192,
            prev_len: 192,
            curr_len: 193,
        }
    );

    // Invalid MotionConfig.
    assert_eq!(
        encode_video_frame_diff(
            &valid,
            &valid,
            8,
            8,
            MotionConfig {
                search_stride: 0,
                ..cfg
            }
        )
        .unwrap_err(),
        MotionError::InvalidConfig
    );
    assert_eq!(
        encode_video_frame_diff(
            &valid,
            &valid,
            8,
            8,
            MotionConfig {
                static_frame_threshold: 5_000,
                scene_cut_threshold: 4_000,
                ..cfg
            }
        )
        .unwrap_err(),
        MotionError::InvalidConfig
    );

    // Non-multiple-of-8 dimensions succeed cleanly with border clamping.
    let odd_a = make_textured_frame(13, 11, 0, 0);
    let odd_b = make_textured_frame(13, 11, 2, 0);
    let odd_out = encode_video_frame_diff(&odd_a, &odd_b, 13, 11, cfg).unwrap();
    assert_eq!(odd_out.motion_tokens.len(), 4); // ceil(13/8) * ceil(11/8) = 2 * 2
}

#[test]
fn bit_exact_determinism_across_repeated_runs() {
    let w = 32;
    let h = 24;
    let f0 = make_textured_frame(w, h, 0, 0);
    let f1 = make_textured_frame(w, h, 2, -2);
    let cfg = MotionConfig::default();

    let first = encode_video_frame_diff(&f0, &f1, w, h, cfg).unwrap();
    for _ in 0..8 {
        let again = encode_video_frame_diff(&f0, &f1, w, h, cfg).unwrap();
        assert_eq!(again, first);
    }
    assert!(!first.is_static);
    assert!(!first.motion_tokens.is_empty());
    assert!(first.motion_tokens.iter().all(|&t| is_motion_token(t)));
}

#[test]
fn bpack_v2_and_bfmi_motion_subsequence_search() {
    let tok = O200kTokenizer::new();
    let w = 32;
    let h = 32;
    let cfg = MotionConfig {
        search_stride: 2,
        block_static_threshold: 64,
        static_frame_threshold: 64,
        scene_cut_threshold: 12_000,
    };

    let base = make_textured_frame(w, h, 0, 0);
    let east = make_textured_frame(w, h, 2, 0);
    let south = make_textured_frame(w, h, 0, 2);
    let dark = make_solid_frame(w, h, 10, 10, 10);
    let bright = make_solid_frame(w, h, 240, 240, 240);

    let east_diff = encode_video_frame_diff(&base, &east, w, h, cfg).unwrap();
    let south_diff = encode_video_frame_diff(&base, &south, w, h, cfg).unwrap();
    let cut_diff = encode_video_frame_diff(&dark, &bright, w, h, cfg).unwrap();

    let mut store = Store::new();
    let mut index = Index::new();

    let mut clip_east = tok.encode_text("Camera pan east along corridor");
    clip_east.push(IMG_START);
    clip_east.extend_from_slice(&east_diff.motion_tokens);
    clip_east.push(IMG_END);

    let mut clip_south = tok.encode_text("Camera tilt south toward floor");
    clip_south.push(IMG_START);
    clip_south.extend_from_slice(&south_diff.motion_tokens);
    clip_south.push(IMG_END);

    let mut clip_cut = tok.encode_text("Abrupt scene cut to daylight");
    clip_cut.push(IMG_START);
    clip_cut.extend_from_slice(&cut_diff.motion_tokens);
    clip_cut.push(IMG_END);

    let f_east = make_video_fact(101, clip_east.clone());
    let f_south = make_video_fact(102, clip_south.clone());
    let f_cut = make_video_fact(103, clip_cut.clone());

    index.add(&f_east);
    index.add(&f_south);
    index.add(&f_cut);
    store.insert(f_east);
    store.insert(f_south);
    store.insert(f_cut);

    let bpack_bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let pack = Bpack::from_bytes(bpack_bytes).expect("open .bpack v2 with motion tokens");
    assert!(pack.is_u24_arena(), "must store motion tokens in 3B/token u24 arena");
    assert_eq!(pack.num_facts(), 3);

    let bfmi_bytes = BfmiIndex::compile_from_bpack_u24_arena(&pack);
    let bfmi = BfmiIndex::from_bytes(bfmi_bytes).expect("open .bfmi over motion tokens");

    // Search for the interior East-pan motion token subsequence (blocks 5, 6 in 4x4 grid).
    let east_query = &east_diff.motion_tokens[5..7];
    let east_hits = bfmi.locate_u24_subsequence(east_query, 10);
    assert_eq!(east_hits.len(), 1);
    assert_eq!(pack.fact_tokens(east_hits[0]), clip_east);

    // Search for the interior South-pan motion token subsequence (blocks 5, 6 in 4x4 grid).
    let south_query = &south_diff.motion_tokens[5..7];
    let south_hits = bfmi.locate_u24_subsequence(south_query, 10);
    assert_eq!(south_hits.len(), 1);
    assert_eq!(pack.fact_tokens(south_hits[0]), clip_south);

    // Search for the scene-cut motion token subsequence.
    let cut_query = &cut_diff.motion_tokens[0..4];
    let cut_hits = bfmi.locate_u24_subsequence(cut_query, 10);
    assert_eq!(cut_hits.len(), 1);
    assert_eq!(pack.fact_tokens(cut_hits[0]), clip_cut);

    // Unseen NorthWest motion subsequence returns zero hits.
    let unseen = pack_motion_token(QuantizedMotionBlock {
        direction: MotionDirection::NorthWest,
        magnitude: 3,
        residual: 0,
    });
    assert!(bfmi.locate_u24_subsequence(&[unseen, unseen], 10).is_empty());
}
