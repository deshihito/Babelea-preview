//! Phase 17 (v0.5.0, Epic #127 / Sub-issue #128):
//! Zero-dependency pure-Rust PPM (P6/P5) and BMP (24/32-bit uncompressed)
//! raster image decoder & Phase 16 visual-token / `.bpack` v2 integration tests.

use babelea::bpack::{compile_to_bytes, Bpack, BsrcStore, BuildOptions};
use babelea::fact::{Fact, FactId, FactKind, SourceRef, TokenBlock, TokenId};
use babelea::index::Index;
use babelea::ingest::media_raster::{
    decode_bmp, decode_ppm_pgm, decode_raster, raster_to_visual_tokens, DecodedRgbImage,
    RasterDecodeError, MAX_DECODE_PIXELS,
};
use babelea::store::Store;
use babelea::tokenizer::multimodal::{
    encode_bsrc_media_anchor, encode_rgb_image_patches, ModalityPlane, BSRC_MEDIA_REF, IMG_END,
    IMG_ROW, IMG_START, VISUAL_PATCH_BASE, VISUAL_PATCH_END,
};
use babelea::tokenizer::{O200kTokenizer, Tokenizer};

/// Helper: build a valid P6 PPM byte buffer from RGB24 pixels.
fn build_ppm_p6(width: u32, height: u32, rgb24: &[u8]) -> Vec<u8> {
    let mut out = format!("P6\n{width} {height}\n255\n").into_bytes();
    out.extend_from_slice(rgb24);
    out
}

/// Helper: build a valid P5 PGM byte buffer from 8-bit grayscale pixels.
fn build_pgm_p5(width: u32, height: u32, gray: &[u8]) -> Vec<u8> {
    let mut out = format!("P5\n{width} {height}\n255\n").into_bytes();
    out.extend_from_slice(gray);
    out
}

/// Helper: build an uncompressed BMP (`BI_RGB = 0`) from top-down RGB24 pixels.
///
/// - `dib_size`: 40 (`BITMAPINFOHEADER`), 108 (`BITMAPV4HEADER`), or 124 (`BITMAPV5HEADER`).
/// - `bpp`: `24` (BGR) or `32` (BGRA, alpha set to `0xAB`).
/// - `top_down`: if true, writes negative `biHeight`; otherwise bottom-up positive `biHeight`.
/// - `pad_byte`: byte value written into 4-byte row padding slots (non-zero to test stride skipping).
fn build_bmp(
    width: u32,
    height: u32,
    rgb24: &[u8],
    dib_size: u32,
    bpp: u16,
    top_down: bool,
    pad_byte: u8,
) -> Vec<u8> {
    assert!(dib_size >= 40);
    assert!(bpp == 24 || bpp == 32);
    let bpp_bytes = (bpp / 8) as usize;
    let w = width as usize;
    let h = height as usize;
    let raw_row = w * bpp_bytes;
    let stride = (raw_row + 3) & !3;
    let pad_len = stride - raw_row;
    let pixel_offset = 14u32 + dib_size;
    let pixel_data_size = (stride * h) as u32;
    let file_size = pixel_offset + pixel_data_size;

    let mut out = Vec::with_capacity(file_size as usize);
    // BITMAPFILEHEADER (14 bytes)
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&file_size.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // bfReserved1
    out.extend_from_slice(&0u16.to_le_bytes()); // bfReserved2
    out.extend_from_slice(&pixel_offset.to_le_bytes());

    // DIB header (BITMAPINFOHEADER + optional V4/V5 tail)
    out.extend_from_slice(&dib_size.to_le_bytes());
    out.extend_from_slice(&(width as i32).to_le_bytes());
    let bi_height = if top_down {
        -(height as i32)
    } else {
        height as i32
    };
    out.extend_from_slice(&bi_height.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // biPlanes
    out.extend_from_slice(&bpp.to_le_bytes()); // biBitCount
    out.extend_from_slice(&0u32.to_le_bytes()); // biCompression = BI_RGB
    out.extend_from_slice(&pixel_data_size.to_le_bytes()); // biSizeImage
    out.extend_from_slice(&2835i32.to_le_bytes()); // biXPelsPerMeter
    out.extend_from_slice(&2835i32.to_le_bytes()); // biYPelsPerMeter
    out.extend_from_slice(&0u32.to_le_bytes()); // biClrUsed
    out.extend_from_slice(&0u32.to_le_bytes()); // biClrImportant
    if dib_size > 40 {
        out.resize(14 + dib_size as usize, 0u8);
    }

    // Pixel rows
    for row_idx in 0..h {
        let src_y = if top_down { row_idx } else { h - 1 - row_idx };
        for x in 0..w {
            let idx = (src_y * w + x) * 3;
            let r = rgb24[idx];
            let g = rgb24[idx + 1];
            let b = rgb24[idx + 2];
            out.push(b);
            out.push(g);
            out.push(r);
            if bpp == 32 {
                out.push(0xAB);
            }
        }
        for _ in 0..pad_len {
            out.push(pad_byte);
        }
    }
    out
}

fn make_fact(id: FactId, tokens: Vec<TokenId>, span: (usize, usize)) -> Fact {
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
            pack: "phase17_raster".to_string(),
            span,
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

// ============================================================================
// 1. PPM (P6) & PGM (P5) Decoding
// ============================================================================

#[test]
fn p6_ppm_decodes_with_comments_whitespace_and_binary_leading_hash() {
    // First pixel starts with 0x23 ('#'), 0x20 (' '), 0x0A ('\n') to ensure
    // the parser consumes ONLY the single whitespace byte after maxval.
    let pixels: Vec<u8> = vec![
        b'#', b' ', b'\n', // (0,0)
        255, 0, 128, // (1,0)
        10, 20, 30, // (0,1)
        0, 255, 64, // (1,1)
    ];
    let mut raw = Vec::new();
    raw.extend_from_slice(b"P6\n# header comment 1\n\t2 # inline width comment\r\n  2\n# before maxval\n255\n");
    raw.extend_from_slice(&pixels);

    let img = decode_ppm_pgm(&raw).expect("valid P6 with comments");
    assert_eq!(img.width, 2);
    assert_eq!(img.height, 2);
    assert_eq!(img.rgb24, pixels);

    // Auto-detect should match identically.
    assert_eq!(decode_raster(&raw).unwrap(), img);
}

#[test]
fn p6_ppm_comment_immediately_after_maxval() {
    let pixels = vec![12, 34, 56];
    let mut raw = b"P6 1 1 255# trailing comment\n".to_vec();
    raw.extend_from_slice(&pixels);

    let img = decode_ppm_pgm(&raw).expect("P6 with comment after maxval");
    assert_eq!(
        img,
        DecodedRgbImage {
            width: 1,
            height: 1,
            rgb24: pixels,
        }
    );
}

#[test]
fn p5_pgm_expands_grayscale_to_rgb24_and_bridges_tokens() {
    let gray = vec![0u8, 64, 128, 192, 255, 42];
    let mut raw = b"P5\n# grayscale test\n3 2\n255\t".to_vec();
    raw.extend_from_slice(&gray);

    let img = decode_raster(&raw).expect("valid P5");
    assert_eq!(img.width, 3);
    assert_eq!(img.height, 2);
    let expected_rgb: Vec<u8> = gray.iter().flat_map(|&g| [g, g, g]).collect();
    assert_eq!(img.rgb24, expected_rgb);

    let plain_pgm = build_pgm_p5(3, 2, &gray);
    assert_eq!(decode_raster(&plain_pgm).unwrap(), img);

    let tokens = raster_to_visual_tokens(&raw).expect("P5 visual tokens");
    assert_eq!(tokens, encode_rgb_image_patches(&expected_rgb, 3, 2));
}

// ============================================================================
// 2. BMP (24-bit BGR & 32-bit BGRA, bottom-up & top-down, odd width padding)
// ============================================================================

#[test]
fn bmp_24bit_bottom_up_and_top_down_odd_width_padding() {
    // 3x2 image: 24-bit raw row = 9 bytes -> 12-byte stride (3 bytes padding per row).
    let rgb = vec![
        // Row 0 (top):
        255, 0, 0, // (0,0) red
        0, 255, 0, // (1,0) green
        0, 0, 255, // (2,0) blue
        // Row 1 (bottom):
        10, 20, 30, // (0,1)
        40, 50, 60, // (1,1)
        70, 80, 90, // (2,1)
    ];

    let bmp_bottom_up = build_bmp(3, 2, &rgb, 40, 24, false, 0xEE);
    let bmp_top_down = build_bmp(3, 2, &rgb, 40, 24, true, 0xCC);

    let dec_bu = decode_bmp(&bmp_bottom_up).expect("24-bit bottom-up BMP");
    let dec_td = decode_bmp(&bmp_top_down).expect("24-bit top-down BMP");

    assert_eq!(dec_bu.width, 3);
    assert_eq!(dec_bu.height, 2);
    assert_eq!(dec_bu.rgb24, rgb);
    assert_eq!(dec_td, dec_bu);

    // 1x1 odd width (raw 3 bytes -> stride 4 bytes, 1 padding byte)
    let rgb_1x1 = vec![0x11, 0x22, 0x33];
    let bmp_1x1 = build_bmp(1, 1, &rgb_1x1, 40, 24, false, 0xFF);
    let dec_1x1 = decode_raster(&bmp_1x1).expect("1x1 24-bit BMP");
    assert_eq!(dec_1x1.rgb24, rgb_1x1);
}

#[test]
fn bmp_32bit_bgra_v4_v5_headers_bottom_up_and_top_down() {
    let rgb = vec![
        200, 100, 50, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150,
    ];
    // 3x2 with BITMAPV4HEADER (108 bytes) bottom-up and BITMAPV5HEADER (124 bytes) top-down.
    let bmp_v4 = build_bmp(3, 2, &rgb, 108, 32, false, 0x00);
    let bmp_v5 = build_bmp(3, 2, &rgb, 124, 32, true, 0x00);

    let dec_v4 = decode_raster(&bmp_v4).expect("32-bit V4 bottom-up BMP");
    let dec_v5 = decode_raster(&bmp_v5).expect("32-bit V5 top-down BMP");

    assert_eq!(dec_v4.width, 3);
    assert_eq!(dec_v4.height, 2);
    assert_eq!(dec_v4.rgb24, rgb);
    assert_eq!(dec_v5, dec_v4);
}

#[test]
fn cross_format_equivalence_ppm_and_bmp_produce_identical_visual_tokens() {
    // 16x16 deterministic gradient pattern (2x2 = 4 visual patches).
    let w = 16u32;
    let h = 16u32;
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            rgb.push((x * 16) as u8);
            rgb.push((y * 16) as u8);
            rgb.push(((x + y) * 8) as u8);
        }
    }

    let ppm = build_ppm_p6(w, h, &rgb);
    let bmp24_bu = build_bmp(w, h, &rgb, 40, 24, false, 0x55);
    let bmp24_td = build_bmp(w, h, &rgb, 40, 24, true, 0xAA);
    let bmp32_v5 = build_bmp(w, h, &rgb, 124, 32, false, 0x00);

    let tok_ppm = raster_to_visual_tokens(&ppm).unwrap();
    let tok_bmp24_bu = raster_to_visual_tokens(&bmp24_bu).unwrap();
    let tok_bmp24_td = raster_to_visual_tokens(&bmp24_td).unwrap();
    let tok_bmp32_v5 = raster_to_visual_tokens(&bmp32_v5).unwrap();
    let tok_direct = encode_rgb_image_patches(&rgb, w as usize, h as usize);

    assert_eq!(tok_ppm, tok_direct);
    assert_eq!(tok_bmp24_bu, tok_direct);
    assert_eq!(tok_bmp24_td, tok_direct);
    assert_eq!(tok_bmp32_v5, tok_direct);

    // 16x16 => IMG_START + 2 patches + IMG_ROW + 2 patches + IMG_END = 7 tokens.
    assert_eq!(tok_ppm.len(), 7);
    assert_eq!(tok_ppm[0], IMG_START);
    assert_eq!(tok_ppm[3], IMG_ROW);
    assert_eq!(tok_ppm[6], IMG_END);
    for &t in &[tok_ppm[1], tok_ppm[2], tok_ppm[4], tok_ppm[5]] {
        assert!((VISUAL_PATCH_BASE..=VISUAL_PATCH_END).contains(&t));
        assert_eq!(ModalityPlane::classify(t), Some(ModalityPlane::VisualSpatial));
    }
}

// ============================================================================
// 3. Malformed, Oversized, and i32::MIN Fail-Closed Rejection
// ============================================================================

#[test]
fn fail_closed_ppm_pgm_rejections() {
    assert_eq!(decode_raster(&[]), Err(RasterDecodeError::EmptyInput));
    assert_eq!(decode_raster(b"P"), Err(RasterDecodeError::TruncatedHeader));
    assert_eq!(
        decode_raster(b"\x89PNG\r\n\x1a\n"),
        Err(RasterDecodeError::UnsupportedMagic)
    );
    assert_eq!(
        decode_ppm_pgm(b"P3\n1 1\n255\n0 0 0"),
        Err(RasterDecodeError::UnsupportedMagic)
    );
    // Missing whitespace after magic
    assert_eq!(
        decode_ppm_pgm(b"P61 1 255\n\x00\x00\x00"),
        Err(RasterDecodeError::UnsupportedMagic)
    );
    // Invalid maxval
    assert_eq!(
        decode_ppm_pgm(b"P6 1 1 65535\n\x00\x00\x00"),
        Err(RasterDecodeError::UnsupportedMaxVal(65535))
    );
    assert_eq!(
        decode_ppm_pgm(b"P5 1 1 0\n\x00"),
        Err(RasterDecodeError::UnsupportedMaxVal(0))
    );
    // Zero dimensions
    assert_eq!(
        decode_ppm_pgm(b"P6 0 10 255\n"),
        Err(RasterDecodeError::InvalidDimensions {
            width: 0,
            height: 10
        })
    );
    assert_eq!(
        decode_ppm_pgm(b"P5 10 0 255\n"),
        Err(RasterDecodeError::InvalidDimensions {
            width: 10,
            height: 0
        })
    );
    // Non-numeric token / overflow token
    assert_eq!(
        decode_ppm_pgm(b"P6 1a 1 255\n\x00\x00\x00"),
        Err(RasterDecodeError::InvalidHeaderToken)
    );
    assert_eq!(
        decode_ppm_pgm(b"P6 99999999999999 1 255\n"),
        Err(RasterDecodeError::InvalidHeaderToken)
    );
    // Oversized (> MAX_DECODE_PIXELS) and multiplication overflow
    assert_eq!(
        decode_ppm_pgm(b"P6 4097 4096 255\n"),
        Err(RasterDecodeError::ImageTooLarge {
            width: 4097,
            height: 4096,
            max_pixels: MAX_DECODE_PIXELS,
        })
    );
    assert_eq!(
        decode_ppm_pgm(b"P6 1000000 1000000 255\n"),
        Err(RasterDecodeError::ImageTooLarge {
            width: 1_000_000,
            height: 1_000_000,
            max_pixels: MAX_DECODE_PIXELS,
        })
    );
    // Truncated and trailing payload bytes (exact byte length check)
    assert_eq!(
        decode_ppm_pgm(b"P6 2 1 255\n\x01\x02\x03\x04"),
        Err(RasterDecodeError::InvalidDataLength {
            expected: 6,
            actual: 4
        })
    );
    assert_eq!(
        decode_ppm_pgm(b"P6 1 1 255\n\x01\x02\x03\x04"),
        Err(RasterDecodeError::InvalidDataLength {
            expected: 3,
            actual: 4
        })
    );
    assert_eq!(
        decode_ppm_pgm(b"P5 2 1 255\n\x01"),
        Err(RasterDecodeError::InvalidDataLength {
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(
        decode_ppm_pgm(b"P5 1 1 255\n\x01\x02"),
        Err(RasterDecodeError::InvalidDataLength {
            expected: 1,
            actual: 2
        })
    );
}

#[test]
fn fail_closed_bmp_rejections_including_i32_min_and_oversized() {
    let base = build_bmp(2, 2, &[0u8; 12], 40, 24, false, 0);

    // Truncated header
    assert_eq!(
        decode_bmp(&base[..20]),
        Err(RasterDecodeError::TruncatedHeader)
    );

    // Unsupported DIB header size (< 40, e.g. OS/2 BITMAPCOREHEADER = 12)
    let mut bad_dib = base.clone();
    bad_dib[14..18].copy_from_slice(&12u32.to_le_bytes());
    assert_eq!(
        decode_bmp(&bad_dib),
        Err(RasterDecodeError::UnsupportedDibHeaderSize(12))
    );

    // Height == i32::MIN must be rejected without panic/overflow
    let mut min_h = base.clone();
    min_h[22..26].copy_from_slice(&i32::MIN.to_le_bytes());
    assert_eq!(
        decode_bmp(&min_h),
        Err(RasterDecodeError::InvalidDimensions {
            width: 2,
            height: 0
        })
    );

    // Width <= 0 (0 and negative)
    let mut zero_w = base.clone();
    zero_w[18..22].copy_from_slice(&0i32.to_le_bytes());
    assert_eq!(
        decode_bmp(&zero_w),
        Err(RasterDecodeError::InvalidDimensions {
            width: 0,
            height: 0
        })
    );
    let mut neg_w = base.clone();
    neg_w[18..22].copy_from_slice(&(-4i32).to_le_bytes());
    assert_eq!(
        decode_bmp(&neg_w),
        Err(RasterDecodeError::InvalidDimensions {
            width: 0,
            height: 0
        })
    );

    // Planes != 1
    let mut bad_planes = base.clone();
    bad_planes[26..28].copy_from_slice(&2u16.to_le_bytes());
    assert_eq!(
        decode_bmp(&bad_planes),
        Err(RasterDecodeError::InvalidPlanes(2))
    );

    // Unsupported bpp (e.g. 16-bit)
    let mut bad_bpp = base.clone();
    bad_bpp[28..30].copy_from_slice(&16u16.to_le_bytes());
    assert_eq!(
        decode_bmp(&bad_bpp),
        Err(RasterDecodeError::UnsupportedBitsPerPixel(16))
    );

    // Unsupported compression (e.g. BI_BITFIELDS = 3)
    let mut bad_comp = base.clone();
    bad_comp[30..34].copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(
        decode_bmp(&bad_comp),
        Err(RasterDecodeError::UnsupportedCompression(3))
    );

    // Oversized dimensions (4097 x 4096 > MAX_DECODE_PIXELS)
    let mut huge = base.clone();
    huge[18..22].copy_from_slice(&4097i32.to_le_bytes());
    huge[22..26].copy_from_slice(&4096i32.to_le_bytes());
    assert_eq!(
        decode_bmp(&huge),
        Err(RasterDecodeError::ImageTooLarge {
            width: 4097,
            height: 4096,
            max_pixels: MAX_DECODE_PIXELS,
        })
    );

    // Invalid pixel offset (inside header and past EOF)
    let mut bad_off_low = base.clone();
    bad_off_low[10..14].copy_from_slice(&20u32.to_le_bytes());
    assert_eq!(
        decode_bmp(&bad_off_low),
        Err(RasterDecodeError::InvalidPixelOffset {
            offset: 20,
            header_end: 54,
            file_len: base.len(),
        })
    );
    let mut bad_off_high = base.clone();
    bad_off_high[10..14].copy_from_slice(&9999u32.to_le_bytes());
    assert_eq!(
        decode_bmp(&bad_off_high),
        Err(RasterDecodeError::InvalidPixelOffset {
            offset: 9999,
            header_end: 54,
            file_len: base.len(),
        })
    );

    // Truncated pixel payload
    assert_eq!(
        decode_bmp(&base[..base.len() - 1]),
        Err(RasterDecodeError::InvalidDataLength {
            expected: 16,
            actual: 15
        })
    );

    // Display formatting sanity check
    let msg = format!("{}", RasterDecodeError::UnsupportedMagic);
    assert!(!msg.is_empty());
}

// ============================================================================
// 4. End-to-End Image -> u24 Visual Tokens -> .bpack v2 Round-Trip
// ============================================================================

#[test]
fn end_to_end_raster_to_u24_visual_tokens_bpack_v2_round_trip() {
    let tok = O200kTokenizer::new();

    // Image 1: solid bright red 16x16 PPM (P6)
    let mut red_rgb = Vec::with_capacity(16 * 16 * 3);
    for _ in 0..(16 * 16) {
        red_rgb.extend_from_slice(&[240, 20, 20]);
    }
    let red_ppm = build_ppm_p6(16, 16, &red_rgb);

    // Image 2: solid bright blue 16x16 24-bit top-down BMP
    let mut blue_rgb = Vec::with_capacity(16 * 16 * 3);
    for _ in 0..(16 * 16) {
        blue_rgb.extend_from_slice(&[20, 30, 240]);
    }
    let blue_bmp = build_bmp(16, 16, &blue_rgb, 40, 24, true, 0x00);

    let red_vis_tokens = raster_to_visual_tokens(&red_ppm).expect("red PPM tokens");
    let blue_vis_tokens = raster_to_visual_tokens(&blue_bmp).expect("blue BMP tokens");
    assert_ne!(red_vis_tokens, blue_vis_tokens);

    // Store raw raster payloads inside .bsrc media sidecar
    let span0 = (0usize, red_ppm.len());
    let span1 = (red_ppm.len(), red_ppm.len() + blue_bmp.len());
    let mut media_blob = Vec::with_capacity(span1.1);
    media_blob.extend_from_slice(&red_ppm);
    media_blob.extend_from_slice(&blue_bmp);
    let bsrc = BsrcStore::from_bytes(BsrcStore::to_media_bytes(&media_blob))
        .expect("valid binary media .bsrc");

    // Build Store + Index with interleaved text + raster visual tokens + .bsrc anchors
    let mut store = Store::new();
    let mut index = Index::new();

    let mut f0_tokens = tok.encode_text("Thermal alarm red sensor frame");
    f0_tokens.extend_from_slice(&red_vis_tokens);
    f0_tokens.push(BSRC_MEDIA_REF);
    f0_tokens.push(encode_bsrc_media_anchor(0).unwrap());

    let mut f1_tokens = tok.encode_text("Cooling valve blue nominal frame");
    f1_tokens.extend_from_slice(&blue_vis_tokens);
    f1_tokens.push(BSRC_MEDIA_REF);
    f1_tokens.push(encode_bsrc_media_anchor(1).unwrap());

    let fact0 = make_fact(17_001, f0_tokens.clone(), span0);
    let fact1 = make_fact(17_002, f1_tokens.clone(), span1);
    index.add(&fact0);
    store.insert(fact0);
    index.add(&fact1);
    store.insert(fact1);

    // Compile to .bpack v2 (3B/token u24 arena) and verify exact round-trip
    let bpack_bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let pack = Bpack::from_bytes(bpack_bytes).expect("open .bpack v2");
    assert!(pack.is_u24_arena(), "must remain in 3B/token u24 arena");
    assert_eq!(pack.num_facts(), 2);
    assert_eq!(pack.fact_tokens(0), f0_tokens);
    assert_eq!(pack.fact_tokens(1), f1_tokens);

    // Verify raw raster bytes resolve cleanly from .bsrc and re-decode identically
    let resolved_red = pack
        .resolve_media_span(0, &bsrc)
        .expect("resolve red PPM from .bsrc");
    assert_eq!(resolved_red, red_ppm.as_slice());
    assert_eq!(raster_to_visual_tokens(resolved_red).unwrap(), red_vis_tokens);

    let resolved_blue = pack
        .resolve_media_span(1, &bsrc)
        .expect("resolve blue BMP from .bsrc");
    assert_eq!(resolved_blue, blue_bmp.as_slice());
    assert_eq!(
        raster_to_visual_tokens(resolved_blue).unwrap(),
        blue_vis_tokens
    );

    // Cross-modal WAND Query-by-Example: querying with the blue BMP's visual
    // tokens must retrieve fact 1 (blue) and not fact 0 (red).
    let (hits, _) = pack.search_cross_modal_wand(
        &blue_vis_tokens,
        Some(ModalityPlane::VisualSpatial),
        None,
        None,
        5,
    );
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].dense_id, 1);
}

#[test]
fn bmp_24bit_bi_clr_used_color_table_offset_validation() {
    // 1x1 24-bit BMP with RGB pixel (0x12, 0x34, 0x56).
    let rgb = vec![0x12, 0x34, 0x56];
    let base = build_bmp(1, 1, &rgb, 40, 24, false, 0x00);
    assert_eq!(base.len(), 54 + 4);

    // (a) Valid 24-bit BMP with biClrUsed = 1 (4-byte RGBQUAD color table) and pixel_offset = 58.
    let mut valid_with_palette = Vec::with_capacity(58 + 4);
    valid_with_palette.extend_from_slice(&base[..54]);
    valid_with_palette.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0x00]); // 1 color-table entry
    valid_with_palette.extend_from_slice(&base[54..]);
    let valid_len = valid_with_palette.len() as u32;
    valid_with_palette[2..6].copy_from_slice(&valid_len.to_le_bytes()); // bfSize
    valid_with_palette[10..14].copy_from_slice(&58u32.to_le_bytes()); // bfOffBits = 58
    valid_with_palette[46..50].copy_from_slice(&1u32.to_le_bytes()); // biClrUsed = 1

    let decoded = decode_bmp(&valid_with_palette)
        .expect("valid 24-bit BMP with biClrUsed = 1 and pixel_offset = 58");
    assert_eq!(decoded.width, 1);
    assert_eq!(decoded.height, 1);
    assert_eq!(decoded.rgb24, rgb);

    // (b) Invalid 24-bit BMP with biClrUsed = 1 and pixel_offset = 54 (overlaps color table).
    let mut overlapping = valid_with_palette.clone();
    overlapping[10..14].copy_from_slice(&54u32.to_le_bytes()); // bfOffBits = 54 < 58
    assert_eq!(
        decode_bmp(&overlapping),
        Err(RasterDecodeError::InvalidPixelOffset {
            offset: 54,
            header_end: 58,
            file_len: overlapping.len(),
        })
    );

    // (c) Overflowing biClrUsed (biClrUsed * 4 overflows u32) rejected fail-closed.
    let mut overflow_clr = base.clone();
    overflow_clr[46..50].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        decode_bmp(&overflow_clr),
        Err(RasterDecodeError::InvalidPixelOffset {
            offset: 54,
            header_end: 54,
            file_len: overflow_clr.len(),
        })
    );
}
