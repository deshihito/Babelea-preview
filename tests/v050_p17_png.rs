//! Phase 17 (Epic #127, Sub-issue #128) integration tests for the zero-dependency
//! pure-Rust PNG decoder (`babelea::ingest::media_png`).

use babelea::bpack::{compile_to_bytes, Bpack, BuildOptions};
use babelea::fact::{Fact, FactId, FactKind, SourceRef, TokenBlock, TokenId};
use babelea::index::Index;
use babelea::ingest::media_png::{
    adler32, crc32_ieee, decode_png, png_to_visual_tokens, zlib_decompress, PngDecodeError,
    MAX_PNG_CHUNK, MAX_PNG_PIXELS, PNG_SIGNATURE,
};
use babelea::store::Store;
use babelea::tokenizer::multimodal::{
    encode_rgb_image_patches, IMG_END, IMG_ROW, IMG_START, VISUAL_PATCH_BASE, VISUAL_PATCH_END,
};
use babelea::tokenizer::{ModalityPlane, O200kTokenizer, Tokenizer};

/// Real 16x16 8-bit RGB PNG with mixed filters (0..=4 cycling across rows),
/// dynamic Huffman DEFLATE (zlib level 9), and payload split across 3 IDAT chunks.
const PNG_RGB_16X16_MIXED_MULTI_IDAT: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x10, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x91, 0x68,
    0x36, 0x00, 0x00, 0x00, 0x4b, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0xb5, 0x8f, 0x2d, 0x6f, 0x83,
    0x50, 0x18, 0x46, 0x1f, 0xf6, 0x21, 0x30, 0x4d, 0xa8, 0x9d, 0xbb, 0x99, 0x99, 0xa8, 0x22, 0xc1,
    0x62, 0x10, 0x35, 0x13, 0x15, 0xaf, 0xc1, 0x92, 0x5c, 0x85, 0x25, 0x38, 0x2c, 0x48, 0xec, 0xb5,
    0xc8, 0x07, 0x8b, 0x23, 0xb5, 0x55, 0x24, 0xb5, 0x35, 0x88, 0xda, 0x09, 0xcc, 0xec, 0x92, 0x77,
    0xdd, 0x3f, 0x18, 0x82, 0x93, 0x63, 0x8f, 0x38, 0x00, 0x10, 0xc0, 0x37, 0xd8, 0x87, 0x78, 0x4b,
    0xf0, 0x2e, 0x38, 0x58, 0x08, 0x9d, 0x27, 0x06, 0x00, 0x00, 0x00, 0x4b, 0x49, 0x44, 0x41, 0x54,
    0x44, 0x25, 0xe2, 0x06, 0x47, 0x87, 0x13, 0x91, 0x8e, 0xc8, 0x26, 0xe4, 0x33, 0x8a, 0x05, 0x95,
    0xa2, 0xf6, 0x10, 0xf8, 0x8f, 0xe0, 0xff, 0x3e, 0x3d, 0x82, 0x55, 0x3e, 0xc3, 0xec, 0xfd, 0x35,
    0xbc, 0xfc, 0x75, 0x58, 0xa5, 0x1c, 0x02, 0x89, 0x8c, 0xc4, 0xa1, 0x1c, 0x13, 0x39, 0x89, 0xa4,
    0x56, 0xb2, 0x52, 0xf2, 0x46, 0x0a, 0x27, 0x15, 0xa5, 0x1e, 0xa5, 0x9d, 0xc4, 0xcd, 0xd2, 0x2d,
    0xd2, 0xab, 0x0c, 0x1e, 0x6c, 0xb4, 0xf5, 0xf4, 0xe7, 0xc7, 0xd6, 0x84, 0xe1, 0x4f, 0x5c, 0x00,
    0x00, 0x00, 0x4b, 0x49, 0x44, 0x41, 0x54, 0xd3, 0x4c, 0x03, 0x66, 0x86, 0x79, 0xc8, 0x22, 0x61,
    0x25, 0xac, 0x2d, 0xdb, 0x92, 0xae, 0x61, 0xe7, 0xd8, 0x93, 0xc3, 0xc8, 0xf3, 0xc4, 0xcb, 0xcc,
    0xeb, 0xc2, 0x9b, 0xf2, 0xee, 0x61, 0xcc, 0xb6, 0x9e, 0x2e, 0xe3, 0xad, 0xa7, 0xb5, 0x0e, 0xb4,
    0x35, 0xea, 0x42, 0xed, 0x12, 0xed, 0x45, 0x07, 0xab, 0xe7, 0x52, 0x2f, 0x8d, 0x5e, 0x9d, 0xde,
    0xa8, 0xf7, 0x51, 0xbf, 0x26, 0xfd, 0x9e, 0xf5, 0x67, 0xd1, 0x57, 0xd5, 0xdd, 0x2f, 0x78, 0x4d,
    0x72, 0xe7, 0xcb, 0x25, 0x95, 0x49, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42,
    0x60, 0x82,
];

/// Real 4x5 8-bit RGBA PNG with all 5 filters (row 0..4 = None, Sub, Up, Average, Paeth)
/// split across 2 IDAT chunks.
const PNG_RGBA_4X5_ALL_FILTERS: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x05, 0x08, 0x06, 0x00, 0x00, 0x00, 0x62, 0xad, 0x4d,
    0xdb, 0x00, 0x00, 0x00, 0x1c, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x60, 0x60, 0x60, 0x08,
    0x30, 0x15, 0x66, 0xaf, 0xc8, 0x52, 0xe3, 0x5b, 0x30, 0xdf, 0x52, 0xf4, 0x04, 0xa3, 0xac, 0xad,
    0x36, 0x48, 0x40, 0x03, 0x86, 0x91, 0x7e, 0xf1, 0xd3, 0x00, 0x00, 0x00, 0x1c, 0x49, 0x44, 0x41,
    0x54, 0x99, 0x80, 0x02, 0x0c, 0xc8, 0x98, 0xd9, 0xaa, 0x2a, 0x4c, 0x43, 0x53, 0x43, 0x52, 0x04,
    0x86, 0x59, 0xc0, 0x32, 0xc2, 0xec, 0x70, 0x0c, 0x00, 0x61, 0x8b, 0x0c, 0x39, 0xb4, 0x53, 0xc4,
    0x18, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];

/// Real 5x5 8-bit Grayscale PNG with all 5 filters (row 0..4 = None, Sub, Up, Average, Paeth).
const PNG_GRAY_5X5_ALL_FILTERS: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x05, 0x08, 0x00, 0x00, 0x00, 0x00, 0xa8, 0x04, 0x79,
    0x39, 0x00, 0x00, 0x00, 0x21, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x60, 0x50, 0xf5, 0xca,
    0x9f, 0xc2, 0x68, 0xac, 0x0a, 0x04, 0x4c, 0xc6, 0x20, 0xc0, 0x9c, 0xa6, 0xa3, 0xa3, 0xb3, 0x86,
    0x05, 0x28, 0x62, 0xac, 0x0a, 0x00, 0x55, 0xd1, 0x05, 0xae, 0x19, 0xd1, 0xe4, 0x60, 0x00, 0x00,
    0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];

/// Valid 1x1 RGB PNG container carrying a 262,144-byte Zlib decompression bomb
/// (valid DEFLATE + Adler-32, but expected inflated size for 1x1 RGB is only 4 bytes).
const PNG_ZLIB_BOMB_1X1: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
    0xde, 0x00, 0x00, 0x01, 0x15, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0xed, 0xc1, 0x31, 0x01, 0x00,
    0x00, 0x00, 0xc2, 0xa0, 0xf5, 0x4f, 0xed, 0x6d, 0x07, 0xa0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xde, 0x00, 0x00, 0x3c, 0x00, 0x01, 0x8e, 0x1e,
    0x33, 0xfa, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];

fn make_chunk(chunk_type: [u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + data.len());
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(&chunk_type);
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32_ieee(&crc_input).to_be_bytes());
    out
}

fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    assert!(raw.len() <= u16::MAX as usize);
    let mut out = Vec::with_capacity(raw.len() + 11);
    // CMF=0x78 (DEFLATE, 32KiB), FLG=0x01 (0x7801 % 31 == 0, FDICT=0)
    out.push(0x78);
    out.push(0x01);
    // BFINAL=1, BTYPE=00 (stored)
    out.push(0x01);
    let len = raw.len() as u16;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&(!len).to_le_bytes());
    out.extend_from_slice(raw);
    out.extend_from_slice(&adler32(raw).to_be_bytes());
    out
}

fn build_stored_png(
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    interlace: u8,
    scanlines: &[u8],
) -> Vec<u8> {
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(bit_depth);
    ihdr.push(color_type);
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(interlace);

    let mut png = Vec::new();
    png.extend_from_slice(&PNG_SIGNATURE);
    png.extend_from_slice(&make_chunk(*b"IHDR", &ihdr));
    png.extend_from_slice(&make_chunk(*b"tEXt", b"Software\0BabeleaTest"));
    png.extend_from_slice(&make_chunk(*b"IDAT", &zlib_stored(scanlines)));
    png.extend_from_slice(&make_chunk(*b"IEND", &[]));
    png
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let a_i = i32::from(a);
    let b_i = i32::from(b);
    let c_i = i32::from(c);
    let p = a_i + b_i - c_i;
    let pa = (p - a_i).abs();
    let pb = (p - b_i).abs();
    let pc = (p - c_i).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn encode_filtered_scanlines(raw_rows: &[Vec<u8>], bpp: usize, filter: u8) -> Vec<u8> {
    let mut out = Vec::new();
    let mut prev = vec![0u8; raw_rows[0].len()];
    for row in raw_rows {
        out.push(filter);
        for (i, &x) in row.iter().enumerate() {
            let a = if i >= bpp { row[i - bpp] } else { 0 };
            let b = prev[i];
            let c = if i >= bpp { prev[i - bpp] } else { 0 };
            let encoded = match filter {
                0 => x,
                1 => x.wrapping_sub(a),
                2 => x.wrapping_sub(b),
                3 => x.wrapping_sub(((u16::from(a) + u16::from(b)) >> 1) as u8),
                4 => x.wrapping_sub(paeth(a, b, c)),
                _ => unreachable!(),
            };
            out.push(encoded);
        }
        prev = row.clone();
    }
    out
}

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
            pack: "phase17_png".to_string(),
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

#[test]
fn decode_real_rgb_16x16_mixed_filters_and_multi_idat() {
    let img = decode_png(PNG_RGB_16X16_MIXED_MULTI_IDAT).expect("decode valid 16x16 RGB PNG");
    assert_eq!(img.width, 16);
    assert_eq!(img.height, 16);
    assert_eq!(img.rgb24.len(), 16 * 16 * 3);

    for y in 0..16usize {
        for x in 0..16usize {
            let idx = (y * 16 + x) * 3;
            assert_eq!(
                &img.rgb24[idx..idx + 3],
                &[
                    ((x * 17) & 0xFF) as u8,
                    ((y * 17) & 0xFF) as u8,
                    (((x + y) * 9) & 0xFF) as u8,
                ],
                "pixel mismatch at ({x}, {y})"
            );
        }
    }
}

#[test]
fn decode_real_rgba_4x5_all_five_filters() {
    let img = decode_png(PNG_RGBA_4X5_ALL_FILTERS).expect("decode valid 4x5 RGBA PNG");
    assert_eq!(img.width, 4);
    assert_eq!(img.height, 5);
    assert_eq!(img.rgb24.len(), 4 * 5 * 3);

    for y in 0..5usize {
        for x in 0..4usize {
            let idx = (y * 4 + x) * 3;
            assert_eq!(
                &img.rgb24[idx..idx + 3],
                &[
                    ((x * 53 + y * 29) & 0xFF) as u8,
                    ((x * 19 + y * 61) & 0xFF) as u8,
                    ((x * 7 + y * 43) & 0xFF) as u8,
                ],
                "RGBA->RGB24 mismatch at ({x}, {y})"
            );
        }
    }
}

#[test]
fn decode_real_grayscale_5x5_all_five_filters() {
    let img = decode_png(PNG_GRAY_5X5_ALL_FILTERS).expect("decode valid 5x5 Grayscale PNG");
    assert_eq!(img.width, 5);
    assert_eq!(img.height, 5);
    assert_eq!(img.rgb24.len(), 5 * 5 * 3);

    for y in 0..5usize {
        for x in 0..5usize {
            let g = ((x * 37 + y * 51) & 0xFF) as u8;
            let idx = (y * 5 + x) * 3;
            assert_eq!(
                &img.rgb24[idx..idx + 3],
                &[g, g, g],
                "Grayscale->RGB24 mismatch at ({x}, {y})"
            );
        }
    }
}

#[test]
fn decode_stored_deflate_each_filter_individually_with_wrapping_u8() {
    let raw_rows: Vec<Vec<u8>> = vec![
        vec![0xFF, 0x00, 0x80, 0x01, 0xFE, 0x7F, 0x10, 0x20, 0x30],
        vec![0x00, 0xFF, 0x7F, 0xFE, 0x01, 0x80, 0xF0, 0xE0, 0xD0],
        vec![0x80, 0x80, 0x80, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF],
    ];
    let expected: Vec<u8> = raw_rows.iter().flatten().copied().collect();

    for filter in 0u8..=4 {
        let scanlines = encode_filtered_scanlines(&raw_rows, 3, filter);
        let png = build_stored_png(3, 3, 8, 2, 0, &scanlines);
        let img = decode_png(&png).expect("stored PNG with filter should decode");
        assert_eq!(img.width, 3);
        assert_eq!(img.height, 3);
        assert_eq!(img.rgb24, expected, "filter {filter} round-trip mismatch");
    }
}

#[test]
fn reject_corrupted_crc_in_ihdr_and_idat() {
    // Corrupt one byte inside the IHDR CRC.
    let mut bad_ihdr = PNG_GRAY_5X5_ALL_FILTERS.to_vec();
    bad_ihdr[30] ^= 0x01;
    assert!(matches!(
        decode_png(&bad_ihdr),
        Err(PngDecodeError::CrcMismatch {
            chunk_type: [b'I', b'H', b'D', b'R'],
            ..
        })
    ));

    // Corrupt one byte inside the IDAT payload.
    let mut bad_idat = PNG_GRAY_5X5_ALL_FILTERS.to_vec();
    bad_idat[45] ^= 0x80;
    assert!(matches!(
        decode_png(&bad_idat),
        Err(PngDecodeError::CrcMismatch {
            chunk_type: [b'I', b'D', b'A', b'T'],
            ..
        })
    ));
}

#[test]
fn reject_invalid_scanline_filter_byte() {
    for bad_filter in [5u8, 6u8, 255u8] {
        let scanlines = vec![bad_filter, 10, 20, 30];
        let png = build_stored_png(1, 1, 8, 2, 0, &scanlines);
        assert_eq!(
            decode_png(&png),
            Err(PngDecodeError::InvalidScanlineFilter(bad_filter))
        );
    }
}

#[test]
fn reject_zlib_decompression_bomb() {
    // 1x1 RGB has max inflated length = 1 * (1 + 1 * 3) = 4 bytes.
    // The fixture inflates to 262,144 zero bytes and must be rejected fail-closed.
    assert_eq!(
        decode_png(PNG_ZLIB_BOMB_1X1),
        Err(PngDecodeError::InflateLimitExceeded { limit: 4 })
    );
}

#[test]
fn reject_invalid_headers_limits_and_malformed_streams() {
    // 1. Invalid signature
    assert_eq!(
        decode_png(b"NOT_A_PNG_FILE"),
        Err(PngDecodeError::InvalidSignature)
    );

    // 2. Zero dimensions
    let zero_dim = build_stored_png(0, 1, 8, 2, 0, &[]);
    assert_eq!(decode_png(&zero_dim), Err(PngDecodeError::ZeroDimensions));

    // 3. Pixel count > MAX_PNG_PIXELS (5000 * 5000 = 25_000_000 > 16_777_216)
    let huge = build_stored_png(5000, 5000, 8, 2, 0, &[0, 0, 0, 0]);
    assert_eq!(
        decode_png(&huge),
        Err(PngDecodeError::TooManyPixels {
            width: 5000,
            height: 5000,
            max: MAX_PNG_PIXELS,
        })
    );

    // 4. Chunk length > MAX_PNG_CHUNK
    let mut huge_chunk = PNG_SIGNATURE.to_vec();
    huge_chunk.extend_from_slice(&((MAX_PNG_CHUNK as u32) + 1).to_be_bytes());
    huge_chunk.extend_from_slice(b"IHDR");
    assert_eq!(
        decode_png(&huge_chunk),
        Err(PngDecodeError::ChunkTooLarge {
            length: MAX_PNG_CHUNK + 1,
            max: MAX_PNG_CHUNK,
        })
    );

    // 5. Unsupported bit depth (16), color type (3 = indexed), interlace (1 = Adam7)
    let bit16 = build_stored_png(1, 1, 16, 2, 0, &[0, 0, 0, 0]);
    assert_eq!(
        decode_png(&bit16),
        Err(PngDecodeError::UnsupportedBitDepth(16))
    );

    let indexed = build_stored_png(1, 1, 8, 3, 0, &[0, 0]);
    assert_eq!(
        decode_png(&indexed),
        Err(PngDecodeError::UnsupportedColorType(3))
    );

    let interlaced = build_stored_png(1, 1, 8, 2, 1, &[0, 0, 0, 0]);
    assert_eq!(
        decode_png(&interlaced),
        Err(PngDecodeError::UnsupportedInterlaceMethod(1))
    );

    // 6. Missing IEND
    let truncated_no_iend = &PNG_GRAY_5X5_ALL_FILTERS[..PNG_GRAY_5X5_ALL_FILTERS.len() - 12];
    assert_eq!(
        decode_png(truncated_no_iend),
        Err(PngDecodeError::MissingIend)
    );

    // 7. Bad Adler-32 checksum inside valid IDAT CRC
    let mut bad_z = zlib_stored(&[0, 10, 20, 30]);
    let last = bad_z.len() - 1;
    bad_z[last] ^= 0xFF;
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&1u32.to_be_bytes());
    ihdr.extend_from_slice(&1u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut png_bad_adler = Vec::new();
    png_bad_adler.extend_from_slice(&PNG_SIGNATURE);
    png_bad_adler.extend_from_slice(&make_chunk(*b"IHDR", &ihdr));
    png_bad_adler.extend_from_slice(&make_chunk(*b"IDAT", &bad_z));
    png_bad_adler.extend_from_slice(&make_chunk(*b"IEND", &[]));
    assert!(matches!(
        decode_png(&png_bad_adler),
        Err(PngDecodeError::Adler32Mismatch { .. })
    ));
}

#[test]
fn png_to_visual_tokens_and_bpack_v2_roundtrip() {
    let img = decode_png(PNG_RGB_16X16_MIXED_MULTI_IDAT).expect("decode 16x16 PNG");
    let vis_tokens = png_to_visual_tokens(PNG_RGB_16X16_MIXED_MULTI_IDAT)
        .expect("png_to_visual_tokens succeeds");

    // Must match direct Phase 16 encode_rgb_image_patches bit-for-bit.
    let direct_tokens = encode_rgb_image_patches(&img.rgb24, 16, 16);
    assert_eq!(vis_tokens, direct_tokens);

    // 16x16 => 2x2 patches + IMG_START + IMG_ROW + IMG_END = 7 tokens.
    assert_eq!(vis_tokens.len(), 7);
    assert_eq!(vis_tokens[0], IMG_START);
    assert_eq!(vis_tokens[3], IMG_ROW);
    assert_eq!(vis_tokens[6], IMG_END);
    for &idx in &[1usize, 2, 4, 5] {
        let t = vis_tokens[idx];
        assert!((VISUAL_PATCH_BASE..=VISUAL_PATCH_END).contains(&t));
        assert_eq!(ModalityPlane::classify(t), Some(ModalityPlane::VisualSpatial));
    }

    // Round-trip interleaved text + PNG visual tokens through .bpack v2 (3B/token u24 arena).
    let tok = O200kTokenizer::new();
    let mut fact_tokens = tok.encode_text("Gradient test PNG decoded via pure Rust");
    fact_tokens.extend_from_slice(&vis_tokens);

    let mut store = Store::new();
    let mut index = Index::new();
    let fact = make_multimodal_fact(17_001, fact_tokens.clone(), (0, PNG_RGB_16X16_MIXED_MULTI_IDAT.len()));
    index.add(&fact);
    store.insert(fact);

    let bpack_bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let pack = Bpack::from_bytes(bpack_bytes).expect("reopen compiled .bpack v2");
    assert!(pack.is_u24_arena(), "visual tokens must reside in u24 arena");
    assert_eq!(pack.fact_tokens(0), fact_tokens);
}

struct BitWriter {
    bytes: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            buf: 0,
            bits: 0,
        }
    }

    fn write_bits(&mut self, value: u32, count: u8) {
        self.buf |= u64::from(value) << self.bits;
        self.bits += u32::from(count);
        while self.bits >= 8 {
            self.bytes.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }

    fn write_huffman_msb(&mut self, code: u32, len: u8) {
        for shift in (0..len).rev() {
            self.write_bits((code >> shift) & 1, 1);
        }
    }

    fn align_byte(&mut self) {
        let rem = self.bits % 8;
        if rem != 0 {
            self.write_bits(0, (8 - rem) as u8);
        }
    }

    fn write_bytes_aligned(&mut self, data: &[u8]) {
        self.align_byte();
        self.bytes.extend_from_slice(data);
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.bytes.push((self.buf & 0xFF) as u8);
            self.buf = 0;
            self.bits = 0;
        }
        self.bytes
    }
}

/// Builds a Zlib stream with a dynamic Huffman block having `HDIST = 32`
/// (distance codes 30/31 have code length 0) encoding the 4-byte 1x1 RGB scanline `[0, 10, 20, 30]`.
fn build_zlib_dynamic_hdist32_1x1_rgb() -> Vec<u8> {
    let payload: [u8; 4] = [0, 10, 20, 30];
    let mut w = BitWriter::new();

    // BFINAL=1, BTYPE=10 (dynamic Huffman)
    w.write_bits(1, 1);
    w.write_bits(2, 2);

    // HLIT = 257 -> 0, HDIST = 32 -> 31, HCLEN = 18 -> 14
    w.write_bits(0, 5);
    w.write_bits(31, 5);
    w.write_bits(14, 4);

    // CL_ORDER: [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]
    // Assign code length 3 to symbols {0, 1, 2, 3, 17, 18}:
    // Wait: make a complete 4-symbol code-length tree {0, 1, 3, 18} with len 2:
    //   0 -> 00, 1 -> 01, 3 -> 10, 18 -> 11
    // Litlen symbols with nonzero length:
    //   0 (len 3 -> 100), 10 (len 3 -> 101), 20 (len 3 -> 110), 30 (len 3 -> 111), 256 (len 1 -> 0)
    //   Kraft sum: 1/2 + 4*(1/8) = 1.0 (complete!)
    let cl_order: [usize; 18] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1];
    for &sym in &cl_order {
        let len = if matches!(sym, 0 | 1 | 3 | 18) { 2 } else { 0 };
        w.write_bits(len, 3);
    }

    // Encode 257 litlen lengths:
    //   0 -> 3
    //   1..10 (9 zeros) -> 9x sym 0
    //   10 -> 3
    //   11..20 (9 zeros) -> 9x sym 0
    //   20 -> 3
    //   21..30 (9 zeros) -> 9x sym 0
    //   30 -> 3
    //   31..256 (225 zeros = 138 + 87) -> sym 18 (138), sym 18 (87)
    //   256 -> 1
    w.write_huffman_msb(0b10, 2); // sym 3
    for _ in 0..9 {
        w.write_huffman_msb(0b00, 2); // sym 0
    }
    w.write_huffman_msb(0b10, 2); // sym 3
    for _ in 0..9 {
        w.write_huffman_msb(0b00, 2); // sym 0
    }
    w.write_huffman_msb(0b10, 2); // sym 3
    for _ in 0..9 {
        w.write_huffman_msb(0b00, 2); // sym 0
    }
    w.write_huffman_msb(0b10, 2); // sym 3
    w.write_huffman_msb(0b11, 2); // sym 18
    w.write_bits(138 - 11, 7);
    w.write_huffman_msb(0b11, 2); // sym 18
    w.write_bits(87 - 11, 7);
    w.write_huffman_msb(0b01, 2); // sym 1 (EOB 256)

    // Encode 32 dist lengths: dist[0] = 1, dist[1..32] = 0 (31 zeros -> sym 18 with 31-11=20)
    w.write_huffman_msb(0b01, 2); // sym 1
    w.write_huffman_msb(0b11, 2); // sym 18
    w.write_bits(31 - 11, 7);

    // Emit symbols: 0 (100), 10 (101), 20 (110), 30 (111), 256 (0)
    w.write_huffman_msb(0b100, 3);
    w.write_huffman_msb(0b101, 3);
    w.write_huffman_msb(0b110, 3);
    w.write_huffman_msb(0b111, 3);
    w.write_huffman_msb(0b0, 1);

    let deflate = w.finish();
    let mut zlib = Vec::with_capacity(2 + deflate.len() + 4);
    zlib.push(0x78);
    zlib.push(0x01);
    zlib.extend_from_slice(&deflate);
    zlib.extend_from_slice(&adler32(&payload).to_be_bytes());
    zlib
}

fn build_cinfo0_zlib_with_distance(distance: usize) -> (Vec<u8>, Vec<u8>) {
    let prefix: Vec<u8> = (0..260usize).map(|i| (i % 251) as u8).collect();
    let mut expected = prefix.clone();
    for _ in 0..3 {
        let b = expected[expected.len() - distance];
        expected.push(b);
    }

    let mut w = BitWriter::new();
    w.write_bits(0, 1);
    w.write_bits(0, 2);
    let len = prefix.len() as u16;
    w.write_bytes_aligned(&len.to_le_bytes());
    w.write_bytes_aligned(&(!len).to_le_bytes());
    w.write_bytes_aligned(&prefix);

    w.write_bits(1, 1);
    w.write_bits(1, 2);
    w.write_huffman_msb(0b000_0001, 7); // sym 257 (length 3)
    match distance {
        256 => {
            w.write_huffman_msb(15, 5);
            w.write_bits(63, 6);
        }
        257 => {
            w.write_huffman_msb(16, 5);
            w.write_bits(0, 7);
        }
        _ => panic!("unsupported test distance"),
    }
    w.write_huffman_msb(0b000_0000, 7); // sym 256 (EOB)

    let deflate = w.finish();
    let mut zlib = Vec::with_capacity(2 + deflate.len() + 4);
    zlib.push(0x08); // CM=8, CINFO=0 (256-byte window)
    zlib.push(0x1D); // 0x081D % 31 == 0, FDICT=0
    zlib.extend_from_slice(&deflate);
    zlib.extend_from_slice(&adler32(&expected).to_be_bytes());
    (zlib, expected)
}

#[test]
fn reject_unknown_critical_chunk_and_skip_ancillary_chunks() {
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&1u32.to_be_bytes());
    ihdr.extend_from_slice(&1u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 1x1 8-bit RGB
    let idat = zlib_stored(&[0, 11, 22, 33]);

    // Unknown critical chunks (uppercase first byte) with valid CRC must be rejected.
    for crit in [*b"TEST", *b"XBAD"] {
        let mut png = Vec::new();
        png.extend_from_slice(&PNG_SIGNATURE);
        png.extend_from_slice(&make_chunk(*b"IHDR", &ihdr));
        png.extend_from_slice(&make_chunk(crit, b"payload"));
        png.extend_from_slice(&make_chunk(*b"IDAT", &idat));
        png.extend_from_slice(&make_chunk(*b"IEND", &[]));
        assert_eq!(
            decode_png(&png),
            Err(PngDecodeError::UnsupportedCriticalChunk(crit))
        );
    }

    // Unknown and standard ancillary chunks (lowercase first byte) must be skipped cleanly.
    let mut png_ancillary = Vec::new();
    png_ancillary.extend_from_slice(&PNG_SIGNATURE);
    png_ancillary.extend_from_slice(&make_chunk(*b"IHDR", &ihdr));
    png_ancillary.extend_from_slice(&make_chunk(*b"tEXt", b"Author\0Babelea"));
    png_ancillary.extend_from_slice(&make_chunk(*b"zTXt", b"Note\0\0x"));
    png_ancillary.extend_from_slice(&make_chunk(*b"pHYs", &[0, 0, 11, 19, 0, 0, 11, 19, 1]));
    png_ancillary.extend_from_slice(&make_chunk(*b"tESt", b"custom-ancillary"));
    png_ancillary.extend_from_slice(&make_chunk(*b"IDAT", &idat));
    png_ancillary.extend_from_slice(&make_chunk(*b"IEND", &[]));

    let img = decode_png(&png_ancillary).expect("ancillary chunks should be skipped cleanly");
    assert_eq!(img.width, 1);
    assert_eq!(img.height, 1);
    assert_eq!(img.rgb24, vec![11, 22, 33]);
}

#[test]
fn decode_dynamic_huffman_png_with_hdist_32_and_enforce_cinfo_window() {
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&1u32.to_be_bytes());
    ihdr.extend_from_slice(&1u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);

    let mut png = Vec::new();
    png.extend_from_slice(&PNG_SIGNATURE);
    png.extend_from_slice(&make_chunk(*b"IHDR", &ihdr));
    png.extend_from_slice(&make_chunk(*b"IDAT", &build_zlib_dynamic_hdist32_1x1_rgb()));
    png.extend_from_slice(&make_chunk(*b"IEND", &[]));

    let img = decode_png(&png).expect("dynamic Huffman PNG with HDIST=32 must decode");
    assert_eq!(img.width, 1);
    assert_eq!(img.height, 1);
    assert_eq!(img.rgb24, vec![10, 20, 30]);

    // CINFO=0 (256-byte window): distance 256 succeeds, distance 257 is rejected fail-closed.
    let (zlib_256, expected_256) = build_cinfo0_zlib_with_distance(256);
    assert_eq!(
        zlib_decompress(&zlib_256, 1024).expect("distance 256 within CINFO=0 window"),
        expected_256
    );
    let (zlib_257, _) = build_cinfo0_zlib_with_distance(257);
    assert!(matches!(
        zlib_decompress(&zlib_257, 1024),
        Err(PngDecodeError::InvalidDeflateStream(_))
    ));
}
