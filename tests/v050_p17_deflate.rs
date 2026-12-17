//! Integration tests for Phase 17 (`media_deflate`):
//! IEEE CRC-32, RFC 1950 Adler-32, RFC 1951 raw Deflate, RFC 1950 Zlib,
//! overlapping LZ77 back-references, error handling, and zlib-bomb protection.

use babelea::ingest::media_deflate::{
    adler32, crc32, deflate_stored_zlib, inflate_raw, inflate_zlib, DeflateError,
};

const FIXED_PLAIN: &[u8] =
    b"Hello, Babelea Phase 17! Fixed Huffman RFC 1951 test: abcabcabcabcabc!";

const FIXED_ZLIB: &[u8] = &[
    0x78, 0x01, 0xF3, 0x48, 0xCD, 0xC9, 0xC9, 0xD7, 0x51, 0x70, 0x4A, 0x4C, 0x4A, 0xCD, 0x49, 0x4D,
    0x54, 0x08, 0xC8, 0x48, 0x2C, 0x4E, 0x55, 0x30, 0x34, 0x57, 0x54, 0x70, 0xCB, 0xAC, 0x48, 0x4D,
    0x51, 0xF0, 0x28, 0x4D, 0x4B, 0xCB, 0x4D, 0xCC, 0x53, 0x08, 0x72, 0x73, 0x56, 0x30, 0xB4, 0x34,
    0x35, 0x54, 0x28, 0x49, 0x2D, 0x2E, 0xB1, 0x52, 0x48, 0x4C, 0x4A, 0x46, 0x46, 0x8A, 0x00, 0x19,
    0xCB, 0x16, 0x90,
];

const FIXED_RAW: &[u8] = &[
    0xF3, 0x48, 0xCD, 0xC9, 0xC9, 0xD7, 0x51, 0x70, 0x4A, 0x4C, 0x4A, 0xCD, 0x49, 0x4D, 0x54, 0x08,
    0xC8, 0x48, 0x2C, 0x4E, 0x55, 0x30, 0x34, 0x57, 0x54, 0x70, 0xCB, 0xAC, 0x48, 0x4D, 0x51, 0xF0,
    0x28, 0x4D, 0x4B, 0xCB, 0x4D, 0xCC, 0x53, 0x08, 0x72, 0x73, 0x56, 0x30, 0xB4, 0x34, 0x35, 0x54,
    0x28, 0x49, 0x2D, 0x2E, 0xB1, 0x52, 0x48, 0x4C, 0x4A, 0x46, 0x46, 0x8A, 0x00,
];

const DYNAMIC_ZLIB: &[u8] = &[
    0x78, 0xDA, 0xED, 0x8F, 0xC7, 0x72, 0xC3, 0x20, 0x00, 0x44, 0x7F, 0x65, 0x73, 0xCF, 0x68, 0xD2,
    0xCB, 0x31, 0xDD, 0xE9, 0x4E, 0xAC, 0xD4, 0x1B, 0x58, 0x80, 0xB0, 0x11, 0x48, 0x88, 0x22, 0xF1,
    0xF5, 0xC1, 0x99, 0xFC, 0x42, 0x6E, 0x3A, 0xBF, 0xDD, 0x9D, 0x7D, 0x65, 0xCD, 0xD0, 0x79, 0xB9,
    0x5C, 0x83, 0x5A, 0x13, 0x35, 0xB8, 0x19, 0xB0, 0xF2, 0x4D, 0xDB, 0xC3, 0x04, 0x66, 0xE1, 0x32,
    0x56, 0x24, 0x8D, 0xA8, 0x8C, 0x28, 0x30, 0x27, 0x39, 0xD7, 0x8C, 0xA0, 0x39, 0x14, 0xA5, 0xAB,
    0xC1, 0x65, 0x60, 0x19, 0x25, 0xA6, 0xA1, 0x64, 0xE7, 0x8D, 0xCD, 0x5D, 0xD1, 0x6F, 0x61, 0xD1,
    0xD6, 0x52, 0x0F, 0x30, 0x1C, 0x54, 0x6D, 0x3A, 0x9D, 0x27, 0xD6, 0xA5, 0xED, 0x4C, 0x2B, 0xC1,
    0x36, 0x0B, 0xC1, 0xC4, 0x02, 0x33, 0x13, 0x11, 0xD8, 0x20, 0xB5, 0x50, 0xE3, 0xDF, 0x89, 0x8A,
    0x70, 0x87, 0xC4, 0xA8, 0x25, 0xFD, 0xEF, 0x8D, 0x02, 0x3B, 0xBB, 0x7B, 0xFB, 0x07, 0x87, 0x47,
    0xC7, 0x27, 0xA7, 0x38, 0x3B, 0xBF, 0xB8, 0xBC, 0xBA, 0xBE, 0x99, 0xDD, 0xDE, 0xDD, 0x3F, 0x3C,
    0x3E, 0x3D, 0xCF, 0x5F, 0x5E, 0x17, 0xE5, 0xDB, 0xFB, 0xC7, 0xE7, 0xD7, 0x37, 0x08, 0x5D, 0x56,
    0x8C, 0x8B, 0x5A, 0xAE, 0xD6, 0xAA, 0xD1, 0xA6, 0xED, 0x6C, 0xEF, 0x7C, 0x88, 0xC3, 0x98, 0x50,
    0x4E, 0x86, 0x93, 0xE1, 0x64, 0x38, 0x19, 0xFE, 0xBB, 0xE1, 0x0F, 0xE6, 0x80, 0xDB, 0xD2,
];

const OVERLAP_ZLIB: &[u8] = &[
    0x78, 0xDA, 0x73, 0x74, 0x72, 0x76, 0x1C, 0x45, 0xA3, 0x68, 0x14, 0x8D, 0xA2, 0x51, 0x34, 0xBC,
    0x10, 0x00, 0xFC, 0xC3, 0x82, 0xC8,
];

const BOMB_100K_ZLIB: &[u8] = &[
    0x78, 0xDA, 0xED, 0xC1, 0x31, 0x01, 0x00, 0x00, 0x00, 0xC2, 0xA0, 0xF5, 0x4F, 0x6D, 0x0D, 0x0F,
    0xA0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x80, 0x57, 0x03, 0x86, 0xAF, 0x00, 0x01,
];

const FDICT_ZLIB: &[u8] = &[
    0x78, 0xBB, 0x6E, 0x20, 0x09, 0x31, 0x2B, 0xC0, 0x2E, 0xAC, 0x90, 0x98, 0x97, 0xA2, 0x90, 0x9B,
    0x5F, 0x94, 0x0A, 0x00, 0xCF, 0x45, 0x0C, 0x57,
];

const STORED_ZLIB: &[u8] = &[
    0x78, 0x01, 0x01, 0x2C, 0x00, 0xD3, 0xFF, 0x55, 0x6E, 0x63, 0x6F, 0x6D, 0x70, 0x72, 0x65, 0x73,
    0x73, 0x65, 0x64, 0x20, 0x73, 0x74, 0x6F, 0x72, 0x65, 0x64, 0x20, 0x62, 0x6C, 0x6F, 0x63, 0x6B,
    0x20, 0x70, 0x61, 0x79, 0x6C, 0x6F, 0x61, 0x64, 0x20, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37,
    0x38, 0x39, 0x30, 0x77, 0x54, 0x0F, 0x0C,
];

const ALL_BYTES_ZLIB: &[u8] = &[
    0x78, 0xDA, 0x63, 0x60, 0x64, 0x62, 0x66, 0x61, 0x65, 0x63, 0xE7, 0xE0, 0xE4, 0xE2, 0xE6, 0xE1,
    0xE5, 0xE3, 0x17, 0x10, 0x14, 0x12, 0x16, 0x11, 0x15, 0x13, 0x97, 0x90, 0x94, 0x92, 0x96, 0x91,
    0x95, 0x93, 0x57, 0x50, 0x54, 0x52, 0x56, 0x51, 0x55, 0x53, 0xD7, 0xD0, 0xD4, 0xD2, 0xD6, 0xD1,
    0xD5, 0xD3, 0x37, 0x30, 0x34, 0x32, 0x36, 0x31, 0x35, 0x33, 0xB7, 0xB0, 0xB4, 0xB2, 0xB6, 0xB1,
    0xB5, 0xB3, 0x77, 0x70, 0x74, 0x72, 0x76, 0x71, 0x75, 0x73, 0xF7, 0xF0, 0xF4, 0xF2, 0xF6, 0xF1,
    0xF5, 0xF3, 0x0F, 0x08, 0x0C, 0x0A, 0x0E, 0x09, 0x0D, 0x0B, 0x8F, 0x88, 0x8C, 0x8A, 0x8E, 0x89,
    0x8D, 0x8B, 0x4F, 0x48, 0x4C, 0x4A, 0x4E, 0x49, 0x4D, 0x4B, 0xCF, 0xC8, 0xCC, 0xCA, 0xCE, 0xC9,
    0xCD, 0xCB, 0x2F, 0x28, 0x2C, 0x2A, 0x2E, 0x29, 0x2D, 0x2B, 0xAF, 0xA8, 0xAC, 0xAA, 0xAE, 0xA9,
    0xAD, 0xAB, 0x6F, 0x68, 0x6C, 0x6A, 0x6E, 0x69, 0x6D, 0x6B, 0xEF, 0xE8, 0xEC, 0xEA, 0xEE, 0xE9,
    0xED, 0xEB, 0x9F, 0x30, 0x71, 0xD2, 0xE4, 0x29, 0x53, 0xA7, 0x4D, 0x9F, 0x31, 0x73, 0xD6, 0xEC,
    0x39, 0x73, 0xE7, 0xCD, 0x5F, 0xB0, 0x70, 0xD1, 0xE2, 0x25, 0x4B, 0x97, 0x2D, 0x5F, 0xB1, 0x72,
    0xD5, 0xEA, 0x35, 0x6B, 0xD7, 0xAD, 0xDF, 0xB0, 0x71, 0xD3, 0xE6, 0x2D, 0x5B, 0xB7, 0x6D, 0xDF,
    0xB1, 0x73, 0xD7, 0xEE, 0x3D, 0x7B, 0xF7, 0xED, 0x3F, 0x70, 0xF0, 0xD0, 0xE1, 0x23, 0x47, 0x8F,
    0x1D, 0x3F, 0x71, 0xF2, 0xD4, 0xE9, 0x33, 0x67, 0xCF, 0x9D, 0xBF, 0x70, 0xF1, 0xD2, 0xE5, 0x2B,
    0x57, 0xAF, 0x5D, 0xBF, 0x71, 0xF3, 0xD6, 0xED, 0x3B, 0x77, 0xEF, 0xDD, 0x7F, 0xF0, 0xF0, 0xD1,
    0xE3, 0x27, 0x4F, 0x9F, 0x3D, 0x7F, 0xF1, 0xF2, 0xD5, 0xEB, 0x37, 0x6F, 0xDF, 0xBD, 0xFF, 0xF0,
    0xF1, 0xD3, 0xE7, 0x2F, 0x5F, 0xBF, 0x7D, 0xFF, 0xF1, 0xF3, 0xD7, 0xEF, 0x3F, 0x7F, 0xFF, 0xFD,
    0x67, 0x18, 0xF5, 0xFF, 0x88, 0xF6, 0x3F, 0x00, 0xA0, 0x62, 0x7E, 0x90,
];

const MULTI_BLOCK_ZLIB: &[u8] = &[
    0x78, 0x9C, 0x72, 0xCB, 0x2C, 0x2A, 0x2E, 0x51, 0x48, 0xCA, 0xC9, 0x4F, 0xCE, 0x56, 0xC8, 0x4F,
    0x53, 0xC8, 0x2D, 0xCD, 0x29, 0xC9, 0xD4, 0x85, 0x70, 0x8B, 0x4B, 0x8A, 0x52, 0x13, 0x73, 0xF5,
    0x14, 0xDC, 0xE8, 0xA5, 0x04, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0x0B, 0x4E, 0x4D, 0xCE, 0xCF, 0x4B,
    0x81, 0xAA, 0x49, 0x4C, 0x2B, 0x49, 0x2D, 0x52, 0x28, 0xAE, 0xCC, 0x4B, 0x56, 0x48, 0xCB, 0x29,
    0x2D, 0xCE, 0x50, 0xA4, 0xAD, 0x34, 0x00, 0x6C, 0x27, 0x5E, 0xF9,
];

#[test]
fn test_crc32_known_vectors() {
    assert_eq!(crc32(b""), 0x0000_0000);
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    assert_eq!(
        crc32(b"The quick brown fox jumps over the lazy dog"),
        0x414F_A339
    );
}

#[test]
fn test_adler32_known_vectors() {
    assert_eq!(adler32(b""), 0x0000_0001);
    assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    assert_eq!(adler32(b"123456789"), 0x091E_01DE);

    // Exercise chunked modulo path (> ADLER32_NMAX bytes).
    let large = vec![0xABu8; 20_000];
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in &large {
        s1 = (s1 + u32::from(b)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    assert_eq!(adler32(&large), (s2 << 16) | s1);
}

#[test]
fn test_inflate_stored_zlib_and_roundtrip() {
    let decoded = inflate_zlib(STORED_ZLIB, 1024).expect("stored zlib should decode");
    assert_eq!(decoded, b"Uncompressed stored block payload 1234567890");

    // Empty round-trip.
    let empty_z = deflate_stored_zlib(b"");
    assert_eq!(inflate_zlib(&empty_z, 0).expect("empty roundtrip"), b"");

    // Small round-trip.
    let small = b"Deterministic Babelea stored zlib round-trip!";
    let small_z = deflate_stored_zlib(small);
    assert_eq!(
        inflate_zlib(&small_z, small.len()).expect("small roundtrip"),
        small
    );

    // Multi-block stored round-trip (> 65535 bytes -> 3 blocks).
    let multi: Vec<u8> = (0..140_000usize).map(|i| (i % 251) as u8).collect();
    let multi_z = deflate_stored_zlib(&multi);
    assert_eq!(
        inflate_zlib(&multi_z, multi.len()).expect("multi-block roundtrip"),
        multi
    );
}

#[test]
fn test_inflate_fixed_huffman_zlib_and_raw() {
    assert_eq!((FIXED_ZLIB[2] >> 1) & 0x03, 1);
    let out_zlib = inflate_zlib(FIXED_ZLIB, 1024).expect("fixed zlib should decode");
    assert_eq!(out_zlib, FIXED_PLAIN);

    let out_raw = inflate_raw(FIXED_RAW, 1024).expect("fixed raw should decode");
    assert_eq!(out_raw, FIXED_PLAIN);
}

#[test]
fn test_inflate_dynamic_huffman_zlib() {
    assert_eq!((DYNAMIC_ZLIB[2] >> 1) & 0x03, 2);
    let expected = (concat!(
        "The quick brown fox jumps over the lazy dog. ",
        "Pack my box with five dozen liquor jugs! ",
        "Sphinx of black quartz, judge my vow. ",
        "How vexingly quick daft zebras jump. ",
        "0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz "
    ))
    .repeat(6);

    let out = inflate_zlib(DYNAMIC_ZLIB, 4096).expect("dynamic zlib should decode");
    assert_eq!(out, expected.as_bytes());
    assert_eq!(crc32(&out), 0x0F00_4FE1);
    assert_eq!(adler32(&out), 0xE680_DBD2);
}

#[test]
fn test_inflate_overlapping_lz77_runs() {
    let out = inflate_zlib(OVERLAP_ZLIB, 4096).expect("overlapping LZ77 should decode");
    assert_eq!(out, b"ABC".repeat(500));
}

#[test]
fn test_inflate_all_byte_values_and_multi_block() {
    let expected_all: Vec<u8> = (0..=255u8).cycle().take(256 * 3).collect();
    let out_all = inflate_zlib(ALL_BYTES_ZLIB, 2048).expect("all bytes zlib should decode");
    assert_eq!(out_all, expected_all);

    let mut expected_multi = Vec::new();
    for _ in 0..4 {
        expected_multi.extend_from_slice(b"First block of multi-block stream. ");
    }
    for _ in 0..4 {
        expected_multi.extend_from_slice(b"Second block after sync flush! ");
    }
    let out_multi = inflate_zlib(MULTI_BLOCK_ZLIB, 2048).expect("multi-block zlib should decode");
    assert_eq!(out_multi, expected_multi);
}

#[test]
fn test_zlib_bomb_rejection() {
    // 100,000-byte payload compressed to 120 bytes must be rejected when cap is 4096.
    let err = inflate_zlib(BOMB_100K_ZLIB, 4096).unwrap_err();
    assert_eq!(
        err,
        DeflateError::OutputLimitExceeded {
            max_output_bytes: 4096
        }
    );

    // Exact boundary succeeds; exact - 1 fails.
    let ok = inflate_zlib(BOMB_100K_ZLIB, 100_000).expect("exact cap should succeed");
    assert_eq!(ok.len(), 100_000);
    assert!(ok.iter().all(|&b| b == 0));

    let err_boundary = inflate_zlib(BOMB_100K_ZLIB, 99_999).unwrap_err();
    assert_eq!(
        err_boundary,
        DeflateError::OutputLimitExceeded {
            max_output_bytes: 99_999
        }
    );

    // Stored block exceeding max_output_bytes is rejected before copying.
    let stored_err = inflate_zlib(STORED_ZLIB, 10).unwrap_err();
    assert_eq!(
        stored_err,
        DeflateError::OutputLimitExceeded {
            max_output_bytes: 10
        }
    );
}

#[test]
fn test_corrupted_adler32_checksum_rejected() {
    let mut bad = FIXED_ZLIB.to_vec();
    let last = bad.len() - 1;
    bad[last] ^= 0x01;

    let err = inflate_zlib(&bad, 1024).unwrap_err();
    assert!(matches!(err, DeflateError::ChecksumMismatch { .. }));
}

#[test]
fn test_zlib_header_validation_and_fdict_rejection() {
    // Preset dictionary FDICT=1 rejected cleanly.
    assert_eq!(
        inflate_zlib(FDICT_ZLIB, 1024).unwrap_err(),
        DeflateError::PresetDictionaryUnsupported
    );

    // Unsupported compression method (CM != 8).
    let bad_cm = [0x79, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01];
    assert!(matches!(
        inflate_zlib(&bad_cm, 64).unwrap_err(),
        DeflateError::InvalidZlibHeader(_)
    ));

    // Invalid CINFO (> 7).
    let bad_cinfo = [0x88, 0x1F, 0x01, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01];
    assert!(matches!(
        inflate_zlib(&bad_cinfo, 64).unwrap_err(),
        DeflateError::InvalidZlibHeader(_)
    ));

    // Bad CMF/FLG check bits.
    let mut bad_check = STORED_ZLIB.to_vec();
    bad_check[1] ^= 0x02;
    assert!(matches!(
        inflate_zlib(&bad_check, 1024).unwrap_err(),
        DeflateError::InvalidZlibHeader(_)
    ));

    // Truncated stream (< 6 bytes and missing trailer).
    assert_eq!(
        inflate_zlib(&[0x78, 0x01, 0x01], 64).unwrap_err(),
        DeflateError::UnexpectedEof
    );
    let truncated_trailer = &STORED_ZLIB[..STORED_ZLIB.len() - 2];
    assert_eq!(
        inflate_zlib(truncated_trailer, 1024).unwrap_err(),
        DeflateError::UnexpectedEof
    );
}

#[test]
fn test_invalid_deflate_blocks_and_lz77_distance() {
    // Reserved BTYPE = 3 (BFINAL=1, BTYPE=11 -> 0b0000_0111 = 0x07).
    assert_eq!(
        inflate_raw(&[0x07], 64).unwrap_err(),
        DeflateError::InvalidBlockType(3)
    );

    // Stored block with mismatched LEN / NLEN.
    let bad_stored = [0x01, 0x05, 0x00, 0x00, 0x00, b'a', b'b', b'c', b'd', b'e'];
    assert_eq!(
        inflate_raw(&bad_stored, 64).unwrap_err(),
        DeflateError::InvalidStoredLength { len: 5, nlen: 0 }
    );

    // Fixed Huffman block emitting length=3 (sym 257), distance=1 (dist 0) on empty output.
    let invalid_dist = [0x03, 0x02];
    assert_eq!(
        inflate_raw(&invalid_dist, 64).unwrap_err(),
        DeflateError::InvalidDistance {
            distance: 1,
            output_len: 0
        }
    );

    // Dynamic Huffman header with HLIT = 31 + 257 = 288 (> 286).
    // Bits: BFINAL=1 (1), BTYPE=10 (0,1), HLIT=31 (1,1,1,1,1) -> byte0 = 0b1111_1101 = 0xFD.
    let bad_hlit = [0xFD, 0x00, 0x00, 0x00];
    assert!(matches!(
        inflate_raw(&bad_hlit, 64).unwrap_err(),
        DeflateError::InvalidHuffmanTree(_)
    ));

    // Display formatting smoke test.
    let msg = format!(
        "{}",
        DeflateError::OutputLimitExceeded {
            max_output_bytes: 512
        }
    );
    assert!(msg.contains("512"));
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

/// Builds a valid RFC 1951 dynamic Huffman raw deflate stream emitting `b"HI"`
/// with the requested `hdist` (1..=32) where distance codes 30/31 have code length 0.
fn build_dynamic_hdist_block(hdist: usize) -> Vec<u8> {
    assert!((1..=32).contains(&hdist));
    let mut w = BitWriter::new();

    // BFINAL=1, BTYPE=10 (dynamic Huffman)
    w.write_bits(1, 1);
    w.write_bits(2, 2);

    // HLIT = 257 -> 0, HDIST = hdist -> hdist - 1, HCLEN = 18 -> 14
    w.write_bits(0, 5);
    w.write_bits((hdist - 1) as u32, 5);
    w.write_bits(14, 4);

    // CL_ORDER: [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]
    // Assign code length 2 to symbols {0, 1, 2, 18}:
    // Canonical 2-bit codes: sym 0 -> 00, sym 1 -> 01, sym 2 -> 10, sym 18 -> 11.
    let cl_order: [usize; 18] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1];
    for &sym in &cl_order {
        let len = if matches!(sym, 0 | 1 | 2 | 18) { 2 } else { 0 };
        w.write_bits(len, 3);
    }

    // Litlen lengths (257 total):
    //   0..72   -> 0 (72 zeros)
    //   72 ('H') -> 2
    //   73 ('I') -> 2
    //   74..256 -> 0 (182 zeros = 138 + 44)
    //   256 (EOB) -> 1
    // Canonical litlen codes: 256 -> 0 (1 bit), 72 -> 10 (2 bits), 73 -> 11 (2 bits).
    w.write_huffman_msb(0b11, 2); // sym 18
    w.write_bits(72 - 11, 7);
    w.write_huffman_msb(0b10, 2); // sym 2 (for 'H')
    w.write_huffman_msb(0b10, 2); // sym 2 (for 'I')
    w.write_huffman_msb(0b11, 2); // sym 18
    w.write_bits(138 - 11, 7);
    w.write_huffman_msb(0b11, 2); // sym 18
    w.write_bits(44 - 11, 7);
    w.write_huffman_msb(0b01, 2); // sym 1 (for EOB 256)

    // Dist lengths (hdist total): dist[0] = 1, dist[1..hdist] = 0 (so codes 30/31 have len 0).
    w.write_huffman_msb(0b01, 2); // sym 1 (dist 0)
    let rem_zeros = hdist - 1;
    if rem_zeros >= 11 {
        w.write_huffman_msb(0b11, 2); // sym 18
        w.write_bits((rem_zeros - 11) as u32, 7);
    } else {
        for _ in 0..rem_zeros {
            w.write_huffman_msb(0b00, 2); // sym 0
        }
    }

    // Emit 'H' (10), 'I' (11), EOB (0)
    w.write_huffman_msb(0b10, 2);
    w.write_huffman_msb(0b11, 2);
    w.write_huffman_msb(0b0, 1);

    w.finish()
}

/// Builds a Zlib stream with `CINFO = 0` (256-byte sliding window) containing:
/// - Block 1 (stored): 260 distinct bytes
/// - Block 2 (fixed Huffman): one LZ77 back-reference of length 3 at `distance` (256 or 257)
fn build_cinfo0_zlib_with_distance(distance: usize) -> (Vec<u8>, Vec<u8>) {
    let prefix: Vec<u8> = (0..260usize).map(|i| (i % 251) as u8).collect();
    let mut expected = prefix.clone();
    for _ in 0..3 {
        let b = expected[expected.len() - distance];
        expected.push(b);
    }

    let mut w = BitWriter::new();
    // Block 1: BFINAL=0, BTYPE=00 (stored), 260 bytes
    w.write_bits(0, 1);
    w.write_bits(0, 2);
    let len = prefix.len() as u16;
    w.write_bytes_aligned(&len.to_le_bytes());
    w.write_bytes_aligned(&(!len).to_le_bytes());
    w.write_bytes_aligned(&prefix);

    // Block 2: BFINAL=1, BTYPE=01 (fixed Huffman)
    w.write_bits(1, 1);
    w.write_bits(1, 2);
    // Symbol 257 (match length 3): fixed 7-bit code 0000001
    w.write_huffman_msb(0b000_0001, 7);
    match distance {
        256 => {
            // dist_sym 15: base 193, 6 extra bits -> 256 - 193 = 63
            w.write_huffman_msb(15, 5);
            w.write_bits(63, 6);
        }
        257 => {
            // dist_sym 16: base 257, 7 extra bits -> 257 - 257 = 0
            w.write_huffman_msb(16, 5);
            w.write_bits(0, 7);
        }
        _ => panic!("unsupported test distance"),
    }
    // Symbol 256 (EOB): fixed 7-bit code 0000000
    w.write_huffman_msb(0b000_0000, 7);

    let deflate = w.finish();
    let mut zlib = Vec::with_capacity(2 + deflate.len() + 4);
    // CMF = 0x08 (CM=8, CINFO=0 -> 256-byte window), FLG = 0x1D (0x081D % 31 == 0, FDICT=0)
    zlib.push(0x08);
    zlib.push(0x1D);
    zlib.extend_from_slice(&deflate);
    zlib.extend_from_slice(&adler32(&expected).to_be_bytes());
    (zlib, expected)
}

#[test]
fn test_dynamic_huffman_allows_hdist_31_and_32_when_unused() {
    for hdist in [31usize, 32usize] {
        let raw = build_dynamic_hdist_block(hdist);
        let decoded = inflate_raw(&raw, 64)
            .unwrap_or_else(|e| panic!("HDIST={hdist} with unused codes 30/31 must decode: {e}"));
        assert_eq!(decoded, b"HI");
    }
}

#[test]
fn test_zlib_cinfo_window_size_enforced_fail_closed() {
    // CINFO=0 -> 256-byte sliding window: distance 256 succeeds.
    let (zlib_256, expected_256) = build_cinfo0_zlib_with_distance(256);
    let decoded = inflate_zlib(&zlib_256, 1024).expect("distance 256 within 256-byte window");
    assert_eq!(decoded, expected_256);

    // CINFO=0 -> 256-byte sliding window: distance 257 is rejected fail-closed even though output.len() == 260.
    let (zlib_257, _) = build_cinfo0_zlib_with_distance(257);
    assert_eq!(
        inflate_zlib(&zlib_257, 1024).unwrap_err(),
        DeflateError::InvalidDistance {
            distance: 257,
            output_len: 260,
        }
    );
}
