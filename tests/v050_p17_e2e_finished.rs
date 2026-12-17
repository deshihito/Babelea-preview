//! Phase 17 (v0.5.0) Unified Finished-Product E2E Integration Test Suite.
//!
//! Exercises the complete multimodal stack end-to-end across:
//! 1. CLI binary (`babelea ingest-media` / `babelea query-media`) with real PNG,
//!    BMP, PPM, WAV, and VQ-NDJSON files (`--modality auto` and explicit modalities,
//!    `--store-raw-bsrc`, `--mode wand --verify-proof`, `--mode bfmi`).
//! 2. MCP / JSON-RPC 2.0 (`babelea_ingest_media`, `babelea_query_media`,
//!    `babelea_get_media_meta`) with real PNG, BMP, PPM, WAV, and VQ-NDJSON
//!    payloads (`modality: "auto"` and explicit modalities, BSRM `.bsrc`, `.bfmi`,
//!    and `.bproof` Merkle verification + WAV PCM DoS bounds).
//! 3. Video PTS + 8x8 Motion unified non-collision & `.bpack` v2 cross-modal search.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use babelea::bpack::{compile_to_bytes, write_bpack, Bpack, BuildOptions};
use babelea::fact::{Fact, FactKind, SourceRef, TokenBlock, TokenId};
use babelea::index::Index;
use babelea::ingest::media_deflate::{crc32, deflate_stored_zlib};
use babelea::ingest::media_png::{png_to_visual_tokens, PNG_SIGNATURE};
use babelea::ingest::media_raster::raster_to_visual_tokens;
use babelea::overlay::OverlayEngine;
use babelea::serve::media_rpc::handle_media_rpc_method;
use babelea::serve::{parse_json, JsonVal};
use babelea::store::Store;
use babelea::tokenizer::multimodal::{
    encode_rgb_image_patches, ModalityPlane, VISUAL_PATCH_BASE,
    VISUAL_PATCH_END,
};
use babelea::tokenizer::video_motion::{
    encode_video_sequence_diffs, decode_motion_token, MotionConfig, VIDEO_MOTION_BASE,
    VIDEO_MOTION_END,
};
use babelea::tokenizer::video_pts::{
    build_video_segment_tokens, extract_segment_pts_ms, is_pts_token, is_video_framing_token,
    pts_range_query_tokens,
};
use babelea::tokenizer::{O200kTokenizer, Tokenizer};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_test_dir(tag: &str) -> PathBuf {
    let n = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "babelea_p17_e2e_finished_{tag}_{}_{}",
        std::process::id(),
        n
    ));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).expect("create temp test dir");
    p
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(((b1 & 0x0F) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(b2 & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Deterministic 16x16 RGB24 synthetic pattern with distinct visual structure.
fn synthetic_rgb24(w: usize, h: usize, seed: u8) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let r = ((x * 13 + y * 7 + seed as usize * 31) & 0xFF) as u8;
            let g = ((x * 5 + y * 19 + seed as usize * 17) & 0xFF) as u8;
            let b = ((x * 23 + y * 3 + seed as usize * 11) & 0xFF) as u8;
            rgb.push(r);
            rgb.push(g);
            rgb.push(b);
        }
    }
    rgb
}

/// Build a valid 8-bit RGB PNG file using zero-dependency `media_deflate`.
fn encode_test_png_rgb24(width: u32, height: u32, rgb24: &[u8]) -> Vec<u8> {
    fn push_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], payload: &[u8]) {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        let crc_start = out.len();
        out.extend_from_slice(&chunk_type);
        out.extend_from_slice(payload);
        let c = crc32(&out[crc_start..]);
        out.extend_from_slice(&c.to_be_bytes());
    }

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB, deflate, adaptive, non-interlaced

    let row_bytes = width as usize * 3;
    let mut scanlines = Vec::with_capacity(height as usize * (1 + row_bytes));
    for y in 0..height as usize {
        scanlines.push(0u8); // Filter None
        scanlines.extend_from_slice(&rgb24[y * row_bytes..(y + 1) * row_bytes]);
    }
    let zlib_idat = deflate_stored_zlib(&scanlines);

    let mut png = Vec::new();
    png.extend_from_slice(&PNG_SIGNATURE);
    push_chunk(&mut png, *b"IHDR", &ihdr);
    push_chunk(&mut png, *b"IDAT", &zlib_idat);
    push_chunk(&mut png, *b"IEND", &[]);
    png
}

/// Build a valid uncompressed 24-bit bottom-up Windows BMP from RGB24 pixels.
fn encode_test_bmp_rgb24(width: u32, height: u32, rgb24: &[u8]) -> Vec<u8> {
    let row_raw = width as usize * 3;
    let row_padded = (row_raw + 3) & !3;
    let pixel_bytes = row_padded * height as usize;
    let file_size = 14 + 40 + pixel_bytes;

    let mut bmp = Vec::with_capacity(file_size);
    // BITMAPFILEHEADER (14 bytes)
    bmp.extend_from_slice(b"BM");
    bmp.extend_from_slice(&(file_size as u32).to_le_bytes());
    bmp.extend_from_slice(&0u32.to_le_bytes());
    bmp.extend_from_slice(&54u32.to_le_bytes());
    // BITMAPINFOHEADER (40 bytes)
    bmp.extend_from_slice(&40u32.to_le_bytes());
    bmp.extend_from_slice(&(width as i32).to_le_bytes());
    bmp.extend_from_slice(&(height as i32).to_le_bytes());
    bmp.extend_from_slice(&1u16.to_le_bytes()); // planes
    bmp.extend_from_slice(&24u16.to_le_bytes()); // bpp
    bmp.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
    bmp.extend_from_slice(&(pixel_bytes as u32).to_le_bytes());
    bmp.extend_from_slice(&2835i32.to_le_bytes());
    bmp.extend_from_slice(&2835i32.to_le_bytes());
    bmp.extend_from_slice(&0u32.to_le_bytes());
    bmp.extend_from_slice(&0u32.to_le_bytes());

    for y in (0..height as usize).rev() {
        let row = &rgb24[y * row_raw..(y + 1) * row_raw];
        for px in row.chunks_exact(3) {
            bmp.push(px[2]); // B
            bmp.push(px[1]); // G
            bmp.push(px[0]); // R
        }
        bmp.resize(bmp.len() + (row_padded - row_raw), 0);
    }
    bmp
}

/// Build a valid binary Netpbm PPM (`P6`) image from RGB24 pixels.
fn encode_test_ppm_rgb24(width: u32, height: u32, rgb24: &[u8]) -> Vec<u8> {
    let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
    ppm.extend_from_slice(rgb24);
    ppm
}

/// Build a valid 16-bit mono RIFF/WAVE file from `i16` samples.
fn encode_test_wav_i16(sample_rate: u32, samples: &[i16]) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut wav = Vec::with_capacity((44 + data_bytes) as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte_rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block_align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits_per_sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    wav
}

fn synthetic_audio_samples(count: usize, period: usize, amp: i16) -> Vec<i16> {
    (0..count)
        .map(|i| {
            if (i / period) % 2 == 0 {
                amp
            } else {
                -amp
            }
        })
        .collect()
}

fn run_babelea_cli(args: &[&str]) -> JsonVal {
    let bin = env!("CARGO_BIN_EXE_babelea");
    let out = Command::new(bin)
        .args(args)
        .output()
        .expect("spawn babelea binary");
    assert!(
        out.status.success(),
        "babelea {:?} failed (status={}):\nstdout: {}\nstderr: {}",
        args,
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf-8 stdout");
    parse_json(&stdout).expect("parse CLI JSON output")
}

// ============================================================================
// 1. End-to-End CLI Binary Tests (PNG, BMP, PPM, WAV, VQ-NDJSON)
// ============================================================================

#[test]
fn e2e_cli_png_auto_ingest_query_wand_bfmi_and_bproof() {
    let dir = temp_test_dir("cli_png");
    let rgb = synthetic_rgb24(16, 16, 7);
    let png = encode_test_png_rgb24(16, 16, &rgb);

    // Sanity check: PNG, BMP, and PPM of the same RGB24 produce bit-identical visual tokens.
    let bmp = encode_test_bmp_rgb24(16, 16, &rgb);
    let ppm = encode_test_ppm_rgb24(16, 16, &rgb);
    let expected_toks = encode_rgb_image_patches(&rgb, 16, 16);
    assert_eq!(png_to_visual_tokens(&png).unwrap(), expected_toks);
    assert_eq!(raster_to_visual_tokens(&bmp).unwrap(), expected_toks);
    assert_eq!(raster_to_visual_tokens(&ppm).unwrap(), expected_toks);

    let png_path = dir.join("scene.png");
    let pack_path = dir.join("png_shard.bpack");
    std::fs::write(&png_path, &png).unwrap();

    let ingest = run_babelea_cli(&[
        "ingest-media",
        png_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--modality",
        "auto",
        "--caption",
        "osaka harbor sunset png",
        "--store-raw-bsrc",
        "--json",
    ]);
    assert_eq!(ingest.get("modality").and_then(JsonVal::as_str), Some("png"));
    assert_eq!(ingest.get("u24_arena").and_then(JsonVal::as_bool), Some(true));
    assert!(ingest.get("bsrc_path").and_then(JsonVal::as_str).is_some());
    assert!(ingest
        .get("bproof_merkle_root")
        .and_then(JsonVal::as_str)
        .is_some());

    // Query via WAND + --verify-proof
    let q_wand = run_babelea_cli(&[
        "query-media",
        png_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--modality",
        "auto",
        "--mode",
        "wand",
        "--verify-proof",
        "--json",
    ]);
    assert_eq!(q_wand.get("modality").and_then(JsonVal::as_str), Some("png"));
    assert_eq!(
        q_wand.get("proof_verified").and_then(JsonVal::as_bool),
        Some(true)
    );
    assert_eq!(q_wand.get("hit_count").and_then(JsonVal::as_u64), Some(1));

    // Query via BFMI exact u24 subsequence
    let q_bfmi = run_babelea_cli(&[
        "query-media",
        png_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--modality",
        "auto",
        "--mode",
        "bfmi",
        "--json",
    ]);
    assert_eq!(q_bfmi.get("mode").and_then(JsonVal::as_str), Some("bfmi"));
    assert_eq!(q_bfmi.get("hit_count").and_then(JsonVal::as_u64), Some(1));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn e2e_cli_bmp_and_ppm_ingest_and_query() {
    let dir = temp_test_dir("cli_bmp_ppm");
    let rgb = synthetic_rgb24(16, 16, 13);
    let bmp_path = dir.join("tile.bmp");
    let ppm_path = dir.join("tile.ppm");
    std::fs::write(&bmp_path, encode_test_bmp_rgb24(16, 16, &rgb)).unwrap();
    std::fs::write(&ppm_path, encode_test_ppm_rgb24(16, 16, &rgb)).unwrap();

    // BMP ingest -> query (both BMP and cross-format PPM query match the exact same visual patches!)
    let bmp_pack = dir.join("bmp_shard.bpack");
    let bmp_ingest = run_babelea_cli(&[
        "ingest-media",
        bmp_path.to_str().unwrap(),
        "--pack",
        bmp_pack.to_str().unwrap(),
        "--modality",
        "auto",
        "--store-raw-bsrc",
        "--json",
    ]);
    assert_eq!(
        bmp_ingest.get("modality").and_then(JsonVal::as_str),
        Some("bmp")
    );
    let bmp_q = run_babelea_cli(&[
        "query-media",
        ppm_path.to_str().unwrap(),
        "--pack",
        bmp_pack.to_str().unwrap(),
        "--modality",
        "auto",
        "--mode",
        "bfmi",
        "--verify-proof",
        "--json",
    ]);
    assert_eq!(bmp_q.get("modality").and_then(JsonVal::as_str), Some("ppm"));
    assert_eq!(bmp_q.get("hit_count").and_then(JsonVal::as_u64), Some(1));
    assert_eq!(
        bmp_q.get("proof_verified").and_then(JsonVal::as_bool),
        Some(true)
    );

    // PPM ingest -> WAND query
    let ppm_pack = dir.join("ppm_shard.bpack");
    let ppm_ingest = run_babelea_cli(&[
        "ingest-media",
        ppm_path.to_str().unwrap(),
        "--pack",
        ppm_pack.to_str().unwrap(),
        "--modality",
        "ppm",
        "--json",
    ]);
    assert_eq!(
        ppm_ingest.get("modality").and_then(JsonVal::as_str),
        Some("ppm")
    );
    let ppm_q = run_babelea_cli(&[
        "query-media",
        ppm_path.to_str().unwrap(),
        "--pack",
        ppm_pack.to_str().unwrap(),
        "--modality",
        "auto",
        "--mode",
        "wand",
        "--json",
    ]);
    assert_eq!(ppm_q.get("hit_count").and_then(JsonVal::as_u64), Some(1));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn e2e_cli_wav_ingest_and_query() {
    let dir = temp_test_dir("cli_wav");
    let samples = synthetic_audio_samples(1024, 16, 12_000);
    let wav = encode_test_wav_i16(16_000, &samples);
    let wav_path = dir.join("beacon.wav");
    let pack_path = dir.join("wav_shard.bpack");
    std::fs::write(&wav_path, &wav).unwrap();

    let ingest = run_babelea_cli(&[
        "ingest-media",
        wav_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--modality",
        "wav",
        "--caption",
        "acoustic sonar pulse",
        "--store-raw-bsrc",
        "--json",
    ]);
    assert_eq!(ingest.get("modality").and_then(JsonVal::as_str), Some("wav"));
    assert_eq!(ingest.get("u24_arena").and_then(JsonVal::as_bool), Some(true));

    let q_wand = run_babelea_cli(&[
        "query-media",
        wav_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--modality",
        "auto",
        "--mode",
        "wand",
        "--verify-proof",
        "--json",
    ]);
    assert_eq!(q_wand.get("hit_count").and_then(JsonVal::as_u64), Some(1));
    assert_eq!(
        q_wand.get("proof_verified").and_then(JsonVal::as_bool),
        Some(true)
    );

    let q_bfmi = run_babelea_cli(&[
        "query-media",
        wav_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--modality",
        "wav",
        "--mode",
        "bfmi",
        "--json",
    ]);
    assert_eq!(q_bfmi.get("hit_count").and_then(JsonVal::as_u64), Some(1));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn e2e_cli_vq_ndjson_ingest_and_query() {
    let dir = temp_test_dir("cli_vq_ndjson");
    let ndjson = concat!(
        r#"{"encoder":"titok","modality":"image","slot_id":2,"caption":"mountain summit","codes":[101,202,303,404]}"#,
        "\n",
        r#"{"encoder":"encodec","modality":"audio","codebook_idx":1,"caption":"wind chime","codes":[11,22,33,44]}"#,
        "\n"
    );
    let ndjson_path = dir.join("tokens.ndjson");
    let pack_path = dir.join("vq_ndjson.bpack");
    std::fs::write(&ndjson_path, ndjson).unwrap();

    let ingest = run_babelea_cli(&[
        "ingest-media",
        ndjson_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--modality",
        "vq-ndjson",
        "--store-raw-bsrc",
        "--json",
    ]);
    assert_eq!(
        ingest.get("modality").and_then(JsonVal::as_str),
        Some("vq-ndjson")
    );
    assert_eq!(ingest.get("u24_arena").and_then(JsonVal::as_bool), Some(true));

    let q_wand = run_babelea_cli(&[
        "query-media",
        ndjson_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--modality",
        "auto",
        "--mode",
        "wand",
        "--verify-proof",
        "--json",
    ]);
    assert_eq!(
        q_wand.get("modality").and_then(JsonVal::as_str),
        Some("vq-ndjson")
    );
    assert_eq!(q_wand.get("hit_count").and_then(JsonVal::as_u64), Some(1));
    assert_eq!(
        q_wand.get("proof_verified").and_then(JsonVal::as_bool),
        Some(true)
    );

    let q_bfmi = run_babelea_cli(&[
        "query-media",
        ndjson_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--modality",
        "vq-ndjson",
        "--mode",
        "bfmi",
        "--json",
    ]);
    assert_eq!(q_bfmi.get("hit_count").and_then(JsonVal::as_u64), Some(1));

    let _ = std::fs::remove_dir_all(&dir);
}

// ============================================================================
// 2. End-to-End MCP JSON-RPC Tests (PNG, BMP, PPM, WAV, VQ-NDJSON + auto)
// ============================================================================

#[test]
fn e2e_mcp_real_png_bmp_ppm_wav_and_vq_ndjson_auto_and_explicit() {
    let dir = temp_test_dir("mcp_e2e");
    let tok = O200kTokenizer::new();
    let bpack_path = dir.join("multimodal_e2e.bpack");
    write_bpack(
        &bpack_path,
        &Store::new(),
        &Index::new(),
        &tok,
        &BuildOptions::default(),
    )
    .unwrap();
    let mut engine = OverlayEngine::open(&bpack_path, None).unwrap();

    let png_b64 = base64_encode(&encode_test_png_rgb24(16, 16, &synthetic_rgb24(16, 16, 1)));
    let bmp_b64 = base64_encode(&encode_test_bmp_rgb24(16, 16, &synthetic_rgb24(16, 16, 2)));
    let ppm_b64 = base64_encode(&encode_test_ppm_rgb24(16, 16, &synthetic_rgb24(16, 16, 3)));
    let wav_b64 = base64_encode(&encode_test_wav_i16(
        16_000,
        &synthetic_audio_samples(1024, 12, 14_000),
    ));
    let ndjson_line =
        r#"{"encoder":"titok","modality":"image","slot_id":0,"caption":"orbital view","codes":[501,502,503,504]}"#;

    // 1. Ingest PNG with modality: "auto"
    let r_png = handle_media_rpc_method(
        &mut engine,
        &tok,
        "babelea_ingest_media",
        &parse_json(&format!(
            r#"{{"modality":"auto","caption":"png harbor","payload_base64":"{png_b64}","store_bsrc":true,"build_bfmi":true}}"#
        ))
        .unwrap(),
    )
    .expect("ingest PNG via auto");
    assert_eq!(r_png.get("modality").and_then(JsonVal::as_str), Some("png"));
    assert_eq!(r_png.get("u24_arena").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(r_png.get("bsrc_stored").and_then(JsonVal::as_bool), Some(true));

    // 2. Ingest BMP with explicit modality: "bmp"
    let r_bmp = handle_media_rpc_method(
        &mut engine,
        &tok,
        "babelea_ingest_media",
        &parse_json(&format!(
            r#"{{"modality":"bmp","caption":"bmp blueprint","payload_base64":"{bmp_b64}","store_bsrc":true,"build_bfmi":true}}"#
        ))
        .unwrap(),
    )
    .expect("ingest BMP");
    assert_eq!(r_bmp.get("modality").and_then(JsonVal::as_str), Some("bmp"));

    // 3. Ingest PPM with modality: "auto"
    let r_ppm = handle_media_rpc_method(
        &mut engine,
        &tok,
        "babelea_ingest_media",
        &parse_json(&format!(
            r#"{{"modality":"auto","caption":"ppm gradient","payload_base64":"{ppm_b64}","store_bsrc":true,"build_bfmi":true}}"#
        ))
        .unwrap(),
    )
    .expect("ingest PPM via auto");
    assert_eq!(r_ppm.get("modality").and_then(JsonVal::as_str), Some("ppm"));

    // 4. Ingest WAV with modality: "auto"
    let r_wav = handle_media_rpc_method(
        &mut engine,
        &tok,
        "babelea_ingest_media",
        &parse_json(&format!(
            r#"{{"modality":"auto","caption":"wav siren","payload_base64":"{wav_b64}","store_bsrc":true,"build_bfmi":true}}"#
        ))
        .unwrap(),
    )
    .expect("ingest WAV via auto");
    assert_eq!(r_wav.get("modality").and_then(JsonVal::as_str), Some("wav"));

    // 5. Ingest VQ-NDJSON with explicit modality: "vq_ndjson"
    let r_vq = handle_media_rpc_method(
        &mut engine,
        &tok,
        "babelea_ingest_media",
        &parse_json(&format!(
            r#"{{"modality":"vq_ndjson","ndjson":"{}","store_bsrc":true,"build_bfmi":true}}"#,
            ndjson_line.replace('"', "\\\"")
        ))
        .unwrap(),
    )
    .expect("ingest vq_ndjson");
    assert_eq!(
        r_vq.get("modality").and_then(JsonVal::as_str),
        Some("vq_ndjson")
    );
    assert_eq!(r_vq.get("num_facts").and_then(JsonVal::as_u64), Some(5));

    // 6. Query PNG via auto + WAND + bproof
    let q_png = handle_media_rpc_method(
        &mut engine,
        &tok,
        "babelea_query_media",
        &parse_json(&format!(
            r#"{{"modality":"auto","payload_base64":"{png_b64}","mode":"wand","include_bproof":true,"top_k":3}}"#
        ))
        .unwrap(),
    )
    .expect("query PNG via auto");
    let png_hits = q_png.get("hits").and_then(JsonVal::as_arr).unwrap();
    assert!(!png_hits.is_empty());
    assert_eq!(
        png_hits[0].get("fact_id").and_then(JsonVal::as_str),
        r_png.get("fact_id").and_then(JsonVal::as_str)
    );
    assert_eq!(
        q_png
            .get("bproof")
            .and_then(|b| b.get("valid"))
            .and_then(JsonVal::as_bool),
        Some(true)
    );

    // 7. Query WAV via explicit "wav" + BFMI
    let q_wav = handle_media_rpc_method(
        &mut engine,
        &tok,
        "babelea_query_media",
        &parse_json(&format!(
            r#"{{"modality":"wav","payload_base64":"{wav_b64}","mode":"bfmi","top_k":3}}"#
        ))
        .unwrap(),
    )
    .expect("query WAV via bfmi");
    let wav_hits = q_wav.get("hits").and_then(JsonVal::as_arr).unwrap();
    assert!(!wav_hits.is_empty());
    assert_eq!(
        wav_hits[0].get("fact_id").and_then(JsonVal::as_str),
        r_wav.get("fact_id").and_then(JsonVal::as_str)
    );

    // 8. Query VQ-NDJSON via auto + WAND
    let q_vq = handle_media_rpc_method(
        &mut engine,
        &tok,
        "babelea_query_media",
        &parse_json(&format!(
            r#"{{"modality":"auto","ndjson":"{}","mode":"wand","top_k":3}}"#,
            ndjson_line.replace('"', "\\\"")
        ))
        .unwrap(),
    )
    .expect("query vq_ndjson via auto");
    let vq_hits = q_vq.get("hits").and_then(JsonVal::as_arr).unwrap();
    assert!(!vq_hits.is_empty());
    assert_eq!(
        vq_hits[0].get("fact_id").and_then(JsonVal::as_str),
        r_vq.get("fact_id").and_then(JsonVal::as_str)
    );

    // 9. Inspect metadata for every ingested fact via babelea_get_media_meta
    for dense_id in 0..5u64 {
        let meta = handle_media_rpc_method(
            &mut engine,
            &tok,
            "babelea_get_media_meta",
            &parse_json(&format!(r#"{{"fact_dense_id":{dense_id}}}"#)).unwrap(),
        )
        .expect("get_media_meta");
        assert_eq!(
            meta.get("is_binary_media").and_then(JsonVal::as_bool),
            Some(true)
        );
        assert!(meta.get("byte_len").and_then(JsonVal::as_u64).unwrap_or(0) > 0);
    }

    // 10. WAV PCM DoS bound enforcement (4,097 frames at frame_samples=16, hop_samples=16)
    let huge_wav_b64 = base64_encode(&encode_test_wav_i16(
        16_000,
        &vec![1000i16; 16 * 4_097],
    ));
    let dos_err = handle_media_rpc_method(
        &mut engine,
        &tok,
        "babelea_ingest_media",
        &parse_json(&format!(
            r#"{{"modality":"wav","payload_base64":"{huge_wav_b64}","frame_samples":16,"hop_samples":16}}"#
        ))
        .unwrap(),
    )
    .expect_err("WAV exceeding MAX_PCM_FRAMES must be rejected");
    assert!(
        dos_err.contains("frame count"),
        "expected frame count DoS error, got: {dos_err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

// ============================================================================
// 3. Video PTS + 8x8 Motion Unified Non-Collision & .bpack v2 Search Test
// ============================================================================

#[test]
fn e2e_video_pts_and_motion_non_collision_and_bpack_v2_search() {
    let tok = O200kTokenizer::new();
    let w = 16usize;
    let h = 16usize;

    // 3 frames: frame 0 -> frame 1 shifts a bright 8x8 block right; frame 1 -> frame 2 shifts it down.
    let mut f0 = vec![20u8; w * h * 3];
    let mut f1 = vec![20u8; w * h * 3];
    let mut f2 = vec![20u8; w * h * 3];
    for y in 0..8 {
        for x in 0..8 {
            let i0 = (y * w + x) * 3;
            f0[i0] = 240;
            f0[i0 + 1] = 200;
            f0[i0 + 2] = 60;

            let i1 = (y * w + (x + 2)) * 3;
            f1[i1] = 240;
            f1[i1 + 1] = 200;
            f1[i1 + 2] = 60;

            let i2 = ((y + 2) * w + (x + 2)) * 3;
            f2[i2] = 240;
            f2[i2 + 1] = 200;
            f2[i2 + 2] = 60;
        }
    }

    let diffs = encode_video_sequence_diffs(
        &[f0.as_slice(), f1.as_slice(), f2.as_slice()],
        w as u32,
        h as u32,
        MotionConfig::default(),
    )
    .expect("encode video motion diffs");
    assert_eq!(diffs.len(), 2);
    assert!(!diffs[0].motion_tokens.is_empty());
    assert!(!diffs[1].motion_tokens.is_empty());

    // Build two video segments at distinct PTS timestamps (12_400 ms and 45_200 ms)
    // combining caption text, PTS hierarchy, visual keyframe patches, and 8x8 motion tokens.
    let vis0 = encode_rgb_image_patches(&f0, w, h);
    let vis1 = encode_rgb_image_patches(&f1, w, h);

    let mut seg0 = build_video_segment_tokens(
        &tok.encode_text("robot arm pans right"),
        12_400,
        true,
        &vis0,
        &[],
    );
    seg0.extend_from_slice(&diffs[0].motion_tokens);

    let mut seg1 = build_video_segment_tokens(
        &tok.encode_text("robot arm lowers payload"),
        45_200,
        false,
        &vis1,
        &[],
    );
    seg1.extend_from_slice(&diffs[1].motion_tokens);

    // Verify strict u24 plane non-collision across every emitted token in both segments.
    for &t in seg0.iter().chain(seg1.iter()) {
        let is_pts = is_pts_token(t);
        let is_vframe = is_video_framing_token(t);
        let is_motion = decode_motion_token(t).is_some();
        let is_vis = (VISUAL_PATCH_BASE..=VISUAL_PATCH_END).contains(&t);
        let is_aud = ModalityPlane::classify(t) == Some(ModalityPlane::AudioRvq);
        let categories = usize::from(is_pts)
            + usize::from(is_vframe)
            + usize::from(is_motion)
            + usize::from(is_vis)
            + usize::from(is_aud);
        assert!(
            categories <= 1,
            "token 0x{t:06X} collided across multiple multimodal token subspaces!"
        );
        if is_motion {
            assert!((VIDEO_MOTION_BASE..=VIDEO_MOTION_END).contains(&t));
            assert_eq!(
                ModalityPlane::classify(t),
                Some(ModalityPlane::FramingMediaAnchor)
            );
        }
    }
    assert_eq!(extract_segment_pts_ms(&seg0), vec![12_400]);
    assert_eq!(extract_segment_pts_ms(&seg1), vec![45_200]);

    // Compile both video segments into a single .bpack v2 shard.
    let make_fact = |id: u64, tokens: Vec<TokenId>, title: &str| Fact {
        id,
        surface_tokens: tokens.clone(),
        block: TokenBlock { tokens },
        entities: Vec::new(),
        kind: FactKind::Event,
        valid_from: None,
        valid_to: None,
        validity_explicit: false,
        recorded_at: 20_500,
        supersedes: None,
        superseded_by: None,
        subject: None,
        predicate: None,
        source: SourceRef {
            pack: "video_e2e".to_string(),
            span: (0, 0),
            title: Some(title.to_string()),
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
    };

    let f_seg0 = make_fact(1001, seg0, "seg0");
    let f_seg1 = make_fact(1002, seg1, "seg1");
    let mut store = Store::new();
    let mut index = Index::new();
    index.add(&f_seg0);
    index.add(&f_seg1);
    store.insert(f_seg0);
    store.insert(f_seg1);

    let bpack_bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let pack = Bpack::from_bytes(bpack_bytes).expect("open video .bpack v2");
    assert!(pack.is_u24_arena(), "video .bpack must use u24 TokenArena");

    // 1. PTS time-range query [12_000 ms, 13_000 ms] -> hits seg0 (fact 1001) only.
    let pts_query = pts_range_query_tokens(12_000, 13_000);
    let (pts_hits, _) = pack.search_cross_modal_wand(&pts_query, None, None, None, 5);
    assert!(!pts_hits.is_empty(), "PTS range query must match seg0");
    assert_eq!(pts_hits[0].fact_id, 1001);

    // 2. 8x8 motion token query from diff[1] -> hits seg1 (fact 1002) at rank #1.
    let (motion_hits, _) =
        pack.search_cross_modal_wand(&diffs[1].motion_tokens, None, None, None, 5);
    assert!(!motion_hits.is_empty(), "motion query must match seg1");
    assert_eq!(motion_hits[0].fact_id, 1002);

    // 3. Cross-modal text caption query -> hits seg1 (fact 1002).
    let text_q = tok.encode_text("lowers payload");
    let (text_hits, _) =
        pack.search_cross_modal_wand(&text_q, Some(ModalityPlane::TextBpe), None, None, 5);
    assert!(!text_hits.is_empty(), "caption query must match seg1");
    assert_eq!(text_hits[0].fact_id, 1002);
}

// ============================================================================
// 4. PR #144 Devin Review Regression Tests (All 6 Findings)
// ============================================================================

#[test]
fn regression_144_1_oversized_65535_token_ingest_rejected_fail_closed_cli_and_mcp() {
    use babelea::cli_media::{
        run_ingest_media, sidecar_bsrc_path, CliMediaError, IngestMediaArgs, MediaModality,
    };

    let dir = temp_test_dir("reg144_token_cap");
    let tok = O200kTokenizer::new();

    // 1. CLI: 65,534 VQ tokens -> [EXT_VQ_START, ...65534..., EXT_VQ_END] = 65,536 > u16::MAX (65,535).
    // Must fail closed BEFORE writing .bpack or .bsrc sidecars!
    let vq_path = dir.join("oversized.vq");
    let cli_pack = dir.join("oversized_cli.bpack");
    let mut vq_text = String::with_capacity(65_534 * 2);
    for i in 0..65_534u32 {
        if i > 0 {
            vq_text.push(' ');
        }
        vq_text.push_str(&(i % 10).to_string());
    }
    std::fs::write(&vq_path, &vq_text).unwrap();

    let args = IngestMediaArgs {
        input_path: vq_path,
        pack_path: cli_pack.clone(),
        caption: None,
        modality: MediaModality::VqTokens,
        width: None,
        height: None,
        store_raw_bsrc: true,
        as_json: true,
    };
    let cli_err = run_ingest_media(&tok, &args).expect_err("CLI must reject > 65,535 tokens");
    assert!(
        matches!(cli_err, CliMediaError::InvalidInput(_)),
        "expected InvalidInput, got {cli_err:?}"
    );
    assert!(
        cli_err.to_string().contains("65535"),
        "error should mention 65535 limit: {cli_err}"
    );
    assert!(!cli_pack.exists(), ".bpack must not be written on cap violation");
    assert!(
        !sidecar_bsrc_path(&cli_pack).exists(),
        ".bsrc sidecar must not be written on cap violation"
    );

    // 2. MCP: 1x300,000 PGM (300,000 pixels <= MAX_RPC_IMAGE_PIXELS, 300 KB <= 4 MiB)
    // yields 37,500 patch rows * 2 + 2 = 75,002 tokens > u16::MAX (65,535).
    // Must fail closed BEFORE writing .bsrc or mutating .bpack!
    let mcp_pack = dir.join("oversized_mcp.bpack");
    write_bpack(
        &mcp_pack,
        &Store::new(),
        &Index::new(),
        &tok,
        &BuildOptions::default(),
    )
    .unwrap();
    let mut engine = OverlayEngine::open(&mcp_pack, None).unwrap();

    let mut tall_pgm = b"P5\n1 300000\n255\n".to_vec();
    tall_pgm.resize(tall_pgm.len() + 300_000, 128u8);
    let tall_b64 = base64_encode(&tall_pgm);

    let req = parse_json(&format!(
        r#"{{"pack_path":"oversized_mcp.bpack","modality":"ppm","payload_base64":"{tall_b64}","store_bsrc":true}}"#
    ))
    .unwrap();
    let mcp_err = handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &req)
        .expect_err("MCP must reject > 65,535 tokens fail-closed");
    assert!(
        mcp_err.contains("65535"),
        "expected 65535 cap error, got: {mcp_err}"
    );
    assert!(
        !mcp_pack.with_extension("bsrc").exists(),
        "MCP .bsrc must not be written on > 65,535 token rejection"
    );
    let pack = Bpack::open(&mcp_pack).unwrap();
    assert_eq!(pack.num_facts(), 0, ".bpack must remain untouched");
}

#[test]
fn regression_144_2_and_6_predecode_rpc_pixel_cap_and_full_hd_query_symmetry() {
    use babelea::ingest::media_png::{decode_png_with_max_pixels, PngDecodeError};
    use babelea::ingest::media_raster::{decode_raster_with_max_pixels, RasterDecodeError};
    use babelea::serve::media_rpc::{MAX_MEDIA_VQ_TOKENS, MAX_RPC_IMAGE_PIXELS};

    let dir = temp_test_dir("reg144_fullhd");
    let tok = O200kTokenizer::new();
    let pack_path = dir.join("fullhd.bpack");
    write_bpack(
        &pack_path,
        &Store::new(),
        &Index::new(),
        &tok,
        &BuildOptions::default(),
    )
    .unwrap();
    let mut engine = OverlayEngine::open(&pack_path, None).unwrap();

    // 1. Craft a tiny PNG with 2048x2048 IHDR (4,194,304 > 2,073,600) and dummy invalid IDAT.
    // Because the pixel cap runs on IHDR BEFORE inflating IDAT, it must return TooManyPixels!
    fn push_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], payload: &[u8]) {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        let crc_start = out.len();
        out.extend_from_slice(&chunk_type);
        out.extend_from_slice(payload);
        let c = crc32(&out[crc_start..]);
        out.extend_from_slice(&c.to_be_bytes());
    }
    let mut bomb_png = Vec::new();
    bomb_png.extend_from_slice(&PNG_SIGNATURE);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&2048u32.to_be_bytes());
    ihdr.extend_from_slice(&2048u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    push_png_chunk(&mut bomb_png, *b"IHDR", &ihdr);
    push_png_chunk(&mut bomb_png, *b"IDAT", &[0x00, 0xFF, 0x00]); // intentionally corrupt zlib
    push_png_chunk(&mut bomb_png, *b"IEND", &[]);

    assert!(matches!(
        decode_png_with_max_pixels(&bomb_png, MAX_RPC_IMAGE_PIXELS),
        Err(PngDecodeError::TooManyPixels {
            width: 2048,
            height: 2048,
            max
        }) if max == MAX_RPC_IMAGE_PIXELS as usize
    ));

    // Raster pre-decode header cap also rejects 2048x2048 PGM before allocating pixel buffer.
    let bomb_pgm = b"P5\n2048 2048\n255\n\x00".to_vec();
    assert!(matches!(
        decode_raster_with_max_pixels(&bomb_pgm, MAX_RPC_IMAGE_PIXELS),
        Err(RasterDecodeError::ImageTooLarge {
            width: 2048,
            height: 2048,
            max_pixels
        }) if max_pixels == MAX_RPC_IMAGE_PIXELS as usize
    ));

    let bomb_b64 = base64_encode(&bomb_png);
    let ingest_bomb = parse_json(&format!(
        r#"{{"pack_path":"fullhd.bpack","modality":"png","payload_base64":"{bomb_b64}"}}"#
    ))
    .unwrap();
    let err_in = handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &ingest_bomb)
        .expect_err("MCP ingest must reject 2048x2048 PNG pre-decode");
    assert!(
        err_in.contains("2048x2048") && err_in.contains("2073600"),
        "expected TooManyPixels error on ingest, got: {err_in}"
    );

    let query_bomb = parse_json(&format!(
        r#"{{"pack_path":"fullhd.bpack","modality":"auto","payload_base64":"{bomb_b64}"}}"#
    ))
    .unwrap();
    let err_q = handle_media_rpc_method(&mut engine, &tok, "babelea_query_media", &query_bomb)
        .expect_err("MCP query must reject 2048x2048 PNG pre-decode");
    assert!(
        err_q.contains("2048x2048") && err_q.contains("2073600"),
        "expected TooManyPixels error on query, got: {err_q}"
    );

    // 2. Full-HD 1920x1080 grayscale PGM (2,073,600 pixels -> 32,537 tokens > 16,384)
    // must ingest AND query symmetrically in MCP (both explicit and modality: auto)!
    let mut hd_pgm = b"P5\n1920 1080\n255\n".to_vec();
    hd_pgm.reserve(1920 * 1080);
    for y in 0..1080usize {
        for x in 0..1920usize {
            hd_pgm.push(((x * 7 + y * 13) & 0xFF) as u8);
        }
    }
    let hd_b64 = base64_encode(&hd_pgm);

    let ingest_hd = parse_json(&format!(
        r#"{{"pack_path":"fullhd.bpack","modality":"auto","caption":"full hd test frame","payload_base64":"{hd_b64}"}}"#
    ))
    .unwrap();
    let hd_in_res = handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &ingest_hd)
        .expect("Full-HD 1920x1080 ingest must succeed");
    let num_tokens = hd_in_res.get("num_tokens").and_then(JsonVal::as_u64).unwrap() as usize;
    assert!(
        num_tokens > MAX_MEDIA_VQ_TOKENS && num_tokens <= u16::MAX as usize,
        "expected Full-HD token count in ({MAX_MEDIA_VQ_TOKENS}..=65535), got {num_tokens}"
    );

    let query_hd = parse_json(&format!(
        r#"{{"pack_path":"fullhd.bpack","modality":"auto","payload_base64":"{hd_b64}","mode":"wand","top_k":3}}"#
    ))
    .unwrap();
    let hd_q_res = handle_media_rpc_method(&mut engine, &tok, "babelea_query_media", &query_hd)
        .expect("Full-HD 1920x1080 query must succeed symmetrically");
    assert_eq!(hd_q_res.get("hit_count").and_then(JsonVal::as_u64), Some(1));

    // 3. Raw query_tokens still enforces strict MAX_MEDIA_VQ_TOKENS (16,384) cap.
    let too_many_vq = vec!["1"; MAX_MEDIA_VQ_TOKENS + 1].join(",");
    let vq_q = parse_json(&format!(
        r#"{{"pack_path":"fullhd.bpack","query_tokens":[{too_many_vq}]}}"#
    ))
    .unwrap();
    let vq_err = handle_media_rpc_method(&mut engine, &tok, "babelea_query_media", &vq_q)
        .expect_err("raw query_tokens > 16384 must remain rejected");
    assert!(
        vq_err.contains("16384"),
        "expected 16384 cap error for raw query_tokens, got: {vq_err}"
    );
}

#[test]
fn regression_144_4_pcm32_and_wave_format_extensible_cli_ingest_to_mcp_query_roundtrip() {
    use babelea::ingest::media_wav::{KSDATAFORMAT_SUBTYPE_PCM, WAV_FORMAT_EXTENSIBLE, WAV_FORMAT_PCM};

    let dir = temp_test_dir("reg144_wav_ext");
    let tok = O200kTokenizer::new();
    let samples = synthetic_audio_samples(1024, 10, 14_000);

    // Build a 32-bit signed LE integer PCM WAV (format tag 1, bits_per_sample 32)
    let mut data32 = Vec::with_capacity(samples.len() * 4);
    for &s in &samples {
        let s32 = (s as i32) << 16;
        data32.extend_from_slice(&s32.to_le_bytes());
    }
    let build_wav = |fmt_chunk: &[u8], data: &[u8]| -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(b"WAVE");
        body.extend_from_slice(b"fmt ");
        body.extend_from_slice(&(fmt_chunk.len() as u32).to_le_bytes());
        body.extend_from_slice(fmt_chunk);
        body.extend_from_slice(b"data");
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(data);
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    };

    // 1. Standard 32-bit integer PCM WAV
    let mut fmt_pcm32 = Vec::with_capacity(16);
    fmt_pcm32.extend_from_slice(&WAV_FORMAT_PCM.to_le_bytes());
    fmt_pcm32.extend_from_slice(&1u16.to_le_bytes());
    fmt_pcm32.extend_from_slice(&16_000u32.to_le_bytes());
    fmt_pcm32.extend_from_slice(&(16_000u32 * 4).to_le_bytes());
    fmt_pcm32.extend_from_slice(&4u16.to_le_bytes());
    fmt_pcm32.extend_from_slice(&32u16.to_le_bytes());
    let wav_pcm32 = build_wav(&fmt_pcm32, &data32);

    // 2. WAVE_FORMAT_EXTENSIBLE (0xFFFE) 32-bit integer PCM WAV of the same audio
    let mut fmt_ext = Vec::with_capacity(40);
    fmt_ext.extend_from_slice(&WAV_FORMAT_EXTENSIBLE.to_le_bytes());
    fmt_ext.extend_from_slice(&1u16.to_le_bytes());
    fmt_ext.extend_from_slice(&16_000u32.to_le_bytes());
    fmt_ext.extend_from_slice(&(16_000u32 * 4).to_le_bytes());
    fmt_ext.extend_from_slice(&4u16.to_le_bytes());
    fmt_ext.extend_from_slice(&32u16.to_le_bytes());
    fmt_ext.extend_from_slice(&22u16.to_le_bytes()); // cbSize
    fmt_ext.extend_from_slice(&32u16.to_le_bytes()); // valid_bits_per_sample
    fmt_ext.extend_from_slice(&0u32.to_le_bytes());  // channel mask
    fmt_ext.extend_from_slice(&KSDATAFORMAT_SUBTYPE_PCM);
    let wav_ext = build_wav(&fmt_ext, &data32);

    // Ingest 32-bit PCM WAV via CLI binary
    let wav_path = dir.join("tone_pcm32.wav");
    let pack_path = dir.join("wav_ext_roundtrip.bpack");
    std::fs::write(&wav_path, &wav_pcm32).unwrap();

    let cli_in = run_babelea_cli(&[
        "ingest-media",
        wav_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--modality",
        "wav",
        "--json",
    ]);
    assert_eq!(cli_in.get("modality").and_then(JsonVal::as_str), Some("wav"));

    // Query that CLI-produced .bpack via MCP using the WAVE_FORMAT_EXTENSIBLE WAV (BFMI exact match!)
    let mut engine = OverlayEngine::open(&pack_path, None).unwrap();
    let ext_b64 = base64_encode(&wav_ext);
    let q_req = parse_json(&format!(
        r#"{{"pack_path":"wav_ext_roundtrip.bpack","modality":"wav","payload_base64":"{ext_b64}","mode":"bfmi","top_k":3}}"#
    ))
    .unwrap();
    let q_res = handle_media_rpc_method(&mut engine, &tok, "babelea_query_media", &q_req)
        .expect("MCP query with WAVE_FORMAT_EXTENSIBLE WAV must succeed");
    assert_eq!(
        q_res.get("hit_count").and_then(JsonVal::as_u64),
        Some(1),
        "32-bit PCM CLI ingest and WAVE_FORMAT_EXTENSIBLE MCP query must produce identical tokens"
    );
}

#[test]
fn regression_144_5_malformed_vq_ndjson_under_auto_fails_closed_no_pcm_fallback() {
    use babelea::cli_media::{run_ingest_media, IngestMediaArgs, MediaModality};

    let dir = temp_test_dir("reg144_bad_ndjson");
    let tok = O200kTokenizer::new();

    // Even byte length JSON object with out-of-range VQ code 65536 (would previously fall back to s16le PCM!).
    let mut malformed = r#"{"encoder":"titok","codes":[65536]}"#.to_string();
    if malformed.len() % 2 != 0 {
        malformed.push('\n');
    }
    assert_eq!(malformed.len() % 2, 0, "must have even byte length");

    // 1. CLI auto-detection (extensionless file) must fail closed, NOT ingest as audio-pcm!
    let cli_file = dir.join("payload_auto");
    let cli_pack = dir.join("bad_ndjson_cli.bpack");
    std::fs::write(&cli_file, malformed.as_bytes()).unwrap();
    let cli_err = run_ingest_media(
        &tok,
        &IngestMediaArgs {
            input_path: cli_file,
            pack_path: cli_pack.clone(),
            caption: None,
            modality: MediaModality::Auto,
            width: None,
            height: None,
            store_raw_bsrc: false,
            as_json: true,
        },
    )
    .expect_err("CLI auto must fail closed on malformed VQ NDJSON");
    assert!(
        cli_err.to_string().contains("VQ NDJSON"),
        "expected VQ NDJSON error in CLI, got: {cli_err}"
    );
    assert!(!cli_pack.exists(), ".bpack must not be created on malformed NDJSON");

    // 2. MCP auto-detection (via payload_base64) must also fail closed, NOT fall back to audio_pcm!
    let mcp_pack = dir.join("bad_ndjson_mcp.bpack");
    write_bpack(
        &mcp_pack,
        &Store::new(),
        &Index::new(),
        &tok,
        &BuildOptions::default(),
    )
    .unwrap();
    let mut engine = OverlayEngine::open(&mcp_pack, None).unwrap();
    let bad_b64 = base64_encode(malformed.as_bytes());

    let in_req = parse_json(&format!(
        r#"{{"pack_path":"bad_ndjson_mcp.bpack","modality":"auto","payload_base64":"{bad_b64}"}}"#
    ))
    .unwrap();
    let mcp_in_err = handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &in_req)
        .expect_err("MCP ingest auto must fail closed on malformed VQ NDJSON");
    assert!(
        mcp_in_err.contains("VQ NDJSON"),
        "expected VQ NDJSON error in MCP ingest, got: {mcp_in_err}"
    );

    let q_req = parse_json(&format!(
        r#"{{"pack_path":"bad_ndjson_mcp.bpack","modality":"auto","payload_base64":"{bad_b64}"}}"#
    ))
    .unwrap();
    let mcp_q_err = handle_media_rpc_method(&mut engine, &tok, "babelea_query_media", &q_req)
        .expect_err("MCP query auto must fail closed on malformed VQ NDJSON");
    assert!(
        mcp_q_err.contains("VQ NDJSON"),
        "expected VQ NDJSON error in MCP query, got: {mcp_q_err}"
    );
}

#[test]
fn regression_144_3_custom_non_o200k_tokenizer_vq_ndjson_cli_roundtrip() {
    use babelea::cli_media::{
        run_ingest_media, run_query_media, run_query_media_with_tokenizer, IngestMediaArgs,
        MediaModality, QueryMediaArgs, QueryMediaMode,
    };

    /// Deterministic custom tokenizer whose token IDs live in 50_000..=59_999 (disjoint from O200k
    /// for typical ASCII words), proving `run_query_media_with_tokenizer` honors the caller's tokenizer.
    struct CustomBvocabMock;

    impl Tokenizer for CustomBvocabMock {
        fn id(&self) -> &str {
            "custom-bvocab-mock-v1"
        }
        fn encode_fact(&self, text: &str) -> TokenBlock {
            TokenBlock {
                tokens: self.encode_text(text),
            }
        }
        fn delimiter(&self) -> TokenId {
            59_999
        }
        fn encode_text(&self, text: &str) -> Vec<TokenId> {
            text.split_whitespace()
                .map(|w| {
                    let mut h = 2166136261u32;
                    for &b in w.as_bytes() {
                        h ^= b as u32;
                        h = h.wrapping_mul(16777619);
                    }
                    50_000 + (h % 9_000)
                })
                .collect()
        }
        fn decode(&self, _tokens: &[TokenId]) -> String {
            String::new()
        }
    }

    let dir = temp_test_dir("reg144_custom_tok");
    let custom_tok = CustomBvocabMock;
    let ndjson_path = dir.join("custom_clip.ndjson");
    let pack_path = dir.join("custom_tok.bpack");
    let ndjson = r#"{"encoder":"titok","slot_id":0,"modality":"image","codes":[77,88,99],"caption":"custom bvocab harbor beacon"}"#;
    std::fs::write(&ndjson_path, ndjson).unwrap();

    let ingest_report = run_ingest_media(
        &custom_tok,
        &IngestMediaArgs {
            input_path: ndjson_path.clone(),
            pack_path: pack_path.clone(),
            caption: None,
            modality: MediaModality::Auto,
            width: None,
            height: None,
            store_raw_bsrc: false,
            as_json: true,
        },
    )
    .expect("ingest VQ NDJSON with custom tokenizer");
    assert_eq!(ingest_report.modality, MediaModality::VqNdjson);

    let q_args = QueryMediaArgs {
        query_path: ndjson_path,
        pack_path,
        modality: MediaModality::Auto,
        width: None,
        height: None,
        top_k: 5,
        mode: QueryMediaMode::Bfmi,
        verify_proof: false,
        as_json: true,
    };

    // Exact BFMI subsequence query with the matching custom tokenizer MUST hit!
    let q_custom = run_query_media_with_tokenizer(&q_args, &custom_tok)
        .expect("query-media with matching custom tokenizer");
    assert_eq!(
        q_custom.hits.len(),
        1,
        "custom tokenizer BFMI round-trip must match ingested VQ NDJSON + caption tokens"
    );

    // Querying with default O200k wrapper encodes the NDJSON caption differently, so BFMI exact
    // subsequence must NOT match — confirming the custom tokenizer was genuinely used.
    let q_default = run_query_media(&q_args).expect("query-media with default O200k");
    assert_eq!(
        q_default.hits.len(),
        0,
        "mismatched default O200k tokenizer must not produce exact BFMI match against custom-tokenizer caption"
    );
}
