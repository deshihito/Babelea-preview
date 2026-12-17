//! Phase 17 (v0.5.0) E2E Integration Test Suite for `babelea ingest-media` and
//! `babelea query-media` (Epic #127, Sub-issue #131).
//!
//! Exercises both library entrypoints (`babelea::cli_media`) and the compiled
//! `babelea` CLI binary (`env!("CARGO_BIN_EXE_babelea")`):
//! - Raw RGB24 (`--width`/`--height`), raw s16le PCM, and whitespace/comma VQ tokens
//! - Interleaved `--caption` text BPE + `u24` multimodal `TokenBlock` in `.bpack` v2
//! - `.bsrc` (`BSRM`) raw binary media sidecar round-trip + media anchor resolution
//! - Cross-modal WAND (`--mode wand`) and `.bfmi` `u24` subsequence (`--mode bfmi`)
//! - `.bproof` Merkle integrity verification (`--verify-proof`) + tamper fail-closed
//! - Invalid CLI flags and missing arguments fail-closed with exit code 2

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use babelea::bpack::{Bpack, BsrcStore};
use babelea::cli_media::{
    encode_media_bytes, exec_ingest_media_cli, exec_query_media_cli, parse_ingest_media_args,
    parse_query_media_args, run_ingest_media, run_query_media, sidecar_bproof_path,
    sidecar_bsrc_path, CliMediaError, IngestMediaArgs, MediaModality, QueryMediaArgs,
    QueryMediaMode,
};
use babelea::serve::parse_json;
use babelea::tokenizer::multimodal::{ModalityPlane, EXT_VQ_END, EXT_VQ_START};
use babelea::tokenizer::O200kTokenizer;

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_test_dir(tag: &str) -> PathBuf {
    let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "babelea_p17_cli_media_{tag}_{}_{}_{}",
        std::process::id(),
        nanos,
        seq
    ));
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

/// Generate a deterministic RGB24 image with distinct spatial quadrants.
fn make_rgb24_image(width: usize, height: usize, seed: u8) -> Vec<u8> {
    let mut buf = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 13 + y * 5 + seed as usize * 31) % 256) as u8;
            let g = ((x * 7 + y * 17 + seed as usize * 19) % 256) as u8;
            let b = ((x * 3 + y * 11 + seed as usize * 43) % 256) as u8;
            buf.push(r);
            buf.push(g);
            buf.push(b);
        }
    }
    buf
}

/// Generate a deterministic s16le PCM waveform with non-zero energy and zero crossings.
fn make_pcm_s16le(num_samples: usize, period: usize, amp: i16) -> Vec<u8> {
    let mut buf = Vec::with_capacity(num_samples * 2);
    let half = (period / 2).max(1);
    for i in 0..num_samples {
        let sample: i16 = if (i / half) % 2 == 0 { amp } else { -amp };
        buf.extend_from_slice(&sample.to_le_bytes());
    }
    buf
}

#[test]
fn lib_ingest_and_query_rgb24_with_caption_bsrc_and_bproof() {
    let dir = temp_test_dir("lib_rgb24");
    let img_path = dir.join("frame.rgb");
    let pack_path = dir.join("frame.bpack");
    let rgb = make_rgb24_image(16, 16, 7);
    std::fs::write(&img_path, &rgb).unwrap();

    let tok = O200kTokenizer::new();
    let ingest_args = IngestMediaArgs {
        input_path: img_path.clone(),
        pack_path: pack_path.clone(),
        caption: Some("Thermal camera red hotspot".to_string()),
        modality: MediaModality::ImageRgb,
        width: Some(16),
        height: Some(16),
        store_raw_bsrc: true,
        as_json: true,
    };
    let report = run_ingest_media(&tok, &ingest_args).expect("ingest RGB24");
    assert_eq!(report.modality, MediaModality::ImageRgb);
    assert!(report.is_u24_arena, "must compile to 3B/token u24 arena");
    assert!(report.caption_token_count > 0, "caption tokens must be interleaved");
    assert!(report.media_token_count >= 6, "2x2 patches + framing + anchors");
    assert!(report.bsrc_path.is_some());
    assert!(report.bproof_path.is_some());

    // Verify `.bsrc` BSRM raw binary media round-trip and anchor binding.
    let pack = Bpack::open(&pack_path).expect("open .bpack");
    assert_eq!(pack.num_facts(), 1);
    let bsrc = BsrcStore::open(&sidecar_bsrc_path(&pack_path)).expect("open .bsrc");
    assert!(bsrc.is_binary_media(), ".bsrc must carry BSRM binary media magic");
    assert_eq!(pack.resolve_media_span(0, &bsrc), Some(rgb.as_slice()));
    let anchors = pack.fact_media_anchors(0);
    assert!(
        anchors.iter().any(|a| a.media_index == Some(0)),
        "fact must carry indexed .bsrc media anchor 0"
    );

    // Query with WAND + --verify-proof.
    let q_wand = QueryMediaArgs {
        query_path: img_path.clone(),
        pack_path: pack_path.clone(),
        modality: MediaModality::Auto,
        width: Some(16),
        height: Some(16),
        top_k: 5,
        mode: QueryMediaMode::Wand,
        verify_proof: true,
        as_json: true,
    };
    let wand_res = run_query_media(&q_wand).expect("query WAND + bproof");
    assert_eq!(wand_res.hits.len(), 1);
    assert_eq!(wand_res.hits[0].fact_id, report.fact_id);
    assert_eq!(wand_res.hits[0].bsrc_span, Some((0, rgb.len())));
    assert!(wand_res.proof.as_ref().is_some_and(|p| p.valid && p.verified_spans == 1));

    // Query with BFMI + --verify-proof.
    let q_bfmi = QueryMediaArgs {
        mode: QueryMediaMode::Bfmi,
        ..q_wand
    };
    let bfmi_res = run_query_media(&q_bfmi).expect("query BFMI + bproof");
    assert_eq!(bfmi_res.hits.len(), 1);
    assert_eq!(bfmi_res.hits[0].fact_id, report.fact_id);
    assert!(bfmi_res.proof.as_ref().is_some_and(|p| p.valid));

    // Tamper with `.bproof` and verify fail-closed rejection.
    let bproof_p = sidecar_bproof_path(&pack_path);
    let mut tampered = std::fs::read(&bproof_p).unwrap();
    let last = tampered.len() - 1;
    tampered[last] ^= 0xFF;
    std::fs::write(&bproof_p, &tampered).unwrap();
    let err = run_query_media(&q_bfmi).expect_err("tampered .bproof must fail closed");
    assert!(matches!(err, CliMediaError::ProofFailed(_)));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lib_ingest_and_query_pcm_and_vq_tokens_roundtrip() {
    let dir = temp_test_dir("lib_pcm_vq");
    let tok = O200kTokenizer::new();

    // 1. Raw s16le PCM auto-detected from `.pcm` extension.
    let pcm_path = dir.join("siren.pcm");
    let pcm_pack = dir.join("siren.bpack");
    let pcm = make_pcm_s16le(1024, 16, 18_000);
    std::fs::write(&pcm_path, &pcm).unwrap();

    let ingest_json = exec_ingest_media_cli(
        &tok,
        &[
            pcm_path.display().to_string(),
            "--pack".to_string(),
            pcm_pack.display().to_string(),
            "--store-raw-bsrc".to_string(),
            "--json".to_string(),
        ],
    )
    .expect("exec ingest-media pcm");
    let parsed_ing = parse_json(&ingest_json).expect("valid ingest JSON");
    assert_eq!(
        parsed_ing.get("modality").and_then(|v| v.as_str()),
        Some("audio-pcm")
    );
    assert_eq!(
        parsed_ing.get("u24_arena").and_then(|v| v.as_bool()),
        Some(true)
    );

    let query_json = exec_query_media_cli(&[
        pcm_path.display().to_string(),
        "--pack".to_string(),
        pcm_pack.display().to_string(),
        "--mode".to_string(),
        "bfmi".to_string(),
        "--verify-proof".to_string(),
        "--json".to_string(),
    ])
    .expect("exec query-media pcm bfmi");
    let parsed_q = parse_json(&query_json).expect("valid query JSON");
    assert_eq!(parsed_q.get("hit_count").and_then(|v| v.as_u64()), Some(1));
    assert_eq!(
        parsed_q.get("proof_verified").and_then(|v| v.as_bool()),
        Some(true)
    );

    // 2. Comma + whitespace + bracketed VQ tokens (both raw codebook IDs and 0xA0_0000 hex).
    let vq_path = dir.join("codes.vq");
    let vq_pack = dir.join("codes.bpack");
    std::fs::write(&vq_path, "[101, 202, 303 404, 0xA001F9]").unwrap();

    let (det_mod, vq_toks) =
        encode_media_bytes(b"[101, 202, 303 404, 0xA001F9]", Some(&vq_path), MediaModality::Auto, None, None)
            .expect("encode VQ tokens");
    assert_eq!(det_mod, MediaModality::VqTokens);
    assert_eq!(vq_toks.first(), Some(&EXT_VQ_START));
    assert_eq!(vq_toks.last(), Some(&EXT_VQ_END));
    assert_eq!(vq_toks.len(), 7);
    assert!(vq_toks[1..6]
        .iter()
        .all(|&t| ModalityPlane::classify(t) == Some(ModalityPlane::ExternalVqSlots)));

    let vq_ing = exec_ingest_media_cli(
        &tok,
        &[
            vq_path.display().to_string(),
            "--pack".to_string(),
            vq_pack.display().to_string(),
            "--modality".to_string(),
            "vq-tokens".to_string(),
            "--caption".to_string(),
            "Chameleon visual codebook clip".to_string(),
            "--json".to_string(),
        ],
    )
    .expect("exec ingest-media vq");
    assert!(vq_ing.contains("\"modality\":\"vq-tokens\""));

    // Query with a contiguous sub-sequence of VQ tokens using BFMI.
    let vq_sub = dir.join("sub.vq");
    std::fs::write(&vq_sub, "202, 303, 404").unwrap();
    let vq_q = exec_query_media_cli(&[
        vq_sub.display().to_string(),
        "--pack".to_string(),
        vq_pack.display().to_string(),
        "--mode".to_string(),
        "bfmi".to_string(),
        "--json".to_string(),
    ])
    .expect("exec query-media vq subsequence");
    let parsed_vq = parse_json(&vq_q).expect("valid vq query JSON");
    assert_eq!(parsed_vq.get("hit_count").and_then(|v| v.as_u64()), Some(1));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_binary_e2e_ingest_query_wand_bfmi_bsrc_and_fail_closed_flags() {
    let bin = env!("CARGO_BIN_EXE_babelea");
    let dir = temp_test_dir("bin_e2e");

    // 1. Create RGB24 test image (16x16) and ingest via compiled `babelea` binary.
    let rgb_path = dir.join("scene.rgb");
    let pack_path = dir.join("scene.bpack");
    let rgb = make_rgb24_image(16, 16, 3);
    std::fs::write(&rgb_path, &rgb).unwrap();

    let ingest_out = Command::new(bin)
        .args([
            "ingest-media",
            rgb_path.to_str().unwrap(),
            "--pack",
            pack_path.to_str().unwrap(),
            "--caption",
            "Warehouse thermal scan",
            "--modality",
            "image-rgb",
            "--width",
            "16",
            "--height",
            "16",
            "--store-raw-bsrc",
            "--json",
        ])
        .output()
        .expect("run babelea ingest-media");
    assert!(
        ingest_out.status.success(),
        "ingest-media failed: stderr={}",
        String::from_utf8_lossy(&ingest_out.stderr)
    );
    let ingest_stdout = String::from_utf8(ingest_out.stdout).unwrap();
    let ingest_json = parse_json(ingest_stdout.trim()).expect("parse ingest-media JSON");
    assert_eq!(
        ingest_json.get("u24_arena").and_then(|v| v.as_bool()),
        Some(true)
    );
    let fact_id = ingest_json
        .get("fact_id")
        .and_then(|v| v.as_u64())
        .expect("fact_id in JSON");

    // Verify `.bsrc` raw media round-trip from disk.
    let bsrc_path = sidecar_bsrc_path(&pack_path);
    let bsrc = BsrcStore::open(&bsrc_path).expect("open written .bsrc");
    assert!(bsrc.is_binary_media());
    assert_eq!(bsrc.raw_bytes(), rgb.as_slice());

    // 2. Query via WAND + --verify-proof.
    let wand_out = Command::new(bin)
        .args([
            "query-media",
            rgb_path.to_str().unwrap(),
            "--pack",
            pack_path.to_str().unwrap(),
            "--width",
            "16",
            "--height",
            "16",
            "--top-k",
            "3",
            "--mode",
            "wand",
            "--verify-proof",
            "--json",
        ])
        .output()
        .expect("run babelea query-media wand");
    assert!(
        wand_out.status.success(),
        "query-media wand failed: stderr={}",
        String::from_utf8_lossy(&wand_out.stderr)
    );
    let wand_stdout = String::from_utf8(wand_out.stdout).unwrap();
    let wand_json = parse_json(wand_stdout.trim()).expect("parse wand JSON");
    assert_eq!(wand_json.get("mode").and_then(|v| v.as_str()), Some("wand"));
    assert_eq!(wand_json.get("hit_count").and_then(|v| v.as_u64()), Some(1));
    assert_eq!(
        wand_json.get("proof_verified").and_then(|v| v.as_bool()),
        Some(true)
    );
    let first_hit_id = wand_json
        .get("hits")
        .and_then(|v| v.as_arr())
        .and_then(|a| a.first())
        .and_then(|h| h.get("fact_id"))
        .and_then(|v| v.as_u64());
    assert_eq!(first_hit_id, Some(fact_id));

    // 3. Query via BFMI + --verify-proof (human-readable output).
    let bfmi_out = Command::new(bin)
        .args([
            "query-media",
            rgb_path.to_str().unwrap(),
            "--pack",
            pack_path.to_str().unwrap(),
            "--width",
            "16",
            "--height",
            "16",
            "--mode",
            "bfmi",
            "--verify-proof",
        ])
        .output()
        .expect("run babelea query-media bfmi");
    assert!(
        bfmi_out.status.success(),
        "query-media bfmi failed: stderr={}",
        String::from_utf8_lossy(&bfmi_out.stderr)
    );
    let bfmi_stdout = String::from_utf8(bfmi_out.stdout).unwrap();
    assert!(bfmi_stdout.contains("mode=bfmi"));
    assert!(bfmi_stdout.contains("hits=1"));
    assert!(bfmi_stdout.contains("proof_verified: true"));

    // 4. Tamper with `.bsrc` payload -> `--verify-proof` must fail closed with exit code 1.
    let mut bad_bsrc = std::fs::read(&bsrc_path).unwrap();
    let idx = bad_bsrc.len() - 1;
    bad_bsrc[idx] ^= 0x01;
    std::fs::write(&bsrc_path, &bad_bsrc).unwrap();

    let tamper_out = Command::new(bin)
        .args([
            "query-media",
            rgb_path.to_str().unwrap(),
            "--pack",
            pack_path.to_str().unwrap(),
            "--width",
            "16",
            "--height",
            "16",
            "--verify-proof",
        ])
        .output()
        .expect("run tampered query-media");
    assert_eq!(
        tamper_out.status.code(),
        Some(1),
        "tampered .bsrc must fail closed with exit code 1"
    );

    // 5. Invalid CLI flags fail closed with exit code 2.
    let invalid_cases: &[&[&str]] = &[
        &["ingest-media"],
        &["ingest-media", rgb_path.to_str().unwrap()], // missing --pack
        &[
            "ingest-media",
            rgb_path.to_str().unwrap(),
            "--pack",
            pack_path.to_str().unwrap(),
            "--bogus-flag",
        ],
        &[
            "ingest-media",
            rgb_path.to_str().unwrap(),
            "--pack",
            pack_path.to_str().unwrap(),
            "--modality",
            "video-mp4",
        ],
        &[
            "query-media",
            rgb_path.to_str().unwrap(),
            "--pack",
            pack_path.to_str().unwrap(),
            "--mode",
            "invalid-mode",
        ],
        &[
            "query-media",
            rgb_path.to_str().unwrap(),
            "--pack",
            pack_path.to_str().unwrap(),
            "--top-k",
            "0",
        ],
    ];
    for case in invalid_cases {
        let out = Command::new(bin).args(*case).output().expect("run invalid CLI");
        assert_eq!(
            out.status.code(),
            Some(2),
            "expected fail-closed exit code 2 for args {case:?}, got {:?}",
            out.status.code()
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn arg_parsers_fail_closed_on_malformed_flags() {
    assert!(matches!(
        parse_ingest_media_args(&[]),
        Err(CliMediaError::Usage(_))
    ));
    assert!(matches!(
        parse_ingest_media_args(&["--pack".to_string(), "out.bpack".to_string()]),
        Err(CliMediaError::Usage(_))
    ));
    assert!(matches!(
        parse_ingest_media_args(&[
            "in.rgb".to_string(),
            "--pack".to_string(),
            "out.bpack".to_string(),
            "--width".to_string(),
            "0".to_string(),
        ]),
        Err(CliMediaError::Usage(_))
    ));
    assert!(matches!(
        parse_query_media_args(&[
            "q.rgb".to_string(),
            "--pack".to_string(),
            "in.bpack".to_string(),
            "--mode".to_string(),
            "unknown".to_string(),
        ]),
        Err(CliMediaError::Usage(_))
    ));
}

/// Build a valid RIFF/WAVE container with configurable format, channels, sample rate, and bit depth.
fn build_wav(
    audio_format: u16,
    num_channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    data: &[u8],
) -> Vec<u8> {
    let block_align = num_channels * (bits_per_sample / 8);
    let byte_rate = sample_rate * (block_align as u32);
    let riff_size = 4u32 + (8 + 16) + (8 + data.len() as u32);
    let mut buf = Vec::with_capacity(12 + 24 + 8 + data.len());
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    // fmt  chunk
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&audio_format.to_le_bytes());
    buf.extend_from_slice(&num_channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());
    // data chunk
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
    buf.extend_from_slice(data);
    buf
}

#[test]
fn regression_140_1_rejects_input_overwrite_and_output_collisions() {
    let dir = temp_test_dir("reg_140_1");
    let tok = O200kTokenizer::new();
    let rgb = make_rgb24_image(8, 8, 11);

    // 1. Direct input == pack_path collision.
    let img_path = dir.join("input.rgb");
    std::fs::write(&img_path, &rgb).unwrap();
    let args_same = IngestMediaArgs {
        input_path: img_path.clone(),
        pack_path: img_path.clone(),
        caption: None,
        modality: MediaModality::ImageRgb,
        width: Some(8),
        height: Some(8),
        store_raw_bsrc: false,
        as_json: false,
    };
    let err = run_ingest_media(&tok, &args_same).expect_err("must reject overwriting input");
    assert!(matches!(err, CliMediaError::InvalidInput(_)));
    assert_eq!(std::fs::read(&img_path).unwrap(), rgb, "input bytes must remain intact");

    // 2. Sidecar .bsrc collides with input file (input is `clip.bsrc`, pack is `clip.bpack`).
    let bsrc_named_input = dir.join("clip.bsrc");
    std::fs::write(&bsrc_named_input, &rgb).unwrap();
    let args_bsrc_collide = IngestMediaArgs {
        input_path: bsrc_named_input.clone(),
        pack_path: dir.join("clip.bpack"),
        caption: None,
        modality: MediaModality::ImageRgb,
        width: Some(8),
        height: Some(8),
        store_raw_bsrc: true,
        as_json: false,
    };
    let err = run_ingest_media(&tok, &args_bsrc_collide)
        .expect_err("must reject .bsrc sidecar overwriting input");
    assert!(matches!(err, CliMediaError::InvalidInput(_)));
    assert_eq!(std::fs::read(&bsrc_named_input).unwrap(), rgb);

    // 3. Output-to-output collision: --pack ends in `.bsrc` with --store-raw-bsrc.
    let args_out_collide = IngestMediaArgs {
        input_path: img_path.clone(),
        pack_path: dir.join("out.bsrc"),
        caption: None,
        modality: MediaModality::ImageRgb,
        width: Some(8),
        height: Some(8),
        store_raw_bsrc: true,
        as_json: false,
    };
    let err = run_ingest_media(&tok, &args_out_collide)
        .expect_err("must reject .bpack colliding with .bsrc sidecar");
    assert!(matches!(err, CliMediaError::InvalidInput(_)));

    // 4. Symlink to input file must also be caught.
    #[cfg(unix)]
    {
        let link_path = dir.join("link_to_input.bpack");
        std::os::unix::fs::symlink(&img_path, &link_path).unwrap();
        let args_symlink = IngestMediaArgs {
            input_path: img_path.clone(),
            pack_path: link_path,
            caption: None,
            modality: MediaModality::ImageRgb,
            width: Some(8),
            height: Some(8),
            store_raw_bsrc: false,
            as_json: false,
        };
        let err = run_ingest_media(&tok, &args_symlink)
            .expect_err("must reject overwriting input via symlink");
        assert!(matches!(err, CliMediaError::InvalidInput(_)));
        assert_eq!(std::fs::read(&img_path).unwrap(), rgb);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn regression_140_2_wav_fmt_24bit_8bit_f32_and_strict_validation() {
    // Reference mono i16 waveform (512 samples).
    let raw_s16 = make_pcm_s16le(512, 16, 16_384);
    let (_, ref_tokens) =
        encode_media_bytes(&raw_s16, None, MediaModality::AudioPcm, None, None)
            .expect("encode raw s16le");

    // 1. 24-bit mono WAV encoding the exact same i16 samples shifted left by 8.
    let mut data_24 = Vec::with_capacity(512 * 3);
    for ch in raw_s16.chunks_exact(2) {
        data_24.push(0u8); // LSB
        data_24.push(ch[0]);
        data_24.push(ch[1]);
    }
    let wav_24 = build_wav(1, 1, 16_000, 24, &data_24);
    let (m24, toks_24) = encode_media_bytes(&wav_24, None, MediaModality::Auto, None, None)
        .expect("decode 24-bit WAV");
    assert_eq!(m24, MediaModality::AudioPcm);
    assert_eq!(toks_24, ref_tokens, "24-bit WAV must decode identically to s16le");

    // 2. 8-bit unsigned PCM WAV (samples 192 -> +16384, 64 -> -16384).
    let mut data_8 = Vec::with_capacity(512);
    for ch in raw_s16.chunks_exact(2) {
        let s = i16::from_le_bytes([ch[0], ch[1]]);
        let u = ((s >> 8) + 128) as u8;
        data_8.push(u);
    }
    let wav_8 = build_wav(1, 1, 16_000, 8, &data_8);
    let (_, toks_8) = encode_media_bytes(&wav_8, None, MediaModality::AudioPcm, None, None)
        .expect("decode 8-bit WAV");
    assert_eq!(toks_8, ref_tokens, "8-bit WAV must decode identically to s16le");

    // 3. 32-bit IEEE float stereo WAV (identical L/R channels -> same mono downmix).
    let mut data_f32_stereo = Vec::with_capacity(512 * 8);
    for ch in raw_s16.chunks_exact(2) {
        let s = i16::from_le_bytes([ch[0], ch[1]]);
        let f = (s as f32) / 32767.0;
        data_f32_stereo.extend_from_slice(&f.to_le_bytes());
        data_f32_stereo.extend_from_slice(&f.to_le_bytes());
    }
    let wav_f32 = build_wav(3, 2, 16_000, 32, &data_f32_stereo);
    let (_, toks_f32) = encode_media_bytes(&wav_f32, None, MediaModality::AudioPcm, None, None)
        .expect("decode 32-bit float stereo WAV");
    assert_eq!(toks_f32, ref_tokens, "32-bit float stereo WAV must downmix to identical tokens");

    // 4. Truncated WAV (declared data chunk length exceeds remaining bytes) must fail.
    let mut trunc_wav = wav_24.clone();
    trunc_wav.truncate(trunc_wav.len() - 9);
    let err = encode_media_bytes(&trunc_wav, None, MediaModality::AudioPcm, None, None)
        .expect_err("truncated WAV data chunk must be rejected");
    assert!(matches!(err, CliMediaError::InvalidInput(_)));

    // 5. Unsupported WAV format (audio_format = 6 ALAW) must fail.
    let bad_fmt_wav = build_wav(6, 1, 8_000, 8, &[0x55; 64]);
    let err = encode_media_bytes(&bad_fmt_wav, None, MediaModality::AudioPcm, None, None)
        .expect_err("unsupported WAV format must be rejected");
    assert!(matches!(err, CliMediaError::InvalidInput(_)));
}

#[test]
fn regression_140_3_bfmi_sliced_audio_clip_matches() {
    let dir = temp_test_dir("reg_140_3");
    let tok = O200kTokenizer::new();

    // Ingest 256 silence samples + 256 constant-amplitude samples (512 total).
    let mut full_pcm = Vec::with_capacity(512 * 2);
    for _ in 0..256 {
        full_pcm.extend_from_slice(&0i16.to_le_bytes());
    }
    let mut clip_pcm = Vec::with_capacity(256 * 2);
    for _ in 0..256 {
        let s = 16_000i16.to_le_bytes();
        full_pcm.extend_from_slice(&s);
        clip_pcm.extend_from_slice(&s);
    }

    let full_path = dir.join("full.pcm");
    let clip_path = dir.join("clip.pcm");
    let pack_path = dir.join("audio.bpack");
    std::fs::write(&full_path, &full_pcm).unwrap();
    std::fs::write(&clip_path, &clip_pcm).unwrap();

    let ingest_report = run_ingest_media(
        &tok,
        &IngestMediaArgs {
            input_path: full_path,
            pack_path: pack_path.clone(),
            caption: None,
            modality: MediaModality::AudioPcm,
            width: None,
            height: None,
            store_raw_bsrc: true,
            as_json: false,
        },
    )
    .expect("ingest silence+constant PCM");

    // Query the second 256 samples with `--mode bfmi` and assert it finds the hit.
    let q_report = run_query_media(&QueryMediaArgs {
        query_path: clip_path,
        pack_path: pack_path.clone(),
        modality: MediaModality::AudioPcm,
        width: None,
        height: None,
        top_k: 5,
        mode: QueryMediaMode::Bfmi,
        verify_proof: true,
        as_json: false,
    })
    .expect("query sliced 256-sample clip in bfmi mode");

    assert_eq!(q_report.hits.len(), 1, "sliced audio clip must match in BFMI mode");
    assert_eq!(q_report.hits[0].fact_id, ingest_report.fact_id);

    // Unrelated high-ZCR waveform must NOT falsely match.
    let unrelated_path = dir.join("unrelated.pcm");
    std::fs::write(&unrelated_path, make_pcm_s16le(256, 2, 16_000)).unwrap();
    let unrelated_res = run_query_media(&QueryMediaArgs {
        query_path: unrelated_path,
        pack_path,
        modality: MediaModality::AudioPcm,
        width: None,
        height: None,
        top_k: 5,
        mode: QueryMediaMode::Bfmi,
        verify_proof: false,
        as_json: false,
    })
    .expect("query unrelated clip");
    assert!(unrelated_res.hits.is_empty(), "unrelated audio clip must not falsely match");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn regression_140_4_atomic_bproof_write_leaves_no_temp_files() {
    let dir = temp_test_dir("reg_140_4");
    let tok = O200kTokenizer::new();
    let img_path = dir.join("a.rgb");
    let pack_path = dir.join("a.bpack");
    std::fs::write(&img_path, make_rgb24_image(8, 8, 5)).unwrap();

    let report = run_ingest_media(
        &tok,
        &IngestMediaArgs {
            input_path: img_path,
            pack_path: pack_path.clone(),
            caption: None,
            modality: MediaModality::ImageRgb,
            width: Some(8),
            height: Some(8),
            store_raw_bsrc: true,
            as_json: false,
        },
    )
    .expect("ingest with atomic .bproof write");
    assert!(report.bproof_path.is_some());
    assert!(sidecar_bproof_path(&pack_path).is_file());

    // Ensure no `.tmp` staging artifacts remain in the directory.
    let entries: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        entries.iter().all(|name| !name.contains(".tmp")),
        "atomic write must not leave temp files behind: {entries:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn regression_140_5_rgb24_rejects_oversized_payload_when_dims_given() {
    let mut oversized = make_rgb24_image(8, 8, 2);
    oversized.extend_from_slice(&[1, 2, 3]); // 1 extra pixel (3 bytes)
    let err = encode_media_bytes(
        &oversized,
        None,
        MediaModality::ImageRgb,
        Some(8),
        Some(8),
    )
    .expect_err("oversized RGB24 payload must be rejected instead of silently truncated");
    assert!(matches!(err, CliMediaError::InvalidInput(_)));
}

#[test]
fn regression_140_6_caption_flag_value_rejection_and_equals_syntax() {
    // `--caption --store-raw-bsrc` must fail with Usage (exit code 2), not consume the flag.
    let err = parse_ingest_media_args(&[
        "in.rgb".to_string(),
        "--pack".to_string(),
        "out.bpack".to_string(),
        "--caption".to_string(),
        "--store-raw-bsrc".to_string(),
    ])
    .expect_err("flag-like value after --caption must be rejected");
    assert!(matches!(err, CliMediaError::Usage(_)));
    assert_eq!(err.exit_code(), 2);

    // `--caption=...` must accept arbitrary strings including ones starting with `-`.
    let parsed = parse_ingest_media_args(&[
        "in.rgb".to_string(),
        "--pack".to_string(),
        "out.bpack".to_string(),
        "--caption=--store-raw-bsrc".to_string(),
        "--store-raw-bsrc".to_string(),
    ])
    .expect("--caption=... must accept dash-prefixed caption");
    assert_eq!(parsed.caption.as_deref(), Some("--store-raw-bsrc"));
    assert!(parsed.store_raw_bsrc);

    // Verify CLI binary exits with code 2 on `--caption --store-raw-bsrc`.
    let bin = env!("CARGO_BIN_EXE_babelea");
    let out = Command::new(bin)
        .args([
            "ingest-media",
            "in.rgb",
            "--pack",
            "out.bpack",
            "--caption",
            "--store-raw-bsrc",
        ])
        .output()
        .expect("run babelea ingest-media");
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn regression_140_7_sec_verify_proof_fails_closed_when_fact_lacks_span() {
    use babelea::serve::bproof::{
        BproofCertificate, BproofIssueParams, BproofSpanInput, BsrcMerkleTree,
        TRUST_TIER_L2_VERIFIED,
    };

    let dir = temp_test_dir("reg_140_7_sec");
    let tok = O200kTokenizer::new();
    let img_path = dir.join("nospan.rgb");
    let pack_path = dir.join("nospan.bpack");
    let rgb = make_rgb24_image(8, 8, 9);
    std::fs::write(&img_path, &rgb).unwrap();

    // 1. Ingest WITHOUT `--store-raw-bsrc` -> fact in `.bpack` has no provenance span (`fact_span == None`).
    let ingest_report = run_ingest_media(
        &tok,
        &IngestMediaArgs {
            input_path: img_path.clone(),
            pack_path: pack_path.clone(),
            caption: None,
            modality: MediaModality::ImageRgb,
            width: Some(8),
            height: Some(8),
            store_raw_bsrc: false,
            as_json: false,
        },
    )
    .expect("ingest without bsrc");

    // 2. Plant a cryptographically self-consistent `.bsrc` + `.bproof` for the same `fact_id`
    //    with arbitrary forged bytes alongside the span-less `.bpack`.
    let forged_bytes = b"FORGED_UNBOUND_MEDIA_BYTES_PAYLOAD";
    let bsrc_path = sidecar_bsrc_path(&pack_path);
    BsrcStore::write_media(&bsrc_path, forged_bytes).expect("write forged .bsrc");
    let tree = BsrcMerkleTree::build(forged_bytes);
    let cert = BproofCertificate::issue(
        &tree,
        BproofIssueParams {
            manifest_gen: 0,
            as_of_day: 0,
            modality: 1,
            min_trust_tier: TRUST_TIER_L2_VERIFIED,
            ..BproofIssueParams::default()
        },
        &[BproofSpanInput {
            fact_id: ingest_report.fact_id,
            byte_start: 0,
            byte_len: forged_bytes.len(),
            trust_tier: TRUST_TIER_L2_VERIFIED,
        }],
    )
    .expect("issue forged .bproof");
    std::fs::write(sidecar_bproof_path(&pack_path), cert.to_bytes()).unwrap();

    // 3. `query-media --verify-proof` MUST fail closed with ProofFailed instead of skipping span binding!
    let err = run_query_media(&QueryMediaArgs {
        query_path: img_path,
        pack_path,
        modality: MediaModality::ImageRgb,
        width: Some(8),
        height: Some(8),
        top_k: 5,
        mode: QueryMediaMode::Wand,
        verify_proof: true,
        as_json: false,
    })
    .expect_err("verify-proof must fail closed when fact lacks provenance span in .bpack");
    assert!(matches!(err, CliMediaError::ProofFailed(_)));

    let _ = std::fs::remove_dir_all(&dir);
}

/// Build a RIFF/WAVE container with `WAVE_FORMAT_EXTENSIBLE` (`0xFFFE`) `fmt ` chunk (40 bytes).
fn build_wav_extensible(
    num_channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    cb_size: u16,
    valid_bits_per_sample: u16,
    subformat: [u8; 16],
    data: &[u8],
) -> Vec<u8> {
    let block_align = num_channels * (bits_per_sample / 8);
    let byte_rate = sample_rate * (block_align as u32);
    let fmt_len = 40u32;
    let riff_size = 4u32 + (8 + fmt_len) + (8 + data.len() as u32);
    let mut buf = Vec::with_capacity(12 + 48 + 8 + data.len());
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    // fmt  chunk (WAVEFORMATEXTENSIBLE)
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&fmt_len.to_le_bytes());
    buf.extend_from_slice(&0xFFFEu16.to_le_bytes());
    buf.extend_from_slice(&num_channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());
    buf.extend_from_slice(&cb_size.to_le_bytes());
    buf.extend_from_slice(&valid_bits_per_sample.to_le_bytes());
    buf.extend_from_slice(&0x0000_0004u32.to_le_bytes());
    buf.extend_from_slice(&subformat);
    // data chunk
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
    buf.extend_from_slice(data);
    buf
}

#[test]
fn regression_140_r2_1_wav_format_extensible_pcm_float_and_reject_invalid_guid() {
    const SUBTYPE_PCM: [u8; 16] = [
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
        0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];
    const SUBTYPE_IEEE_FLOAT: [u8; 16] = [
        0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
        0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];

    let raw_s16 = make_pcm_s16le(512, 16, 16_384);
    let (_, ref_tokens) =
        encode_media_bytes(&raw_s16, None, MediaModality::AudioPcm, None, None)
            .expect("encode raw s16le");

    // 1. Valid 24-bit WAVE_FORMAT_EXTENSIBLE PCM WAV must be accepted and match s16le tokens.
    let mut data_24 = Vec::with_capacity(512 * 3);
    for ch in raw_s16.chunks_exact(2) {
        data_24.push(0u8);
        data_24.push(ch[0]);
        data_24.push(ch[1]);
    }
    let wav_ext_24 = build_wav_extensible(1, 16_000, 24, 22, 24, SUBTYPE_PCM, &data_24);
    let (m_ext, toks_ext_24) =
        encode_media_bytes(&wav_ext_24, None, MediaModality::Auto, None, None)
            .expect("decode valid 24-bit WAVE_FORMAT_EXTENSIBLE PCM WAV");
    assert_eq!(m_ext, MediaModality::AudioPcm);
    assert_eq!(
        toks_ext_24, ref_tokens,
        "24-bit WAVE_FORMAT_EXTENSIBLE PCM WAV must decode identically to s16le"
    );

    // 2. Valid 32-bit WAVE_FORMAT_EXTENSIBLE IEEE Float WAV must also be accepted.
    let mut data_f32 = Vec::with_capacity(512 * 4);
    for ch in raw_s16.chunks_exact(2) {
        let s = i16::from_le_bytes([ch[0], ch[1]]);
        let f = (s as f32) / 32767.0;
        data_f32.extend_from_slice(&f.to_le_bytes());
    }
    let wav_ext_f32 =
        build_wav_extensible(1, 16_000, 32, 22, 32, SUBTYPE_IEEE_FLOAT, &data_f32);
    let (_, toks_ext_f32) =
        encode_media_bytes(&wav_ext_f32, None, MediaModality::AudioPcm, None, None)
            .expect("decode valid 32-bit WAVE_FORMAT_EXTENSIBLE IEEE Float WAV");
    assert_eq!(toks_ext_f32, ref_tokens);

    // 3. Invalid SubFormat GUID must be rejected fail-closed.
    let bad_guid = [0x99u8; 16];
    let wav_bad_guid = build_wav_extensible(1, 16_000, 24, 22, 24, bad_guid, &data_24);
    let err = encode_media_bytes(&wav_bad_guid, None, MediaModality::AudioPcm, None, None)
        .expect_err("invalid WAVE_FORMAT_EXTENSIBLE SubFormat GUID must be rejected");
    assert!(matches!(err, CliMediaError::InvalidInput(_)));

    // 4. Invalid cbSize (< 22) and invalid valid_bits_per_sample (0 or > bits_per_sample) must fail.
    let wav_bad_cb = build_wav_extensible(1, 16_000, 24, 10, 24, SUBTYPE_PCM, &data_24);
    assert!(matches!(
        encode_media_bytes(&wav_bad_cb, None, MediaModality::AudioPcm, None, None),
        Err(CliMediaError::InvalidInput(_))
    ));
    let wav_zero_vbits = build_wav_extensible(1, 16_000, 24, 22, 0, SUBTYPE_PCM, &data_24);
    assert!(matches!(
        encode_media_bytes(&wav_zero_vbits, None, MediaModality::AudioPcm, None, None),
        Err(CliMediaError::InvalidInput(_))
    ));
    let wav_over_vbits = build_wav_extensible(1, 16_000, 24, 22, 32, SUBTYPE_PCM, &data_24);
    assert!(matches!(
        encode_media_bytes(&wav_over_vbits, None, MediaModality::AudioPcm, None, None),
        Err(CliMediaError::InvalidInput(_))
    ));

    // 5. Truncated extensible fmt chunk (only 16-byte header with format 0xFFFE) must fail.
    let wav_trunc_ext = build_wav(0xFFFE, 1, 16_000, 24, &data_24);
    assert!(matches!(
        encode_media_bytes(&wav_trunc_ext, None, MediaModality::AudioPcm, None, None),
        Err(CliMediaError::InvalidInput(_))
    ));
}

#[test]
fn regression_140_r2_2_bfmi_audio_frame0_exact_onset_vs_interior_slice() {
    use babelea::tokenizer::acoustic_rvq::decode_acoustic_fingerprint;

    let dir = temp_test_dir("reg_140_r2_2");
    let tok = O200kTokenizer::new();

    // Construct two 256-sample frames with identical (log_energy_q, zcr_q, band_tilt_q)
    // and opposite onset_q: rising (silence -> loud) vs falling (loud -> silence).
    let mut rising_pcm = Vec::with_capacity(256 * 2);
    for _ in 0..128 {
        rising_pcm.extend_from_slice(&0i16.to_le_bytes());
    }
    for _ in 0..128 {
        rising_pcm.extend_from_slice(&16_000i16.to_le_bytes());
    }

    let mut falling_pcm = Vec::with_capacity(256 * 2);
    for _ in 0..128 {
        falling_pcm.extend_from_slice(&16_000i16.to_le_bytes());
    }
    for _ in 0..128 {
        falling_pcm.extend_from_slice(&0i16.to_le_bytes());
    }

    // Confirm the two frames share energy/ZCR/tilt and differ only in onset_q.
    let (_, rising_toks) =
        encode_media_bytes(&rising_pcm, None, MediaModality::AudioPcm, None, None).unwrap();
    let (_, falling_toks) =
        encode_media_bytes(&falling_pcm, None, MediaModality::AudioPcm, None, None).unwrap();
    let fp_rise = decode_acoustic_fingerprint(rising_toks[1]).expect("rising frame 0");
    let fp_fall = decode_acoustic_fingerprint(falling_toks[1]).expect("falling frame 0");
    assert_eq!(fp_rise.log_energy_q, fp_fall.log_energy_q);
    assert_eq!(fp_rise.zcr_q, fp_fall.zcr_q);
    assert_eq!(fp_rise.band_tilt_q, fp_fall.band_tilt_q);
    assert_ne!(fp_rise.onset_q, fp_fall.onset_q);

    // 1. Ingest the rising-onset frame (at stream frame 0 right after AUDIO_START).
    let rising_path = dir.join("rising.pcm");
    let falling_path = dir.join("falling.pcm");
    let frame0_pack = dir.join("frame0.bpack");
    std::fs::write(&rising_path, &rising_pcm).unwrap();
    std::fs::write(&falling_path, &falling_pcm).unwrap();

    let ingest_rise = run_ingest_media(
        &tok,
        &IngestMediaArgs {
            input_path: rising_path.clone(),
            pack_path: frame0_pack.clone(),
            caption: None,
            modality: MediaModality::AudioPcm,
            width: None,
            height: None,
            store_raw_bsrc: true,
            as_json: false,
        },
    )
    .expect("ingest rising frame 0");

    // Exact match with rising onset at frame 0 must succeed.
    let rise_q = run_query_media(&QueryMediaArgs {
        query_path: rising_path,
        pack_path: frame0_pack.clone(),
        modality: MediaModality::AudioPcm,
        width: None,
        height: None,
        top_k: 5,
        mode: QueryMediaMode::Bfmi,
        verify_proof: true,
        as_json: false,
    })
    .expect("query rising at frame 0");
    assert_eq!(rise_q.hits.len(), 1);
    assert_eq!(rise_q.hits[0].fact_id, ingest_rise.fact_id);

    // Opposite (falling) onset at frame 0 MUST NOT falsely match via onset wildcarding.
    let fall_q = run_query_media(&QueryMediaArgs {
        query_path: falling_path.clone(),
        pack_path: frame0_pack,
        modality: MediaModality::AudioPcm,
        width: None,
        height: None,
        top_k: 5,
        mode: QueryMediaMode::Bfmi,
        verify_proof: false,
        as_json: false,
    })
    .expect("query falling against rising frame 0");
    assert!(
        fall_q.hits.is_empty(),
        "BFMI onset wildcarding must NOT falsely match opposite onset at stream frame 0"
    );

    // 2. Sliced interior clip (preceded by an audio frame in the indexed stream) MUST still match.
    let mut long_pcm = Vec::with_capacity(512 * 2);
    for _ in 0..256 {
        long_pcm.extend_from_slice(&0i16.to_le_bytes());
    }
    long_pcm.extend_from_slice(&falling_pcm);
    let long_path = dir.join("long.pcm");
    let long_pack = dir.join("long.bpack");
    std::fs::write(&long_path, &long_pcm).unwrap();

    let ingest_long = run_ingest_media(
        &tok,
        &IngestMediaArgs {
            input_path: long_path,
            pack_path: long_pack.clone(),
            caption: None,
            modality: MediaModality::AudioPcm,
            width: None,
            height: None,
            store_raw_bsrc: true,
            as_json: false,
        },
    )
    .expect("ingest longer audio stream");

    let interior_q = run_query_media(&QueryMediaArgs {
        query_path: falling_path,
        pack_path: long_pack,
        modality: MediaModality::AudioPcm,
        width: None,
        height: None,
        top_k: 5,
        mode: QueryMediaMode::Bfmi,
        verify_proof: true,
        as_json: false,
    })
    .expect("query sliced interior falling clip");
    assert_eq!(
        interior_q.hits.len(),
        1,
        "sliced interior audio clip must still match in BFMI mode"
    );
    assert_eq!(interior_q.hits[0].fact_id, ingest_long.fact_id);

    let _ = std::fs::remove_dir_all(&dir);
}
