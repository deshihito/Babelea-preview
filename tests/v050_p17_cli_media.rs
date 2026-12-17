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
