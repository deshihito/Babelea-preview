//! Phase 17 (Epic #127, Sub-issue #130): Integration & security tests for the decoupled
//! `ffmpeg` / external encoder local process pipe bridge (`babelea::ingest::ffmpeg_bridge`).
//!
//! All tests run deterministically WITHOUT requiring `ffmpeg` installed.

use babelea::ingest::biba_manifest::TrustTier;
use babelea::ingest::ffmpeg_bridge::{
    read_raw_pcm_s16le_from_reader, read_raw_rgb24_frames_from_reader, FfmpegBridge,
    FfmpegBridgeError, MediaPipeConfig, MediaStreamKind, TrustLevel,
};
use babelea::tokenizer::acoustic_rvq::{
    encode_pcm_stream, AUDIO_FINGERPRINT_BASE, AUDIO_FINGERPRINT_END,
};
use babelea::tokenizer::multimodal::{
    encode_rgb_image_patches, ModalityPlane, AUDIO_END, AUDIO_START, IMG_END, IMG_ROW, IMG_START,
    VISUAL_PATCH_BASE, VISUAL_PATCH_END,
};
use std::io::{self, Cursor, Read};
use std::path::{Path, PathBuf};

/// Mock pipe reader that yields at most `chunk_size` bytes per `read()` call to simulate
/// fragmented OS pipe delivery and verify short-read handling.
struct ChunkedPipeReader {
    data: Vec<u8>,
    pos: usize,
    chunk_size: usize,
}

impl ChunkedPipeReader {
    fn new(data: Vec<u8>, chunk_size: usize) -> Self {
        Self {
            data,
            pos: 0,
            chunk_size: chunk_size.max(1),
        }
    }
}

impl Read for ChunkedPipeReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.data.len() {
            return Ok(0);
        }
        let n = buf
            .len()
            .min(self.chunk_size)
            .min(self.data.len() - self.pos);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

fn make_rgb24_frame(width: usize, height: usize, seed: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let r = seed.wrapping_add((x as u8).wrapping_mul(11));
            let g = seed.wrapping_add((y as u8).wrapping_mul(17));
            let b = seed.wrapping_add(((x + y) as u8).wrapping_mul(7));
            out.extend_from_slice(&[r, g, b]);
        }
    }
    out
}

fn make_pcm_s16le_bytes(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

fn unique_temp_dir(label: &str) -> PathBuf {
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("babelea_p17_ffmpeg_{label}_{pid}_{nanos}"));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn test_rgb24_streaming_emits_exact_phase16_visual_tokens_and_l0_quarantine() {
    let cfg = MediaPipeConfig {
        max_frames: 4,
        max_bytes: 16 * 16 * 3 * 4,
        frame_width: 16,
        frame_height: 16,
        ..MediaPipeConfig::default()
    };

    let f0 = make_rgb24_frame(16, 16, 10);
    let f1 = make_rgb24_frame(16, 16, 120);
    let mut raw_stream = Vec::new();
    raw_stream.extend_from_slice(&f0);
    raw_stream.extend_from_slice(&f1);

    // Feed through a fragmented 13-byte chunked pipe to exercise short-read reassembly.
    let mut pipe = ChunkedPipeReader::new(raw_stream.clone(), 13);
    let batch = read_raw_rgb24_frames_from_reader(&mut pipe, &cfg).expect("read rgb24 frames");

    assert_eq!(batch.frames_processed, 2);
    assert_eq!(batch.bytes_read, raw_stream.len());
    assert_eq!(batch.modality, MediaStreamKind::VideoRgb24);
    assert_eq!(batch.trust_level, TrustLevel::Quarantined);
    assert_eq!(batch.trust_level.biba_level(), 0);
    assert_eq!(batch.biba_tier, TrustTier::L0Staging);
    assert!(batch.is_l0_quarantined());

    // Verify bit-exact parity with Phase 16 encode_rgb_image_patches.
    let mut expected_tokens = encode_rgb_image_patches(&f0, 16, 16);
    expected_tokens.extend_from_slice(&encode_rgb_image_patches(&f1, 16, 16));
    assert_eq!(batch.tokens, expected_tokens);

    // Verify all emitted tokens lie strictly in Phase 16 visual patch or framing planes.
    for &tok in &batch.tokens {
        let is_patch = (VISUAL_PATCH_BASE..=VISUAL_PATCH_END).contains(&tok);
        let is_frame = matches!(tok, IMG_START | IMG_ROW | IMG_END);
        assert!(
            is_patch || is_frame,
            "unexpected token 0x{tok:06X} outside visual/framing planes"
        );
    }

    // Determinism check: identical Cursor input produces identical tokens and content hash.
    let mut cursor = Cursor::new(raw_stream);
    let batch2 = read_raw_rgb24_frames_from_reader(&mut cursor, &cfg).expect("repeat read");
    assert_eq!(batch, batch2);
}

#[test]
fn test_pcm_s16le_streaming_emits_exact_phase16_acoustic_tokens_and_l0_quarantine() {
    let cfg = MediaPipeConfig {
        max_frames: 8,
        max_bytes: 4096,
        sample_rate: 16_000,
        pcm_frame_samples: 64,
        ..MediaPipeConfig::default()
    };

    // 150 samples = 2 full frames of 64 + 1 trailing partial frame of 22 samples.
    let samples: Vec<i16> = (0..150)
        .map(|i| {
            if i % 4 < 2 {
                (i as i16).saturating_mul(180)
            } else {
                -(i as i16).saturating_mul(180)
            }
        })
        .collect();
    let raw_bytes = make_pcm_s16le_bytes(&samples);

    let mut pipe = ChunkedPipeReader::new(raw_bytes.clone(), 19);
    let batch = read_raw_pcm_s16le_from_reader(&mut pipe, &cfg).expect("read pcm s16le");

    assert_eq!(batch.frames_processed, 3);
    assert_eq!(batch.bytes_read, raw_bytes.len());
    assert_eq!(batch.modality, MediaStreamKind::AudioPcmS16Le);
    assert_eq!(batch.trust_level, TrustLevel::Quarantined);
    assert_eq!(batch.biba_tier, TrustTier::L0Staging);
    assert!(batch.is_l0_quarantined());

    // Exact parity with Phase 16 encode_pcm_stream(samples, 64, 64).
    let expected = encode_pcm_stream(&samples, 64, 64);
    assert_eq!(batch.tokens, expected);
    assert_eq!(batch.tokens.first(), Some(&AUDIO_START));
    assert_eq!(batch.tokens.last(), Some(&AUDIO_END));
    for &tok in &batch.tokens[1..batch.tokens.len() - 1] {
        assert!((AUDIO_FINGERPRINT_BASE..=AUDIO_FINGERPRINT_END).contains(&tok));
        assert_eq!(ModalityPlane::classify(tok), Some(ModalityPlane::AudioRvq));
    }
}

#[test]
fn test_fail_closed_byte_and_frame_caps_for_rgb24() {
    let f0 = make_rgb24_frame(8, 8, 1); // 192 bytes
    let f1 = make_rgb24_frame(8, 8, 2); // 192 bytes
    let f2 = make_rgb24_frame(8, 8, 3); // 192 bytes
    let mut three_frames = Vec::new();
    three_frames.extend_from_slice(&f0);
    three_frames.extend_from_slice(&f1);
    three_frames.extend_from_slice(&f2);

    // 1) Frame cap exceeded (3 frames > max_frames=2).
    let frame_cap_cfg = MediaPipeConfig {
        max_frames: 2,
        max_bytes: 1024,
        frame_width: 8,
        frame_height: 8,
        ..MediaPipeConfig::default()
    };
    let err = read_raw_rgb24_frames_from_reader(&mut Cursor::new(&three_frames), &frame_cap_cfg)
        .expect_err("must reject stream exceeding max_frames");
    assert!(
        matches!(err, FfmpegBridgeError::FrameLimitExceeded { max_frames: 2 }),
        "unexpected error: {err}"
    );

    // 2) Byte cap exceeded (576 bytes > max_bytes=384).
    let byte_cap_cfg = MediaPipeConfig {
        max_frames: 10,
        max_bytes: 192 * 2,
        frame_width: 8,
        frame_height: 8,
        ..MediaPipeConfig::default()
    };
    let err = read_raw_rgb24_frames_from_reader(&mut Cursor::new(&three_frames), &byte_cap_cfg)
        .expect_err("must reject stream exceeding max_bytes");
    assert!(
        matches!(err, FfmpegBridgeError::ByteLimitExceeded { max_bytes: 384, .. }),
        "unexpected error: {err}"
    );

    // 3) Single frame larger than max_bytes fails immediately.
    let tiny_byte_cfg = MediaPipeConfig {
        max_frames: 10,
        max_bytes: 100,
        frame_width: 8,
        frame_height: 8,
        ..MediaPipeConfig::default()
    };
    let err = read_raw_rgb24_frames_from_reader(&mut Cursor::new(&f0), &tiny_byte_cfg)
        .expect_err("must reject when single frame exceeds max_bytes");
    assert!(matches!(
        err,
        FfmpegBridgeError::ByteLimitExceeded {
            max_bytes: 100,
            observed: 192
        }
    ));

    // 4) Truncated RGB24 frame fails closed.
    let truncated = &f0[..150];
    let err = read_raw_rgb24_frames_from_reader(&mut Cursor::new(truncated), &frame_cap_cfg)
        .expect_err("must reject truncated RGB24 frame");
    assert!(matches!(
        err,
        FfmpegBridgeError::TruncatedFrame {
            expected: 192,
            got: 150
        }
    ));
}

#[test]
fn test_fail_closed_byte_frame_and_odd_sample_caps_for_pcm() {
    let samples = vec![1000i16; 128]; // 256 bytes
    let raw = make_pcm_s16le_bytes(&samples);

    // 1) Frame cap exceeded: 128 samples / 32 per frame = 4 frames > max_frames=3.
    let frame_cap_cfg = MediaPipeConfig {
        max_frames: 3,
        max_bytes: 1024,
        pcm_frame_samples: 32,
        ..MediaPipeConfig::default()
    };
    let err = read_raw_pcm_s16le_from_reader(&mut Cursor::new(&raw), &frame_cap_cfg)
        .expect_err("must reject PCM stream exceeding max_frames");
    assert!(matches!(
        err,
        FfmpegBridgeError::FrameLimitExceeded { max_frames: 3 }
    ));

    // 2) Byte cap exceeded: 256 bytes > max_bytes=200.
    let byte_cap_cfg = MediaPipeConfig {
        max_frames: 10,
        max_bytes: 200,
        pcm_frame_samples: 32,
        ..MediaPipeConfig::default()
    };
    let err = read_raw_pcm_s16le_from_reader(&mut Cursor::new(&raw), &byte_cap_cfg)
        .expect_err("must reject PCM stream exceeding max_bytes");
    assert!(matches!(
        err,
        FfmpegBridgeError::ByteLimitExceeded { max_bytes: 200, .. }
    ));

    // 3) Odd byte count (corrupt s16le sample) fails closed.
    let odd_bytes = &raw[..17];
    let err = read_raw_pcm_s16le_from_reader(&mut Cursor::new(odd_bytes), &byte_cap_cfg)
        .expect_err("must reject odd byte count in s16le PCM");
    assert!(matches!(
        err,
        FfmpegBridgeError::TruncatedFrame {
            expected: 18,
            got: 17
        }
    ));
}

#[test]
fn test_biba_l0_quarantine_cannot_be_bypassed() {
    for disallowed in [
        TrustLevel::Corroborated,
        TrustLevel::Verified,
        TrustLevel::Axiom,
    ] {
        let cfg = MediaPipeConfig {
            trust_level: disallowed,
            ..MediaPipeConfig::default()
        };
        let err = FfmpegBridge::new(cfg.clone())
            .expect_err("non-quarantined trust level must be rejected");
        assert!(matches!(
            err,
            FfmpegBridgeError::QuarantineViolation { requested } if requested == disallowed
        ));

        let err2 = read_raw_rgb24_frames_from_reader(&mut Cursor::new(&[][..]), &cfg)
            .expect_err("streaming reader must also enforce L0 quarantine");
        assert!(matches!(
            err2,
            FfmpegBridgeError::QuarantineViolation { requested } if requested == disallowed
        ));
    }
}

#[test]
fn test_argument_injection_and_protocol_guards() {
    let bridge = FfmpegBridge::new(MediaPipeConfig {
        max_frames: 12,
        frame_width: 32,
        frame_height: 24,
        sample_rate: 16_000,
        ..MediaPipeConfig::default()
    })
    .expect("valid bridge");

    // Leading-dash filenames and option injections must fail closed.
    let malicious_inputs = [
        "-i",
        "-filter_complex",
        "--help",
        "-evil.mp4",
        "subdir/-evil.mp4",
        "http://169.254.169.254/latest/meta-data",
        "https://example.com/video.mp4",
        "concat:a.mp4|b.mp4",
        "pipe:0",
        "subfile:secret.bin",
        "clip\0.mp4",
        "clip\n.mp4",
    ];
    for bad in malicious_inputs {
        let v_err = bridge
            .build_video_rgb24_args(Path::new(bad))
            .expect_err(&format!("video args must reject '{bad}'"));
        assert!(
            matches!(v_err, FfmpegBridgeError::ArgumentInjection(_)),
            "expected ArgumentInjection for '{bad}', got {v_err}"
        );
        let a_err = bridge
            .build_audio_pcm_args(Path::new(bad))
            .expect_err(&format!("audio args must reject '{bad}'"));
        assert!(
            matches!(a_err, FfmpegBridgeError::ArgumentInjection(_)),
            "expected ArgumentInjection for '{bad}', got {a_err}"
        );
    }

    // Valid relative path gets `./` prefix and hardened ffmpeg flags.
    let v_args = bridge
        .build_video_rgb24_args(Path::new("clips/demo.mp4"))
        .expect("valid video args");
    assert!(v_args.contains(&String::from("-nostdin")));
    assert!(v_args.contains(&String::from("-xerror")));
    assert!(v_args.windows(2).any(|w| w == ["-protocol_whitelist", "file"]));
    assert!(v_args.windows(2).any(|w| w == ["-i", "./clips/demo.mp4"]));
    assert!(v_args.windows(2).any(|w| w == ["-vsync", "0"]));
    assert!(v_args.windows(2).any(|w| w == ["-f", "rawvideo"]));
    assert!(v_args.windows(2).any(|w| w == ["-pix_fmt", "rgb24"]));
    assert!(v_args.windows(2).any(|w| w == ["-s", "32x24"]));
    assert!(v_args.windows(2).any(|w| w == ["-frames:v", "13"]));
    assert_eq!(v_args.last().map(String::as_str), Some("pipe:1"));

    let a_args = bridge
        .build_audio_pcm_args(Path::new("clips/demo.wav"))
        .expect("valid audio args");
    assert!(a_args.contains(&String::from("-xerror")));
    assert!(a_args.windows(2).any(|w| w == ["-protocol_whitelist", "file"]));
    assert!(a_args.windows(2).any(|w| w == ["-i", "./clips/demo.wav"]));
    assert!(a_args.windows(2).any(|w| w == ["-f", "s16le"]));
    assert!(a_args.windows(2).any(|w| w == ["-ac", "1"]));
    assert!(a_args.windows(2).any(|w| w == ["-ar", "16000"]));
    assert_eq!(a_args.last().map(String::as_str), Some("pipe:1"));
}

#[test]
fn test_path_confinement_rejects_traversal_and_symlink_escape() {
    let base = unique_temp_dir("confinement");
    let allowed = base.join("allowed");
    let outside = base.join("outside");
    std::fs::create_dir_all(&allowed).expect("create allowed dir");
    std::fs::create_dir_all(&outside).expect("create outside dir");

    let safe_file = allowed.join("sample.mp4");
    let secret_file = outside.join("secret.mp4");
    std::fs::write(&safe_file, b"stub-video").expect("write safe file");
    std::fs::write(&secret_file, b"secret-data").expect("write secret file");

    let bridge = FfmpegBridge::new(MediaPipeConfig {
        allowed_root: Some(allowed.clone()),
        ..MediaPipeConfig::default()
    })
    .expect("bridge with allowed_root");

    // 1) Valid file inside allowed_root succeeds and resolves to canonical absolute path.
    let v_args = bridge
        .build_video_rgb24_args(Path::new("sample.mp4"))
        .expect("confined relative file must succeed");
    let i_pos = v_args
        .iter()
        .position(|a| a == "-i")
        .expect("-i flag present");
    let resolved = PathBuf::from(&v_args[i_pos + 1]);
    assert!(resolved.is_absolute(), "resolved path must be absolute");
    assert!(resolved.starts_with(std::fs::canonicalize(&allowed).expect("canonical allowed")));

    // 2) `..` parent traversal rejected even if target exists.
    let err_dotdot = bridge
        .build_video_rgb24_args(Path::new("../outside/secret.mp4"))
        .expect_err("parent traversal must be rejected");
    assert!(matches!(err_dotdot, FfmpegBridgeError::PathEscape(_)));

    // 3) Absolute path outside allowed_root rejected.
    let err_outside = bridge
        .build_video_rgb24_args(&secret_file)
        .expect_err("absolute path outside allowed_root must be rejected");
    assert!(matches!(err_outside, FfmpegBridgeError::PathEscape(_)));

    // 4) Symlink inside allowed_root pointing outside allowed_root rejected (Unix).
    #[cfg(unix)]
    {
        let escape_link = allowed.join("escape_link.mp4");
        std::os::unix::fs::symlink(&secret_file, &escape_link).expect("create symlink");
        let err_symlink = bridge
            .build_video_rgb24_args(Path::new("escape_link.mp4"))
            .expect_err("symlink escape outside allowed_root must be rejected");
        assert!(
            matches!(err_symlink, FfmpegBridgeError::PathEscape(_)),
            "expected PathEscape for symlink escape, got {err_symlink}"
        );
    }

    // 5) Directory path (not a regular file) rejected.
    let err_dir = bridge
        .build_video_rgb24_args(&allowed)
        .expect_err("directory must not be accepted as media input");
    assert!(matches!(err_dir, FfmpegBridgeError::PathEscape(_)));

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn test_missing_binary_spawn_fails_closed_without_ffmpeg() {
    let bridge = FfmpegBridge::new(MediaPipeConfig {
        ffmpeg_binary: String::from("babelea_nonexistent_ffmpeg_binary_for_test"),
        ..MediaPipeConfig::default()
    })
    .expect("valid bridge");

    let err = bridge
        .spawn_and_read_frames(Path::new("dummy.mp4"))
        .expect_err("missing external binary must return Io error");
    assert!(
        matches!(err, FfmpegBridgeError::Io(_)),
        "expected Io error for missing binary, got {err}"
    );
}


#[test]
fn test_video_args_max_frames_overflow_omits_frames_cap_and_sets_vsync_xerror() {
    let bridge = FfmpegBridge::new(MediaPipeConfig {
        max_frames: usize::MAX,
        frame_width: 16,
        frame_height: 16,
        ..MediaPipeConfig::default()
    })
    .expect("valid bridge");

    let v_args = bridge
        .build_video_rgb24_args(Path::new("clips/vfr.mp4"))
        .expect("valid video args");
    assert!(v_args.contains(&String::from("-xerror")));
    assert!(v_args.windows(2).any(|w| w == ["-vsync", "0"]));
    assert!(
        !v_args.contains(&String::from("-frames:v")),
        "-frames:v must be omitted when max_frames.checked_add(1) overflows"
    );

    let a_args = bridge
        .build_audio_pcm_args(Path::new("clips/corrupt.wav"))
        .expect("valid audio args");
    assert!(a_args.contains(&String::from("-xerror")));
}

#[test]
fn test_pcm_oversized_frame_samples_does_not_over_allocate_beyond_max_bytes() {
    // 512M samples would require 1 GiB raw_buf + 1 GiB sample_buf if uncapped by max_bytes.
    let cfg = MediaPipeConfig {
        max_frames: 4,
        max_bytes: 64,
        pcm_frame_samples: 512 * 1024 * 1024,
        ..MediaPipeConfig::default()
    };

    // 32 samples = 64 bytes fits exactly within max_bytes.
    let samples = vec![500i16; 32];
    let raw = make_pcm_s16le_bytes(&samples);
    let batch =
        read_raw_pcm_s16le_from_reader(&mut Cursor::new(&raw), &cfg).expect("capped pcm read");
    assert_eq!(batch.frames_processed, 1);
    assert_eq!(batch.bytes_read, 64);
    assert!(batch.is_l0_quarantined());

    // 33 samples = 66 bytes exceeds max_bytes=64 and must fail closed without OOM.
    let over_samples = vec![500i16; 33];
    let over_raw = make_pcm_s16le_bytes(&over_samples);
    let err = read_raw_pcm_s16le_from_reader(&mut Cursor::new(&over_raw), &cfg)
        .expect_err("must reject bytes exceeding max_bytes");
    assert!(matches!(
        err,
        FfmpegBridgeError::ByteLimitExceeded { max_bytes: 64, .. }
    ));
}

#[cfg(unix)]
#[test]
fn test_concurrent_stderr_drain_prevents_pipe_deadlock_and_bounds_retained_stderr() {
    use std::os::unix::fs::PermissionsExt;

    let dir = unique_temp_dir("stderr_drain");
    let script_path = dir.join("fake_ffmpeg_loud_stderr.sh");
    // Emit >128 KiB to stderr (exceeding typical 64 KiB OS pipe buffers) while emitting
    // 1 valid 8x8 RGB24 frame (192 bytes) to stdout, then exit with code 2 to verify
    // bounded stderr retention and non-deadlocking completion.
    let script = r#"#!/bin/sh
python3 -c '
import sys
sys.stderr.buffer.write(b"E" * 131072)
sys.stderr.buffer.flush()
sys.stdout.buffer.write(b"\x10\x20\x30" * 64)
sys.stdout.buffer.flush()
sys.exit(2)
'
"#;
    std::fs::write(&script_path, script).expect("write fake ffmpeg script");
    let mut perms = std::fs::metadata(&script_path)
        .expect("script metadata")
        .permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&script_path, perms).expect("chmod +x fake ffmpeg script");

    let bridge = FfmpegBridge::new(MediaPipeConfig {
        max_frames: 2,
        max_bytes: 1024,
        frame_width: 8,
        frame_height: 8,
        ffmpeg_binary: script_path.to_str().expect("utf8 script path").to_string(),
        ..MediaPipeConfig::default()
    })
    .expect("valid bridge");

    let err = bridge
        .spawn_and_read_frames(Path::new("dummy.mp4"))
        .expect_err("non-zero child exit must return ProcessFailed");
    match err {
        FfmpegBridgeError::ProcessFailed { code, stderr } => {
            assert_eq!(code, Some(2));
            assert_eq!(stderr.len(), 4096, "retained stderr must be capped at 4 KiB");
            assert!(stderr.bytes().all(|b| b == b'E'));
        }
        other => panic!("expected ProcessFailed, got {other:?}"),
    }

    let _ = std::fs::remove_dir_all(&dir);
}
