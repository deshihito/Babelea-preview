//! Phase 17 (#127, Sub-issue #128): Zero-dependency pure-Rust RIFF/WAVE PCM & IEEE-Float
//! decoder, deterministic mono downmix, integer resampling, fail-closed bounds checks,
//! and end-to-end WAV -> `u24` `AudioRvq` tokens -> `.bpack` v2 round-trip tests.

use babelea::bpack::{compile_to_bytes, Bpack, BuildOptions};
use babelea::fact::{Fact, FactId, FactKind, SourceRef, TokenBlock, TokenId};
use babelea::index::Index;
use babelea::ingest::media_wav::{
    decode_wav, decode_wav_with_options, resample_pcm_linear, wav_to_acoustic_tokens,
    wav_to_acoustic_tokens_with_options, WavDecodeError, WavDecodeOptions, WavFormat,
    DEFAULT_TARGET_SAMPLE_RATE, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, KSDATAFORMAT_SUBTYPE_PCM,
    MAX_WAV_SAMPLES, WAV_FORMAT_EXTENSIBLE, WAV_FORMAT_IEEE_FLOAT, WAV_FORMAT_PCM,
};
use babelea::store::Store;
use babelea::tokenizer::acoustic_rvq::{
    decode_acoustic_fingerprint, AUDIO_FINGERPRINT_BASE, AUDIO_FINGERPRINT_END,
};
use babelea::tokenizer::multimodal::{AUDIO_END, AUDIO_START};
use babelea::tokenizer::{ModalityPlane, O200kTokenizer, Tokenizer};

/// Helper: build a canonical RIFF/WAVE container from arbitrary ordered `(fourcc, payload)` chunks.
fn build_riff_wave(chunks: &[([u8; 4], &[u8])]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(b"WAVE");
    for (id, payload) in chunks {
        body.extend_from_slice(id);
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);
        if payload.len() % 2 == 1 {
            body.push(0);
        }
    }
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

/// Helper: build a standard 16-byte `fmt ` chunk payload.
fn build_fmt_payload(
    format_tag: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
) -> Vec<u8> {
    let block_align = channels * (bits_per_sample / 8);
    let byte_rate = sample_rate * (block_align as u32);
    let mut fmt = Vec::with_capacity(16);
    fmt.extend_from_slice(&format_tag.to_le_bytes());
    fmt.extend_from_slice(&channels.to_le_bytes());
    fmt.extend_from_slice(&sample_rate.to_le_bytes());
    fmt.extend_from_slice(&byte_rate.to_le_bytes());
    fmt.extend_from_slice(&block_align.to_le_bytes());
    fmt.extend_from_slice(&bits_per_sample.to_le_bytes());
    fmt
}

#[test]
fn wav_decode_pcm_8bit_unsigned() {
    let fmt = build_fmt_payload(WAV_FORMAT_PCM, 1, 8_000, 8);
    let data = [0u8, 64, 128, 192, 255];
    let wav = build_riff_wave(&[(*b"fmt ", &fmt), (*b"data", &data)]);

    let decoded = decode_wav(&wav).expect("valid 8-bit PCM WAV");
    assert_eq!(decoded.header.format, WavFormat::Pcm8);
    assert_eq!(decoded.header.channels, 1);
    assert_eq!(decoded.sample_rate, 8_000);
    assert_eq!(decoded.header.frame_count, 5);
    assert_eq!(decoded.samples, vec![-32768, -16384, 0, 16384, 32512]);
}

#[test]
fn wav_decode_pcm_16bit_signed_le() {
    let fmt = build_fmt_payload(WAV_FORMAT_PCM, 1, 16_000, 16);
    let expected: [i16; 6] = [i16::MIN, -12345, -1, 0, 12345, i16::MAX];
    let mut data = Vec::new();
    for s in expected {
        data.extend_from_slice(&s.to_le_bytes());
    }
    let wav = build_riff_wave(&[(*b"fmt ", &fmt), (*b"data", &data)]);

    let decoded = decode_wav(&wav).expect("valid 16-bit PCM WAV");
    assert_eq!(decoded.header.format, WavFormat::Pcm16);
    assert_eq!(decoded.sample_rate, 16_000);
    assert_eq!(decoded.samples, expected);
}

#[test]
fn wav_decode_pcm_24bit_signed_le() {
    let fmt = build_fmt_payload(WAV_FORMAT_PCM, 1, 44_100, 24);
    // 24-bit signed values: -8388608 (0x800000), -256 (0xFFFF00), 0, +256 (0x000100), +8388607 (0x7FFFFF)
    let raw_samples: [i32; 5] = [-8_388_608, -256, 0, 256, 8_388_607];
    let mut data = Vec::new();
    for v in raw_samples {
        let le = v.to_le_bytes();
        data.extend_from_slice(&le[0..3]);
    }
    let wav = build_riff_wave(&[(*b"fmt ", &fmt), (*b"data", &data)]);

    let decoded = decode_wav(&wav).expect("valid 24-bit PCM WAV");
    assert_eq!(decoded.header.format, WavFormat::Pcm24);
    assert_eq!(decoded.header.bits_per_sample, 24);
    assert_eq!(decoded.samples, vec![-32768, -1, 0, 1, 32767]);
}

#[test]
fn wav_decode_ieee_float_32bit_and_clamping() {
    let fmt = build_fmt_payload(WAV_FORMAT_IEEE_FLOAT, 1, 16_000, 32);
    let floats: [f32; 9] = [
        -1.0,
        -0.5,
        0.0,
        0.5,
        1.0,
        2.5,
        -2.5,
        f32::NAN,
        f32::INFINITY,
    ];
    let mut data = Vec::new();
    for f in floats {
        data.extend_from_slice(&f.to_le_bytes());
    }
    data.extend_from_slice(&f32::NEG_INFINITY.to_le_bytes());
    let wav = build_riff_wave(&[(*b"fmt ", &fmt), (*b"data", &data)]);

    let decoded = decode_wav(&wav).expect("valid 32-bit float WAV with NaN/Inf clamping");
    assert_eq!(decoded.header.format, WavFormat::IeeeFloat32);
    assert_eq!(
        decoded.samples,
        vec![
            i16::MIN, // -1.0
            -16384,   // -0.5
            0,        // 0.0
            16384,    // 0.5
            i16::MAX, // 1.0
            i16::MAX, // +2.5 clamped to +1.0
            i16::MIN, // -2.5 clamped to -1.0
            0,        // NaN clamped to 0
            i16::MAX, // +Inf clamped to +1.0
            i16::MIN, // -Inf clamped to -1.0
        ]
    );
}

#[test]
fn wav_decode_strict_rejects_nan_and_inf_fail_closed() {
    let fmt = build_fmt_payload(WAV_FORMAT_IEEE_FLOAT, 2, 16_000, 32);
    // Frame 0: (0.25, -0.25), Frame 1: (0.5, NaN)
    let mut data_nan = Vec::new();
    for f in [0.25f32, -0.25, 0.5, f32::NAN] {
        data_nan.extend_from_slice(&f.to_le_bytes());
    }
    let wav_nan = build_riff_wave(&[(*b"fmt ", &fmt), (*b"data", &data_nan)]);
    let err = decode_wav_with_options(&wav_nan, WavDecodeOptions::strict()).unwrap_err();
    assert_eq!(
        err,
        WavDecodeError::NonFiniteFloatSample {
            frame_index: 1,
            channel: 1,
        }
    );

    // Frame 0: (+Inf, 0.0)
    let mut data_inf = Vec::new();
    for f in [f32::INFINITY, 0.0f32] {
        data_inf.extend_from_slice(&f.to_le_bytes());
    }
    let wav_inf = build_riff_wave(&[(*b"fmt ", &fmt), (*b"data", &data_inf)]);
    let err_inf = decode_wav_with_options(&wav_inf, WavDecodeOptions::strict()).unwrap_err();
    assert_eq!(
        err_inf,
        WavDecodeError::NonFiniteFloatSample {
            frame_index: 0,
            channel: 0,
        }
    );
}

#[test]
fn wav_decode_stereo_and_multichannel_integer_downmix() {
    // Stereo 16-bit PCM: (10000, -10000) -> 0, (32767, 32767) -> 32767, (-32768, -32768) -> -32768, (1000, 2000) -> 1500
    let fmt = build_fmt_payload(WAV_FORMAT_PCM, 2, 16_000, 16);
    let pairs: [(i16, i16); 4] = [
        (10_000, -10_000),
        (i16::MAX, i16::MAX),
        (i16::MIN, i16::MIN),
        (1_000, 2_000),
    ];
    let mut data = Vec::new();
    for (l, r) in pairs {
        data.extend_from_slice(&l.to_le_bytes());
        data.extend_from_slice(&r.to_le_bytes());
    }
    let wav = build_riff_wave(&[(*b"fmt ", &fmt), (*b"data", &data)]);

    let decoded = decode_wav(&wav).expect("valid stereo WAV");
    assert_eq!(decoded.header.channels, 2);
    assert_eq!(decoded.samples, vec![0, i16::MAX, i16::MIN, 1_500]);
}

#[test]
fn wav_skips_unknown_chunks_list_junk_fact_with_odd_padding() {
    let fmt = build_fmt_payload(WAV_FORMAT_PCM, 1, 16_000, 16);
    let samples: [i16; 4] = [100, -200, 300, -400];
    let mut data = Vec::new();
    for s in samples {
        data.extend_from_slice(&s.to_le_bytes());
    }
    let junk_odd = b"JUNK_ODD!"; // 9 bytes -> requires 1 pad byte
    let list_payload = b"INFOINAM\x05\x00\x00\x00Test\x00";
    let fact_payload = 4u32.to_le_bytes();

    let wav = build_riff_wave(&[
        (*b"JUNK", junk_odd),
        (*b"fmt ", &fmt),
        (*b"fact", &fact_payload),
        (*b"LIST", list_payload),
        (*b"data", &data),
        (*b"JUNK", b"TAIL"),
    ]);

    let decoded = decode_wav(&wav).expect("WAV with LIST/JUNK/fact chunks must decode cleanly");
    assert_eq!(decoded.samples, samples);
}

#[test]
fn wav_linear_integer_resampling_to_16khz() {
    // 48 kHz -> 16 kHz (3:1 decimation) on a linear ramp
    let fmt = build_fmt_payload(WAV_FORMAT_PCM, 1, 48_000, 16);
    let mut src_samples = Vec::new();
    for i in 0..480i16 {
        src_samples.push(i * 30);
    }
    let mut data = Vec::new();
    for &s in &src_samples {
        data.extend_from_slice(&s.to_le_bytes());
    }
    let wav = build_riff_wave(&[(*b"fmt ", &fmt), (*b"data", &data)]);

    let opts = WavDecodeOptions {
        target_sample_rate: Some(DEFAULT_TARGET_SAMPLE_RATE),
        ..WavDecodeOptions::default()
    };
    let decoded = decode_wav_with_options(&wav, opts).expect("valid 48kHz -> 16kHz resample");
    assert_eq!(decoded.header.sample_rate, 48_000);
    assert_eq!(decoded.sample_rate, 16_000);
    assert_eq!(decoded.samples.len(), 160);
    // Exact integer sampling at 3*i: 0, 90, 180, ...
    assert_eq!(decoded.samples[0], 0);
    assert_eq!(decoded.samples[1], 90);
    assert_eq!(decoded.samples[10], 900);

    // Direct upsampling 8 kHz -> 16 kHz (1:2 interpolation)
    let upsampled = resample_pcm_linear(&[0, 1000, 2000], 8_000, 16_000).unwrap();
    assert_eq!(upsampled, vec![0, 500, 1000, 1500, 2000, 2000]);

    // Zero sample rates fail closed
    assert_eq!(
        resample_pcm_linear(&[0, 1], 0, 16_000),
        Err(WavDecodeError::InvalidSampleRate(0))
    );
    assert_eq!(
        resample_pcm_linear(&[0, 1], 16_000, 0),
        Err(WavDecodeError::InvalidSampleRate(0))
    );
}

#[test]
fn wav_rejects_truncated_corrupted_and_oversized_fail_closed() {
    // Empty & too-short inputs
    assert_eq!(decode_wav(&[]), Err(WavDecodeError::Truncated));
    assert_eq!(decode_wav(b"RIFF\x04\x00\x00"), Err(WavDecodeError::Truncated));

    // Bad magic
    assert_eq!(
        decode_wav(b"OggS\x04\x00\x00\x00WAVE"),
        Err(WavDecodeError::InvalidRiffHeader)
    );
    assert_eq!(
        decode_wav(b"RIFF\x04\x00\x00\x00AVI "),
        Err(WavDecodeError::InvalidRiffHeader)
    );

    // RIFF declared size exceeds buffer -> Truncated
    let bad_riff_len = b"RIFF\xFF\x00\x00\x00WAVE";
    assert_eq!(decode_wav(bad_riff_len), Err(WavDecodeError::Truncated));

    // Missing fmt / missing data
    let fmt = build_fmt_payload(WAV_FORMAT_PCM, 1, 16_000, 16);
    let only_fmt = build_riff_wave(&[(*b"fmt ", &fmt)]);
    assert_eq!(decode_wav(&only_fmt), Err(WavDecodeError::MissingDataChunk));
    let only_data = build_riff_wave(&[(*b"data", &[0u8; 4])]);
    assert_eq!(decode_wav(&only_data), Err(WavDecodeError::MissingFmtChunk));

    // Unsupported format tag (e.g., 6 = A-law)
    let bad_fmt_tag = build_fmt_payload(6, 1, 16_000, 8);
    let wav_bad_tag = build_riff_wave(&[(*b"fmt ", &bad_fmt_tag), (*b"data", &[0u8; 4])]);
    assert_eq!(
        decode_wav(&wav_bad_tag),
        Err(WavDecodeError::UnsupportedFormat(6))
    );

    // Unsupported bit depth (64-bit integer PCM not supported; only 8/16/24/32 PCM & 32 IEEE Float)
    let bad_bits = build_fmt_payload(WAV_FORMAT_PCM, 1, 16_000, 64);
    let wav_bad_bits = build_riff_wave(&[(*b"fmt ", &bad_bits), (*b"data", &[0u8; 16])]);
    assert_eq!(
        decode_wav(&wav_bad_bits),
        Err(WavDecodeError::UnsupportedBitDepth(64))
    );

    // Corrupted block_align (mismatch with channels * bytes_per_sample)
    let mut bad_align = build_fmt_payload(WAV_FORMAT_PCM, 2, 16_000, 16);
    bad_align[12..14].copy_from_slice(&2u16.to_le_bytes()); // should be 4
    let wav_bad_align = build_riff_wave(&[(*b"fmt ", &bad_align), (*b"data", &[0u8; 8])]);
    assert_eq!(
        decode_wav(&wav_bad_align),
        Err(WavDecodeError::InvalidFmtChunk)
    );

    // Unaligned trailing sample byte in data chunk -> Truncated
    let unaligned = build_riff_wave(&[(*b"fmt ", &fmt), (*b"data", &[0u8; 5])]);
    assert_eq!(decode_wav(&unaligned), Err(WavDecodeError::Truncated));

    // Truncated data chunk payload (cut off last 2 bytes of valid WAV)
    let valid_wav = build_riff_wave(&[(*b"fmt ", &fmt), (*b"data", &[0u8; 16])]);
    assert_eq!(
        decode_wav(&valid_wav[..valid_wav.len() - 2]),
        Err(WavDecodeError::Truncated)
    );

    // Oversized payload > MAX_WAV_SAMPLES (8-bit mono WAV with MAX_WAV_SAMPLES + 1 frames)
    let fmt8 = build_fmt_payload(WAV_FORMAT_PCM, 1, 16_000, 8);
    let oversized_data = vec![128u8; MAX_WAV_SAMPLES + 1];
    let oversized_wav = build_riff_wave(&[(*b"fmt ", &fmt8), (*b"data", &oversized_data)]);
    assert_eq!(
        decode_wav(&oversized_wav),
        Err(WavDecodeError::OversizedPayload {
            requested: MAX_WAV_SAMPLES + 1,
            max: MAX_WAV_SAMPLES,
        })
    );
}

#[test]
fn wav_end_to_end_to_u24_audio_rvq_tokens_and_bpack_v2_roundtrip() {
    // Generate a deterministic 16 kHz stereo 16-bit WAV with two distinct acoustic segments
    // (quiet low-frequency segment followed by high-energy high-ZCR burst) plus a LIST chunk.
    let fmt = build_fmt_payload(WAV_FORMAT_PCM, 2, 16_000, 16);
    let mut data = Vec::with_capacity(640 * 4);
    for i in 0..640usize {
        let sample: i16 = if i < 320 {
            if (i / 16) % 2 == 0 {
                1_200
            } else {
                -1_200
            }
        } else if i % 2 == 0 {
            22_000
        } else {
            -22_000
        };
        data.extend_from_slice(&sample.to_le_bytes());
        data.extend_from_slice(&sample.to_le_bytes());
    }
    let wav = build_riff_wave(&[
        (*b"LIST", b"INFOICMT\x06\x00\x00\x00alarm\x00"),
        (*b"fmt ", &fmt),
        (*b"data", &data),
    ]);

    // Bridge directly to Phase 16 acoustic u24 tokens via wav_to_acoustic_tokens.
    let audio_tokens = wav_to_acoustic_tokens(&wav, 160, 160).expect("WAV -> acoustic tokens");
    // 640 samples / 160 frame_samples = 4 frames + AUDIO_START + AUDIO_END = 6 tokens.
    assert_eq!(audio_tokens.len(), 6);
    assert_eq!(audio_tokens.first().copied(), Some(AUDIO_START));
    assert_eq!(audio_tokens.last().copied(), Some(AUDIO_END));

    for &t in &audio_tokens[1..audio_tokens.len() - 1] {
        assert!(
            (AUDIO_FINGERPRINT_BASE..=AUDIO_FINGERPRINT_END).contains(&t),
            "token {t:#x} must lie in AudioRvq fingerprint plane"
        );
        assert_eq!(ModalityPlane::classify(t), Some(ModalityPlane::AudioRvq));
        assert!(decode_acoustic_fingerprint(t).is_some());
    }

    // Verify wav_to_acoustic_tokens_with_options matches default when options are default.
    let audio_tokens_opts =
        wav_to_acoustic_tokens_with_options(&wav, WavDecodeOptions::default(), 160, 160)
            .expect("WAV -> acoustic tokens with default options");
    assert_eq!(audio_tokens, audio_tokens_opts);

    // Pack interleaved text + WAV AudioRvq tokens into a Fact and compile to .bpack v2.
    let tok = O200kTokenizer::new();
    let mut fact_tokens: Vec<TokenId> = tok.encode_text("Phase 17 WAV acoustic alarm sample");
    fact_tokens.extend_from_slice(&audio_tokens);

    let fact = Fact {
        id: 1701 as FactId,
        surface_tokens: fact_tokens.clone(),
        block: TokenBlock {
            tokens: fact_tokens.clone(),
        },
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
            pack: "phase17_wav".to_string(),
            span: (0, wav.len()),
            title: Some("alarm.wav".to_string()),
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

    let mut store = Store::new();
    let mut index = Index::new();
    index.add(&fact);
    store.insert(fact);

    let bpack_bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let pack = Bpack::from_bytes(bpack_bytes).expect("open compiled .bpack v2");
    assert!(pack.is_u24_arena(), "must remain in 3B/token u24 arena");
    assert_eq!(pack.fact_tokens(0), fact_tokens);

    // Cross-modal Block-Max WAND query-by-example using the WAV-derived AudioRvq tokens.
    let (hits, _) = pack.search_cross_modal_wand(
        &audio_tokens,
        Some(ModalityPlane::AudioRvq),
        None,
        None,
        5,
    );
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].dense_id, 0);
}

#[test]
fn wav_rejects_duplicate_data_chunks_fail_closed() {
    let fmt = build_fmt_payload(WAV_FORMAT_PCM, 1, 16_000, 16);
    let pcm_a = [0x01u8, 0x00, 0x02, 0x00];
    let pcm_b = [0x03u8, 0x00, 0x04, 0x00];

    // Two non-empty data chunks must be rejected rather than silently ignoring the second.
    let dup_non_empty = build_riff_wave(&[
        (*b"fmt ", &fmt),
        (*b"data", &pcm_a),
        (*b"data", &pcm_b),
    ]);
    assert_eq!(
        decode_wav(&dup_non_empty),
        Err(WavDecodeError::DuplicateDataChunk)
    );

    // Empty first data chunk followed by non-empty second data chunk must also fail closed.
    let dup_empty_first = build_riff_wave(&[
        (*b"fmt ", &fmt),
        (*b"data", &[]),
        (*b"data", &pcm_b),
    ]);
    assert_eq!(
        decode_wav(&dup_empty_first),
        Err(WavDecodeError::DuplicateDataChunk)
    );
}

#[test]
fn wav_rejects_mismatched_or_overflowing_byte_rate_fail_closed() {
    // Valid stereo 16-bit @ 16 kHz has block_align = 4, expected byte_rate = 64_000.
    let mut bad_byte_rate = build_fmt_payload(WAV_FORMAT_PCM, 2, 16_000, 16);
    bad_byte_rate[8..12].copy_from_slice(&32_000u32.to_le_bytes()); // mismatched
    let wav_mismatch = build_riff_wave(&[(*b"fmt ", &bad_byte_rate), (*b"data", &[0u8; 8])]);
    assert_eq!(
        decode_wav(&wav_mismatch),
        Err(WavDecodeError::InvalidFmtChunk)
    );

    // Overflowing sample_rate * block_align (u32::MAX * 4) must fail closed with ArithmeticOverflow.
    let mut overflow_fmt = Vec::with_capacity(16);
    overflow_fmt.extend_from_slice(&WAV_FORMAT_PCM.to_le_bytes());
    overflow_fmt.extend_from_slice(&2u16.to_le_bytes()); // channels = 2
    overflow_fmt.extend_from_slice(&u32::MAX.to_le_bytes()); // sample_rate = u32::MAX
    overflow_fmt.extend_from_slice(&0u32.to_le_bytes()); // byte_rate
    overflow_fmt.extend_from_slice(&4u16.to_le_bytes()); // block_align = 4
    overflow_fmt.extend_from_slice(&16u16.to_le_bytes()); // bits_per_sample = 16
    let wav_overflow = build_riff_wave(&[(*b"fmt ", &overflow_fmt), (*b"data", &[0u8; 8])]);
    assert_eq!(
        decode_wav(&wav_overflow),
        Err(WavDecodeError::ArithmeticOverflow)
    );
}

fn build_extensible_fmt_payload(
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    cb_size: u16,
    valid_bits_per_sample: u16,
    subformat: [u8; 16],
) -> Vec<u8> {
    let block_align = channels * (bits_per_sample / 8);
    let byte_rate = sample_rate * (block_align as u32);
    let mut fmt = Vec::with_capacity(40);
    fmt.extend_from_slice(&WAV_FORMAT_EXTENSIBLE.to_le_bytes());
    fmt.extend_from_slice(&channels.to_le_bytes());
    fmt.extend_from_slice(&sample_rate.to_le_bytes());
    fmt.extend_from_slice(&byte_rate.to_le_bytes());
    fmt.extend_from_slice(&block_align.to_le_bytes());
    fmt.extend_from_slice(&bits_per_sample.to_le_bytes());
    fmt.extend_from_slice(&cb_size.to_le_bytes());
    fmt.extend_from_slice(&valid_bits_per_sample.to_le_bytes());
    fmt.extend_from_slice(&0u32.to_le_bytes()); // dwChannelMask
    fmt.extend_from_slice(&subformat);
    fmt
}

#[test]
fn wav_decode_pcm_32bit_signed_le() {
    let fmt = build_fmt_payload(WAV_FORMAT_PCM, 1, 48_000, 32);
    let raw_samples: [i32; 5] = [i32::MIN, -65_536, 0, 65_536, i32::MAX];
    let mut data = Vec::new();
    for v in raw_samples {
        data.extend_from_slice(&v.to_le_bytes());
    }
    let wav = build_riff_wave(&[(*b"fmt ", &fmt), (*b"data", &data)]);
    let decoded = decode_wav(&wav).expect("valid 32-bit integer PCM WAV");
    assert_eq!(decoded.header.format, WavFormat::Pcm32);
    assert_eq!(decoded.header.bits_per_sample, 32);
    assert_eq!(decoded.samples, vec![i16::MIN, -1, 0, 1, i16::MAX]);
}

#[test]
fn wav_decode_extensible_pcm_and_float_and_rejects_invalid_headers() {
    // 1. WAVE_FORMAT_EXTENSIBLE 32-bit integer PCM
    let fmt_pcm32 = build_extensible_fmt_payload(
        2,
        16_000,
        32,
        22,
        24,
        KSDATAFORMAT_SUBTYPE_PCM,
    );
    let mut data_pcm32 = Vec::new();
    for (l, r) in [(10_000i32 << 16, 20_000i32 << 16), (-16_000i32 << 16, -8_000i32 << 16)] {
        data_pcm32.extend_from_slice(&l.to_le_bytes());
        data_pcm32.extend_from_slice(&r.to_le_bytes());
    }
    let wav_ext_pcm = build_riff_wave(&[(*b"fmt ", &fmt_pcm32), (*b"data", &data_pcm32)]);
    let dec_pcm = decode_wav(&wav_ext_pcm).expect("valid WAVE_FORMAT_EXTENSIBLE 32-bit PCM");
    assert_eq!(dec_pcm.header.format, WavFormat::Pcm32);
    assert_eq!(dec_pcm.samples, vec![15_000, -12_000]);

    // 2. WAVE_FORMAT_EXTENSIBLE 32-bit IEEE float
    let fmt_f32 = build_extensible_fmt_payload(
        1,
        16_000,
        32,
        22,
        32,
        KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
    );
    let mut data_f32 = Vec::new();
    for f in [-1.0f32, 0.0, 0.5, 1.0] {
        data_f32.extend_from_slice(&f.to_le_bytes());
    }
    let wav_ext_f32 = build_riff_wave(&[(*b"fmt ", &fmt_f32), (*b"data", &data_f32)]);
    let dec_f32 = decode_wav(&wav_ext_f32).expect("valid WAVE_FORMAT_EXTENSIBLE 32-bit float");
    assert_eq!(dec_f32.header.format, WavFormat::IeeeFloat32);
    assert_eq!(dec_f32.samples, vec![i16::MIN, 0, 16_384, i16::MAX]);

    // 3. Invalid cbSize < 22 -> InvalidFmtChunk
    let bad_cb = build_extensible_fmt_payload(1, 16_000, 16, 16, 16, KSDATAFORMAT_SUBTYPE_PCM);
    let wav_bad_cb = build_riff_wave(&[(*b"fmt ", &bad_cb), (*b"data", &[0u8; 4])]);
    assert_eq!(decode_wav(&wav_bad_cb), Err(WavDecodeError::InvalidFmtChunk));

    // 4. Invalid valid_bits_per_sample (0 or > bits_per_sample) -> InvalidFmtChunk
    let bad_vb0 = build_extensible_fmt_payload(1, 16_000, 24, 22, 0, KSDATAFORMAT_SUBTYPE_PCM);
    let wav_bad_vb0 = build_riff_wave(&[(*b"fmt ", &bad_vb0), (*b"data", &[0u8; 6])]);
    assert_eq!(decode_wav(&wav_bad_vb0), Err(WavDecodeError::InvalidFmtChunk));

    let bad_vb_hi = build_extensible_fmt_payload(1, 16_000, 16, 22, 24, KSDATAFORMAT_SUBTYPE_PCM);
    let wav_bad_vb_hi = build_riff_wave(&[(*b"fmt ", &bad_vb_hi), (*b"data", &[0u8; 4])]);
    assert_eq!(
        decode_wav(&wav_bad_vb_hi),
        Err(WavDecodeError::InvalidFmtChunk)
    );

    // 5. Unknown SubFormat GUID -> UnsupportedFormat(0xFFFE)
    let bad_guid = build_extensible_fmt_payload(1, 16_000, 16, 22, 16, [0x99; 16]);
    let wav_bad_guid = build_riff_wave(&[(*b"fmt ", &bad_guid), (*b"data", &[0u8; 4])]);
    assert_eq!(
        decode_wav(&wav_bad_guid),
        Err(WavDecodeError::UnsupportedFormat(WAV_FORMAT_EXTENSIBLE))
    );
}
