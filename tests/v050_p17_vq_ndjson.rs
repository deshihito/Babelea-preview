//! Phase 17 (v0.5.0, Epic #127 / Sub-issue #130) Integration & Acceptance Test Suite:
//! Zero-dependency NDJSON parser & validated `u24` projector for external VQ encoders
//! (TiTok / VQGAN / EnCodec / Mimi), caption+VQ interleaving, fail-closed rejection,
//! and `.bpack` v2 compilation + cross-modal Block-Max WAND retrieval.

use babelea::bpack::{compile_to_bytes, Bpack, BuildOptions};
use babelea::index::Index;
use babelea::fact::{TokenBlock, TokenId};
use babelea::ingest::vq_ndjson::{
    parse_vq_ndjson_line, parse_vq_ndjson_stream, project_vq_record,
    project_vq_record_with_projectors, VqEncoder, VqModality, VqNdjsonError,
    MAX_BPACK_BLOCK_TOKENS, MAX_NDJSON_LINE_BYTES, MAX_VQ_CODES_PER_RECORD,
};
use babelea::store::Store;
use babelea::tokenizer::acoustic_rvq::{
    pack_rvq_default, unpack_rvq_default, RvqCodebookPacker, AUDIO_RVQ_BASE, AUDIO_RVQ_END,
    DEFAULT_RVQ_CODEBOOK_MAX, DEFAULT_RVQ_CODE_MAX,
};
use babelea::tokenizer::multimodal::{
    pack_external_vq, unpack_external_vq, ExternalVqProjector, ModalityPlane, AUDIO_END,
    AUDIO_START, EXTERNAL_VQ_BASE, EXTERNAL_VQ_DEFAULT_SLOTS, EXTERNAL_VQ_END, EXT_VQ_END,
    EXT_VQ_START,
};
use babelea::tokenizer::{O200kTokenizer, Tokenizer};

#[test]
fn titok_and_vqgan_external_slot_projection_roundtrip() {
    let tok = O200kTokenizer::new();
    let stream = concat!(
        r#"{"encoder":"titok","modality":"image","slot_id":0,"pts_ms":0,"codes":[0,42,4095,65535]}"#,
        "\n",
        r#"{"encoder":"vqgan","modality":"video","slot_id":79,"codebook_idx":0,"pts_ms":333,"codes":[1024,2048,16384]}"#,
        "\r\n",
    );

    let records = parse_vq_ndjson_stream(stream, &tok).expect("parse TiTok & VQGAN stream");
    assert_eq!(records.len(), 2);

    // Record 0: TiTok image on slot 0.
    let r0 = &records[0];
    assert_eq!(r0.line_number, 1);
    assert_eq!(r0.encoder, VqEncoder::TiTok);
    assert_eq!(r0.modality, VqModality::Image);
    assert_eq!(r0.plane, ModalityPlane::ExternalVqSlots);
    assert_eq!(r0.slot_id, 0);
    assert_eq!(r0.pts_ms, Some(0));
    assert!(r0.caption.is_none());
    assert!(r0.caption_tokens.is_empty());
    assert_eq!(r0.vq_tokens.first(), Some(&EXT_VQ_START));
    assert_eq!(r0.vq_tokens.last(), Some(&EXT_VQ_END));
    assert_eq!(r0.vq_tokens.len(), 6);
    assert_eq!(r0.block.tokens, r0.vq_tokens);

    let expected_r0 = [0u16, 42, 4095, 65535];
    for (idx, &code) in expected_r0.iter().enumerate() {
        let projected = r0.vq_tokens[idx + 1];
        assert!((EXTERNAL_VQ_BASE..=EXTERNAL_VQ_END).contains(&projected));
        assert_eq!(
            ModalityPlane::classify(projected),
            Some(ModalityPlane::ExternalVqSlots)
        );
        assert_eq!(projected, pack_external_vq(0, code).unwrap());
        assert_eq!(unpack_external_vq(projected), Some((0, code)));
    }

    // Record 1: VQGAN video on max slot 79.
    let r1 = &records[1];
    assert_eq!(r1.line_number, 2);
    assert_eq!(r1.encoder, VqEncoder::Vqgan);
    assert_eq!(r1.modality, VqModality::Video);
    assert_eq!(r1.plane, ModalityPlane::ExternalVqSlots);
    assert_eq!(r1.slot_id, 79);
    assert_eq!(r1.pts_ms, Some(333));
    assert_eq!(r1.vq_tokens.first(), Some(&EXT_VQ_START));
    assert_eq!(r1.vq_tokens.last(), Some(&EXT_VQ_END));
    for (idx, &code) in [1024u16, 2048, 16384].iter().enumerate() {
        let projected = r1.vq_tokens[idx + 1];
        assert_eq!(projected, pack_external_vq(79, code).unwrap());
        assert_eq!(unpack_external_vq(projected), Some((79, code)));
    }
}

#[test]
fn encodec_and_mimi_multi_codebook_rvq_projection_roundtrip() {
    let tok = O200kTokenizer::new();
    let stream = concat!(
        r#"{"encoder":"encodec","modality":"audio","codebook_idx":0,"pts_ms":20,"codes":[0,512,1023]}"#,
        "\n",
        r#"{"encoder":"encodec","modality":"audio","codebook_idx":7,"pts_ms":40,"codes":[10,20,30]}"#,
        "\n",
        r#"{"encoder":"mimi","modality":"audio","slot_id":0,"codebook_idx":127,"pts_ms":80,"codes":[16383,2047]}"#,
        "\n",
    );

    let records = parse_vq_ndjson_stream(stream, &tok).expect("parse EnCodec & Mimi stream");
    assert_eq!(records.len(), 3);

    for (rec, expected_cb, expected_codes) in [
        (&records[0], 0u8, &[0u16, 512, 1023][..]),
        (&records[1], 7u8, &[10u16, 20, 30][..]),
        (&records[2], 127u8, &[16383u16, 2047][..]),
    ] {
        assert_eq!(rec.plane, ModalityPlane::AudioRvq);
        assert_eq!(rec.codebook_idx, expected_cb as u16);
        assert_eq!(rec.vq_tokens.first(), Some(&AUDIO_START));
        assert_eq!(rec.vq_tokens.last(), Some(&AUDIO_END));
        assert_eq!(rec.vq_tokens.len(), expected_codes.len() + 2);

        for (i, &code) in expected_codes.iter().enumerate() {
            let projected = rec.vq_tokens[i + 1];
            assert!((AUDIO_RVQ_BASE..=AUDIO_RVQ_END).contains(&projected));
            assert_eq!(
                ModalityPlane::classify(projected),
                Some(ModalityPlane::AudioRvq)
            );
            assert_eq!(projected, pack_rvq_default(expected_cb, code).unwrap());
            assert_eq!(unpack_rvq_default(projected), Some((expected_cb, code)));
        }
    }

    // Verify custom projector / RVQ packer path as well.
    let parsed_ext = parse_vq_ndjson_line(
        r#"{"encoder":"titok","modality":"image","slot_id":3,"codes":[100,200]}"#,
        1,
    )
    .unwrap();
    let custom_ext = ExternalVqProjector::new(16, 4096).unwrap();
    let ext_toks =
        project_vq_record_with_projectors(&parsed_ext, 1, Some(custom_ext), None).unwrap();
    assert_eq!(ext_toks[0], EXT_VQ_START);
    assert_eq!(custom_ext.decode(ext_toks[1]), Some((3, 100)));
    assert_eq!(custom_ext.decode(ext_toks[2]), Some((3, 200)));
    assert_eq!(ext_toks[3], EXT_VQ_END);

    let parsed_rvq = parse_vq_ndjson_line(
        r#"{"encoder":"mimi","modality":"audio","codebook_idx":4,"codes":[55,66]}"#,
        2,
    )
    .unwrap();
    let custom_rvq = RvqCodebookPacker::new(8, 2048).unwrap();
    let rvq_toks =
        project_vq_record_with_projectors(&parsed_rvq, 2, None, Some(custom_rvq)).unwrap();
    assert_eq!(rvq_toks[0], AUDIO_START);
    assert_eq!(custom_rvq.unpack(rvq_toks[1]), Some((4, 55)));
    assert_eq!(custom_rvq.unpack(rvq_toks[2]), Some((4, 66)));
    assert_eq!(rvq_toks[3], AUDIO_END);
}

#[test]
fn caption_and_vq_interleaving_and_null_optional_fields() {
    let tok = O200kTokenizer::new();
    let stream = concat!(
        "\n   \n",
        r#"{"encoder":"titok","modality":"image","slot_id":2,"pts_ms":1250,"caption":"Red warning valve gauge","codes":[11,22,33]}"#,
        "\n",
        r#"{"encoder":"mimi","modality":"audio","codebook_idx":1,"pts_ms":null,"caption":null,"codes":[77,88]}"#,
        "\n\n",
    );

    let records = parse_vq_ndjson_stream(stream, &tok).expect("parse interleaved stream");
    assert_eq!(records.len(), 2);

    let r0 = &records[0];
    assert_eq!(r0.line_number, 3);
    assert_eq!(r0.caption.as_deref(), Some("Red warning valve gauge"));
    let expected_cap = tok.encode_text("Red warning valve gauge");
    assert!(!expected_cap.is_empty());
    assert_eq!(r0.caption_tokens, expected_cap);
    assert_eq!(
        r0.block.tokens.len(),
        r0.caption_tokens.len() + r0.vq_tokens.len()
    );
    assert_eq!(&r0.block.tokens[..r0.caption_tokens.len()], &expected_cap[..]);
    assert_eq!(&r0.block.tokens[r0.caption_tokens.len()..], &r0.vq_tokens[..]);

    let r1 = &records[1];
    assert_eq!(r1.line_number, 4);
    assert_eq!(r1.pts_ms, None);
    assert_eq!(r1.caption, None);
    assert!(r1.caption_tokens.is_empty());
    assert_eq!(r1.block.tokens, r1.vq_tokens);
}

#[test]
fn fail_closed_out_of_range_slot_codebook_and_codes() {
    let tok = O200kTokenizer::new();

    // External VQ slot_id >= 80 rejected.
    let err_slot = parse_vq_ndjson_stream(
        r#"{"encoder":"titok","modality":"image","slot_id":80,"codes":[1,2]}"#,
        &tok,
    )
    .unwrap_err();
    assert_eq!(
        err_slot,
        VqNdjsonError::SlotIdOutOfRange {
            line: 1,
            slot_id: 80,
            max_slot_exclusive: EXTERNAL_VQ_DEFAULT_SLOTS as u16,
        }
    );

    // External VQ code > 65535 rejected.
    let err_ext_code = parse_vq_ndjson_stream(
        r#"{"encoder":"vqgan","modality":"image","slot_id":1,"codes":[10,65536]}"#,
        &tok,
    )
    .unwrap_err();
    assert_eq!(
        err_ext_code,
        VqNdjsonError::CodeOutOfRange {
            line: 1,
            index: 1,
            code: 65_536,
            max_code_inclusive: u16::MAX as u32,
        }
    );

    // RVQ codebook_idx > 127 rejected.
    let err_cb = parse_vq_ndjson_stream(
        r#"{"encoder":"encodec","modality":"audio","codebook_idx":128,"codes":[10]}"#,
        &tok,
    )
    .unwrap_err();
    assert_eq!(
        err_cb,
        VqNdjsonError::CodebookIdxOutOfRange {
            line: 1,
            codebook_idx: 128,
            max_codebook_inclusive: DEFAULT_RVQ_CODEBOOK_MAX as u16,
        }
    );

    // RVQ code > 16383 rejected.
    let err_rvq_code = parse_vq_ndjson_stream(
        r#"{"encoder":"mimi","modality":"audio","codebook_idx":0,"codes":[100,16384]}"#,
        &tok,
    )
    .unwrap_err();
    assert_eq!(
        err_rvq_code,
        VqNdjsonError::CodeOutOfRange {
            line: 1,
            index: 1,
            code: 16_384,
            max_code_inclusive: DEFAULT_RVQ_CODE_MAX as u32,
        }
    );

    // Custom projector range check fails closed too.
    let rec = parse_vq_ndjson_line(
        r#"{"encoder":"titok","modality":"image","slot_id":0,"codes":[5000]}"#,
        5,
    )
    .unwrap();
    assert!(project_vq_record(&rec, 5).is_ok());
    let small_proj = ExternalVqProjector::new(4, 1024).unwrap();
    assert!(matches!(
        project_vq_record_with_projectors(&rec, 5, Some(small_proj), None),
        Err(VqNdjsonError::CodeOutOfRange {
            line: 5,
            index: 0,
            code: 5000,
            ..
        })
    ));
}

#[test]
fn fail_closed_malformed_json_schema_and_dos_limits() {
    let tok = O200kTokenizer::new();

    // Malformed JSON cases.
    let malformed_cases = [
        r#"not json"#,
        r#"[]"#,
        r#"{"encoder":"titok","modality":"image","slot_id":0,"codes":[1,2,]}"#,
        r#"{"encoder":"titok","modality":"image","slot_id":-1,"codes":[1]}"#,
        r#"{"encoder":"titok","modality":"image","slot_id":1.5,"codes":[1]}"#,
        r#"{"encoder":"titok","modality":"image","slot_id":0,"codes":[1]} trailing"#,
        "{\"encoder\":\"titok\",\"modality\":\"image\",\"slot_id\":0,\"caption\":\"bad\x01ctrl\",\"codes\":[1]}",
        r#"{"encoder":"titok","modality":"image","slot_id":0,"codes":[1"#,
    ];
    for bad in malformed_cases {
        let err = parse_vq_ndjson_stream(bad, &tok).unwrap_err();
        assert!(
            matches!(err, VqNdjsonError::MalformedJson { line: 1, .. }),
            "expected MalformedJson for `{bad}`, got {err:?}"
        );
    }

    // Unknown field, duplicate field, missing field, empty codes, mismatch.
    assert!(matches!(
        parse_vq_ndjson_stream(
            r#"{"encoder":"titok","modality":"image","slot_id":0,"extra":1,"codes":[1]}"#,
            &tok
        ),
        Err(VqNdjsonError::UnknownField { line: 1, .. })
    ));
    assert!(matches!(
        parse_vq_ndjson_stream(
            r#"{"encoder":"titok","encoder":"titok","modality":"image","slot_id":0,"codes":[1]}"#,
            &tok
        ),
        Err(VqNdjsonError::DuplicateField {
            line: 1,
            field: "encoder"
        })
    ));
    assert!(matches!(
        parse_vq_ndjson_stream(
            r#"{"encoder":"titok","modality":"image","codes":[1]}"#,
            &tok
        ),
        Err(VqNdjsonError::MissingField {
            line: 1,
            field: "slot_id"
        })
    ));
    assert!(matches!(
        parse_vq_ndjson_stream(
            r#"{"encoder":"encodec","modality":"audio","codes":[1]}"#,
            &tok
        ),
        Err(VqNdjsonError::MissingField {
            line: 1,
            field: "codebook_idx"
        })
    ));
    assert!(matches!(
        parse_vq_ndjson_stream(
            r#"{"encoder":"titok","modality":"image","slot_id":0,"codes":[]}"#,
            &tok
        ),
        Err(VqNdjsonError::EmptyCodes { line: 1 })
    ));
    assert!(matches!(
        parse_vq_ndjson_stream(
            r#"{"encoder":"unknown_vq","modality":"image","slot_id":0,"codes":[1]}"#,
            &tok
        ),
        Err(VqNdjsonError::UnsupportedEncoder { line: 1, .. })
    ));
    assert!(matches!(
        parse_vq_ndjson_stream(
            r#"{"encoder":"titok","modality":"text","slot_id":0,"codes":[1]}"#,
            &tok
        ),
        Err(VqNdjsonError::UnsupportedModality { line: 1, .. })
    ));
    assert!(matches!(
        parse_vq_ndjson_stream(
            r#"{"encoder":"encodec","modality":"image","codebook_idx":0,"codes":[1]}"#,
            &tok
        ),
        Err(VqNdjsonError::EncoderModalityMismatch {
            line: 1,
            encoder: VqEncoder::EnCodec,
            modality: VqModality::Image,
        })
    ));

    // Oversized line rejected fail-closed (> MAX_NDJSON_LINE_BYTES).
    let oversized_caption = "A".repeat(MAX_NDJSON_LINE_BYTES + 16);
    let oversized_line = format!(
        r#"{{"encoder":"titok","modality":"image","slot_id":0,"caption":"{oversized_caption}","codes":[1]}}"#
    );
    let err_len = parse_vq_ndjson_stream(&oversized_line, &tok).unwrap_err();
    assert!(matches!(
        err_len,
        VqNdjsonError::LineTooLong {
            line: 1,
            max_bytes: MAX_NDJSON_LINE_BYTES,
            ..
        }
    ));

    // Oversized codes array rejected fail-closed (> MAX_VQ_CODES_PER_RECORD).
    let mut many_codes = String::from(r#"{"encoder":"titok","modality":"image","slot_id":0,"codes":["#);
    for i in 0..=MAX_VQ_CODES_PER_RECORD {
        if i > 0 {
            many_codes.push(',');
        }
        many_codes.push('1');
    }
    many_codes.push_str("]}");
    assert!(
        many_codes.len() <= MAX_NDJSON_LINE_BYTES,
        "test fixture must trigger TooManyCodes before LineTooLong"
    );
    let err_codes = parse_vq_ndjson_stream(&many_codes, &tok).unwrap_err();
    assert_eq!(
        err_codes,
        VqNdjsonError::TooManyCodes {
            line: 1,
            count: MAX_VQ_CODES_PER_RECORD + 1,
            max_codes: MAX_VQ_CODES_PER_RECORD,
        }
    );
}

#[test]
fn bpack_v2_compilation_and_cross_modal_wand_retrieval() {
    let tok = O200kTokenizer::new();
    let stream = concat!(
        r#"{"encoder":"titok","modality":"image","slot_id":1,"pts_ms":100,"caption":"Thermal camera red furnace hotspot","codes":[501,502,503,504]}"#,
        "\n",
        r#"{"encoder":"vqgan","modality":"video","slot_id":2,"pts_ms":200,"caption":"Blue coolant pipe steady flow","codes":[901,902,903]}"#,
        "\n",
        r#"{"encoder":"encodec","modality":"audio","codebook_idx":0,"pts_ms":300,"caption":"Turbine siren alarm spike","codes":[3100,3101,3102]}"#,
        "\n",
        r#"{"encoder":"mimi","modality":"audio","codebook_idx":3,"pts_ms":400,"caption":"Quiet ambient server hum","codes":[7200,7201]}"#,
        "\n",
    );

    let records = parse_vq_ndjson_stream(stream, &tok).expect("parse multimodal VQ NDJSON");
    assert_eq!(records.len(), 4);

    let mut store = Store::new();
    let mut index = Index::new();
    for (i, rec) in records.iter().enumerate() {
        let fact = rec.to_fact((i as u64) + 1000, "p17_vq_ndjson", 20_805);
        index.add(&fact);
        store.insert(fact);
    }

    let bpack_bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let pack = Bpack::from_bytes(bpack_bytes).expect("open compiled .bpack v2");
    assert!(pack.is_u24_arena(), "VQ records must compile into u24 .bpack v2 arena");
    assert_eq!(pack.num_facts(), 4);

    // 1. Cross-modal Block-Max WAND query on ExternalVqSlots (TiTok slot 1).
    let titok_query = [
        EXT_VQ_START,
        pack_external_vq(1, 501).unwrap(),
        pack_external_vq(1, 503).unwrap(),
        EXT_VQ_END,
    ];
    let (ext_hits, _) = pack.search_cross_modal_wand(
        &titok_query,
        Some(ModalityPlane::ExternalVqSlots),
        None,
        None,
        5,
    );
    assert_eq!(ext_hits.len(), 1);
    assert_eq!(ext_hits[0].fact_id, 1000);
    assert_eq!(pack.fact_tokens(ext_hits[0].dense_id), records[0].block.tokens);

    // 2. Cross-modal Block-Max WAND query on AudioRvq (EnCodec codebook 0).
    let encodec_query = [
        AUDIO_START,
        pack_rvq_default(0, 3100).unwrap(),
        pack_rvq_default(0, 3102).unwrap(),
        AUDIO_END,
    ];
    let (rvq_hits, _) = pack.search_cross_modal_wand(
        &encodec_query,
        Some(ModalityPlane::AudioRvq),
        None,
        None,
        5,
    );
    assert_eq!(rvq_hits.len(), 1);
    assert_eq!(rvq_hits[0].fact_id, 1002);
    assert_eq!(pack.fact_tokens(rvq_hits[0].dense_id), records[2].block.tokens);

    // 3. Cross-modal Block-Max WAND query on Mimi codebook 3.
    let mimi_query = [pack_rvq_default(3, 7200).unwrap()];
    let (mimi_hits, _) = pack.search_cross_modal_wand(
        &mimi_query,
        Some(ModalityPlane::AudioRvq),
        None,
        None,
        5,
    );
    assert_eq!(mimi_hits.len(), 1);
    assert_eq!(mimi_hits[0].fact_id, 1003);

    // 4. Text BPE caption query over the same interleaved .bpack v2 shard.
    let text_query = tok.encode_text("coolant pipe");
    let (text_hits, _) = pack.search_cross_modal_wand(
        &text_query,
        Some(ModalityPlane::TextBpe),
        None,
        None,
        5,
    );
    assert!(!text_hits.is_empty());
    assert_eq!(text_hits[0].fact_id, 1001);
}


/// Deterministic 1-byte-per-token test tokenizer for exact `.bpack` block-cap boundary testing.
struct ByteLevelTestTokenizer;

impl Tokenizer for ByteLevelTestTokenizer {
    fn id(&self) -> &str {
        "test-byte-level:v1"
    }

    fn encode_fact(&self, text: &str) -> TokenBlock {
        TokenBlock {
            tokens: self.encode_text(text),
        }
    }

    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        text.bytes().map(|b| b as TokenId).collect()
    }

    fn decode(&self, tokens: &[TokenId]) -> String {
        let bytes: Vec<u8> = tokens.iter().map(|&t| (t & 0xFF) as u8).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn delimiter(&self) -> TokenId {
        255
    }
}

#[test]
fn regression_135_1_rejects_combined_block_exceeding_u16_max_fail_closed() {
    let byte_tok = ByteLevelTestTokenizer;
    // 1 VQ code + 2 framing tokens (EXT_VQ_START / EXT_VQ_END) = 3 vq_tokens.
    // Exact boundary: 65,532 caption tokens + 3 vq_tokens = 65,535 (u16::MAX) must succeed.
    let exact_cap = "a".repeat(MAX_BPACK_BLOCK_TOKENS - 3);
    let ok_line = format!(
        r#"{{"encoder":"titok","modality":"image","slot_id":0,"caption":"{exact_cap}","codes":[42]}}"#
    );
    assert!(ok_line.len() <= MAX_NDJSON_LINE_BYTES);
    let ok_recs = parse_vq_ndjson_stream(&ok_line, &byte_tok)
        .expect("exact u16::MAX block length must succeed");
    assert_eq!(ok_recs.len(), 1);
    assert_eq!(ok_recs[0].block.tokens.len(), MAX_BPACK_BLOCK_TOKENS);

    // One token over u16::MAX (65,533 caption tokens + 3 vq_tokens = 65,536) on line 2 must fail closed.
    let over_cap = "a".repeat(MAX_BPACK_BLOCK_TOKENS - 2);
    let stream = format!(
        "{}\n{{\"encoder\":\"titok\",\"modality\":\"image\",\"slot_id\":0,\"caption\":\"{over_cap}\",\"codes\":[42]}}\n",
        r#"{"encoder":"titok","modality":"image","slot_id":0,"codes":[1]}"#,
    );
    let err = parse_vq_ndjson_stream(&stream, &byte_tok)
        .expect_err("combined block > u16::MAX must fail closed");
    assert_eq!(
        err,
        VqNdjsonError::BlockTooLong {
            line: 2,
            tokens: MAX_BPACK_BLOCK_TOKENS + 1,
            max_tokens: MAX_BPACK_BLOCK_TOKENS,
        }
    );
}

#[test]
fn regression_135_2_long_mixed_ascii_multibyte_escaped_caption_parses_linearly() {
    let tok = O200kTokenizer::new();
    // Construct a ~150 KiB caption mixing ASCII, Japanese UTF-8, emoji, and JSON escapes.
    let unit = r#"sensor-A42: 温度上昇🔥 \"alert\"\n\u3042\uD83D\uDE00 "#;
    let expected_unit = "sensor-A42: 温度上昇🔥 \"alert\"\nあ😀 ";
    let repeats = 2_000;
    let raw_caption = unit.repeat(repeats);
    let expected_caption = expected_unit.repeat(repeats);
    let line = format!(
        r#"{{"encoder":"titok","modality":"image","slot_id":0,"caption":"{raw_caption}","codes":[1,2,3]}}"#
    );
    assert!(
        line.len() > 100_000 && line.len() <= MAX_NDJSON_LINE_BYTES,
        "fixture len {} must be large yet within MAX_NDJSON_LINE_BYTES",
        line.len()
    );

    let start = std::time::Instant::now();
    let parsed = parse_vq_ndjson_line(&line, 1).expect("long mixed caption must parse cleanly");
    let elapsed = start.elapsed();

    assert_eq!(parsed.caption.as_deref(), Some(expected_caption.as_str()));
    assert!(
        elapsed < std::time::Duration::from_secs(2),
        "linear-time JSON string parser took unexpectedly long: {elapsed:?}"
    );

    // Also verify end-to-end stream parse with O200kTokenizer stays fast and accurate.
    let recs = parse_vq_ndjson_stream(&line, &tok).expect("stream parse long mixed caption");
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].caption.as_deref(), Some(expected_caption.as_str()));
}

#[test]
fn regression_135_3_fact_provenance_byte_offsets_and_bpack_verbatim_excerpt() {
    let tok = O200kTokenizer::new();
    let line1 = r#"{"encoder":"titok","modality":"image","slot_id":1,"caption":"日本語タイトル🔥","codes":[10,20]}"#;
    let line3 = r#"{"encoder":"vqgan","modality":"video","slot_id":2,"caption":"Second record after blank","codes":[30,40]}"#;
    let line4 = r#"{"encoder":"encodec","modality":"audio","codebook_idx":0,"caption":"Third record CRLF","codes":[50,60]}"#;
    let stream = format!("{line1}\n   \n{line3}\r\n{line4}\n");

    let records = parse_vq_ndjson_stream(&stream, &tok).expect("parse NDJSON stream");
    assert_eq!(records.len(), 3);

    // Verify exact byte offsets match the original NDJSON lines in `stream`.
    assert_eq!(
        &stream[records[0].line_start_byte..records[0].line_end_byte],
        line1
    );
    assert_eq!(
        &stream[records[1].line_start_byte..records[1].line_end_byte],
        line3
    );
    assert_eq!(
        &stream[records[2].line_start_byte..records[2].line_end_byte],
        line4
    );

    // Compile to .bpack v2 and verify Bpack::verbatim_excerpt returns each exact NDJSON line.
    let mut store = Store::new();
    let mut index = Index::new();
    for (i, rec) in records.iter().enumerate() {
        let fact = rec.to_fact((i as u64) + 500, "p17_ndjson_excerpt", 20_805);
        assert_eq!(fact.source.span, (rec.line_start_byte, rec.line_end_byte));
        index.add(&fact);
        store.insert(fact);
    }

    let bpack_bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let pack = Bpack::from_bytes(bpack_bytes).expect("open compiled .bpack v2");
    assert_eq!(pack.num_facts(), 3);

    let expected_lines = [line1, line3, line4];
    for (dense_id, expected) in expected_lines.iter().enumerate() {
        let excerpt = pack
            .verbatim_excerpt(dense_id as u32, &stream)
            .expect("verbatim_excerpt must return Some for valid NDJSON span");
        assert_eq!(excerpt, *expected);
    }
}
