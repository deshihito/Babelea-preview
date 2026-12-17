//! Phase 17 (`#131`) integration tests for MCP / JSON-RPC 2.0 multimodal tools
//! (`babelea::serve::media_rpc`) wired into `sigma_rpc` and `handle_rpc_line`:
//! - `babelea_ingest_media` (`image_rgb`, `audio_pcm`, `vq_tokens`, `.bsrc` BSRM storage)
//! - `babelea_query_media` (`wand` and `bfmi` modes, modality tags, `.bproof` verification)
//! - `babelea_get_media_meta` (`BSRM` metadata, `TAG_EXT_SPAN_LEN` 64-bit safety, no raw dump)
//! - Strict path confinement, symlink rejection, unbound engine rejection, and size bounds.

use babelea::bpack::{compile_to_bytes, write_bpack, Bpack, BsrcStore, BuildOptions};
use babelea::fact::{Fact, FactKind, SourceRef, TokenBlock};
use babelea::index::Index;
use babelea::ingest::{ingest_raw_facts, RawFact};
use babelea::overlay::OverlayEngine;
use babelea::serve::bproof::{hex_encode, BproofCertificate, BproofIssueParams, BproofSpanInput, BsrcMerkleTree, TRUST_TIER_L2_VERIFIED};
use babelea::serve::media_rpc::{
    handle_media_rpc_method, media_tool_schemas, MAX_AUDIO_FRAME_LEN, MAX_MEDIA_CAPTION_BYTES,
    MAX_MEDIA_IMAGE_DIM, MAX_MEDIA_VQ_TOKENS, MAX_PCM_FRAMES, MIN_AUDIO_FRAME_LEN,
    MIN_AUDIO_HOP_LEN,
};
use babelea::serve::sigma_rpc::handle_sigma_rpc_method;
use babelea::serve::{handle_rpc_line, parse_json, JsonVal};
use babelea::store::Store;
use babelea::tokenizer::multimodal::{
    encode_bsrc_media_anchor, BSRC_MEDIA_REF, IMG_END, IMG_START,
};
use babelea::tokenizer::O200kTokenizer;
use std::path::{Path, PathBuf};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "babelea_p17_media_rpc_{}_{}",
        tag,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn create_bound_engine(dir: &Path, name: &str) -> (OverlayEngine, PathBuf) {
    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();
    let stmt = "Baseline anchor fact for Phase 17 multimodal MCP server.";
    let _ = ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[RawFact {
            statement: stmt.to_string(),
            source_span: (0, stmt.len()),
            aliases: vec![],
            title: Some("seed".to_string()),
            ..Default::default()
        }],
        "seed",
        20_800,
    );
    let bpack_path = dir.join(name);
    write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    let engine = OverlayEngine::open(&bpack_path, None).unwrap();
    (engine, bpack_path)
}

fn create_empty_bound_engine(dir: &Path, name: &str) -> (OverlayEngine, PathBuf) {
    let tok = O200kTokenizer::new();
    let store = Store::new();
    let index = Index::new();
    let bpack_path = dir.join(name);
    write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    let engine = OverlayEngine::open(&bpack_path, None).unwrap();
    (engine, bpack_path)
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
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

#[test]
fn p17_10_ingest_query_wand_bfmi_and_bproof_e2e_across_all_modalities() {
    let dir = temp_test_dir("e2e");
    let tok = O200kTokenizer::new();
    let (mut engine, _media_pack) = create_empty_bound_engine(&dir, "media.bpack");

    // 1. Ingest image_rgb (8x8 bright red patch) via tools/call with hex payload & BSRM .bsrc storage.
    let mut red_rgb = Vec::with_capacity(8 * 8 * 3);
    for _ in 0..64 {
        red_rgb.extend_from_slice(&[240, 20, 20]);
    }
    let red_hex = hex_encode(&red_rgb);
    let ingest_img_req = format!(
        r#"{{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{{"name":"babelea_ingest_media","arguments":{{"pack_path":"media.bpack","modality":"image_rgb","caption":"red thermal alert panel","width":8,"height":8,"payload_hex":"{red_hex}","store_bsrc":true,"build_bfmi":true}}}}}}"#
    );
    let img_resp = parse_json(&handle_rpc_line(&mut engine, &tok, &ingest_img_req).unwrap()).unwrap();
    let img_sc = img_resp
        .get("result")
        .and_then(|r| r.get("structuredContent"))
        .expect("structuredContent for image_rgb ingest");
    assert_eq!(img_sc.get("num_facts").and_then(JsonVal::as_u64), Some(1));
    assert!(img_sc.get("num_tokens").and_then(JsonVal::as_u64).unwrap() >= 3);
    assert_eq!(img_sc.get("u24_arena").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(img_sc.get("bsrc_stored").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(
        img_sc
            .get("bsrc_span")
            .and_then(|s| s.get("byte_len"))
            .and_then(JsonVal::as_u64),
        Some(192)
    );
    assert_eq!(
        img_sc
            .get("bsrc_merkle_root_hex")
            .and_then(JsonVal::as_str)
            .map(str::len),
        Some(64)
    );

    // 2. Append audio_pcm (sine-like alternating PCM wave) via direct JSON-RPC method using base64.
    let pcm_samples: Vec<i16> = (0..256)
        .map(|i| if (i / 8) % 2 == 0 { 14_000 } else { -14_000 })
        .collect();
    let mut pcm_bytes = Vec::with_capacity(pcm_samples.len() * 2);
    for &s in &pcm_samples {
        pcm_bytes.extend_from_slice(&s.to_le_bytes());
    }
    let pcm_b64 = encode_base64(&pcm_bytes);
    let ingest_aud_req = format!(
        r#"{{"jsonrpc":"2.0","id":11,"method":"babelea/ingest_media","params":{{"pack_path":"media.bpack","modality":"audio_pcm","caption":"siren alarm waveform","payload_base64":"{pcm_b64}","store_bsrc":true,"build_bfmi":true}}}}"#
    );
    let aud_resp = parse_json(&handle_rpc_line(&mut engine, &tok, &ingest_aud_req).unwrap()).unwrap();
    let aud_res = aud_resp.get("result").expect("result for audio_pcm ingest");
    assert_eq!(aud_res.get("num_facts").and_then(JsonVal::as_u64), Some(2));
    assert_eq!(aud_res.get("u24_arena").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(aud_res.get("bsrc_stored").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(
        aud_res
            .get("bsrc_span")
            .and_then(|s| s.get("start"))
            .and_then(JsonVal::as_u64),
        Some(192)
    );

    // 3. Append vq_tokens via sigma_rpc::handle_sigma_rpc_method delegation.
    let vq_args = parse_json(
        r#"{"pack_path":"media.bpack","modality":"vq_tokens","caption":"titok clip tokens","tokens":[101,202,303,404],"vq_slot":2,"store_bsrc":true,"build_bfmi":true}"#,
    )
    .unwrap();
    let vq_res = handle_sigma_rpc_method(&mut engine, &tok, "babelea_ingest_media", &vq_args)
        .expect("vq_tokens ingest");
    assert_eq!(vq_res.get("num_facts").and_then(JsonVal::as_u64), Some(3));
    assert_eq!(vq_res.get("u24_arena").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(vq_res.get("bsrc_stored").and_then(JsonVal::as_bool), Some(true));

    // 4. Query via WAND with image_rgb payload + include_bproof: true.
    let query_wand_req = format!(
        r#"{{"jsonrpc":"2.0","id":12,"method":"babelea/query_media","params":{{"pack_path":"media.bpack","modality":"image_rgb","width":8,"height":8,"payload_hex":"{red_hex}","mode":"wand","plane_filter":"visual","top_k":5,"include_bproof":true}}}}"#
    );
    let wand_resp = parse_json(&handle_rpc_line(&mut engine, &tok, &query_wand_req).unwrap()).unwrap();
    let wand_res = wand_resp.get("result").expect("WAND query result");
    assert_eq!(wand_res.get("mode").and_then(JsonVal::as_str), Some("wand"));
    let wand_hits = wand_res.get("hits").and_then(JsonVal::as_arr).unwrap();
    assert_eq!(wand_hits.len(), 1);
    let tags = wand_hits[0]
        .get("modality_tags")
        .and_then(JsonVal::as_arr)
        .unwrap();
    assert!(tags
        .iter()
        .any(|t| t.as_str() == Some("visual_spatial")));

    let bproof = wand_res.get("bproof").expect("bproof object");
    assert_eq!(bproof.get("valid").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(
        bproof.get("verified_spans").and_then(JsonVal::as_u64),
        Some(1)
    );
    assert_eq!(
        bproof.get("digest_hex").and_then(JsonVal::as_str).map(str::len),
        Some(64)
    );

    // 5. Query via BFMI exact u24 subsequence search for VQ tokens.
    let query_bfmi_req = r#"{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"babelea_query_media","arguments":{"pack_path":"media.bpack","modality":"vq_tokens","tokens":[101,202,303,404],"vq_slot":2,"mode":"bfmi","top_k":5}}}"#;
    let bfmi_resp = parse_json(&handle_rpc_line(&mut engine, &tok, query_bfmi_req).unwrap()).unwrap();
    let bfmi_sc = bfmi_resp
        .get("result")
        .and_then(|r| r.get("structuredContent"))
        .expect("BFMI structuredContent");
    assert_eq!(bfmi_sc.get("mode").and_then(JsonVal::as_str), Some("bfmi"));
    let bfmi_hits = bfmi_sc.get("hits").and_then(JsonVal::as_arr).unwrap();
    assert_eq!(bfmi_hits.len(), 1);
    let bfmi_tags = bfmi_hits[0]
        .get("modality_tags")
        .and_then(JsonVal::as_arr)
        .unwrap();
    assert!(bfmi_tags
        .iter()
        .any(|t| t.as_str() == Some("external_vq_slots")));

    // 6. Query audio_pcm via WAND using pcm_samples array.
    let query_aud_args = parse_json(&format!(
        r#"{{"pack_path":"media.bpack","modality":"audio_pcm","pcm_samples":{:?},"mode":"wand","plane_filter":"audio","top_k":3}}"#,
        pcm_samples
    ))
    .unwrap();
    let aud_query_res =
        handle_media_rpc_method(&mut engine, &tok, "babelea_query_media", &query_aud_args)
            .expect("audio WAND query");
    let aud_hits = aud_query_res.get("hits").and_then(JsonVal::as_arr).unwrap();
    assert_eq!(aud_hits.len(), 1);
    assert!(aud_hits[0]
        .get("modality_tags")
        .and_then(JsonVal::as_arr)
        .unwrap()
        .iter()
        .any(|t| t.as_str() == Some("audio_rvq")));

    // 7. Inspect media metadata via babelea_get_media_meta (no raw binary dump).
    let img_dense_id = wand_hits[0]
        .get("dense_id")
        .and_then(JsonVal::as_u64)
        .unwrap();
    let meta_req = format!(
        r#"{{"jsonrpc":"2.0","id":14,"method":"babelea/get_media_meta","params":{{"pack_path":"media.bpack","fact_dense_id":{img_dense_id}}}}}"#
    );
    let meta_resp = parse_json(&handle_rpc_line(&mut engine, &tok, &meta_req).unwrap()).unwrap();
    let meta_res = meta_resp.get("result").expect("media meta result");
    assert_eq!(
        meta_res.get("is_binary_media").and_then(JsonVal::as_bool),
        Some(true)
    );
    assert_eq!(
        meta_res.get("bsrc_magic").and_then(JsonVal::as_str),
        Some("BSRM")
    );
    assert_eq!(
        meta_res.get("byte_offset").and_then(JsonVal::as_u64),
        Some(0)
    );
    assert_eq!(
        meta_res.get("byte_len").and_then(JsonVal::as_u64),
        Some(192)
    );
    assert_eq!(
        meta_res.get("span_resolvable").and_then(JsonVal::as_bool),
        Some(true)
    );
    assert_eq!(
        meta_res.get("span_len_safe_64bit").and_then(JsonVal::as_bool),
        Some(true)
    );
    assert_eq!(
        meta_res.get("ext_span_len_64").and_then(JsonVal::as_bool),
        Some(false)
    );
    assert!(meta_res
        .get("num_media_anchors")
        .and_then(JsonVal::as_u64)
        .unwrap()
        >= 1);
    assert!(meta_res.get("raw_bytes").is_none());
    assert!(meta_res.get("raw_payload").is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn p17_10_get_media_meta_handles_oversized_16mib_tag_ext_span_len_safely() {
    let dir = temp_test_dir("ext_span_64");
    let tok = O200kTokenizer::new();
    let (mut engine, _seed_pack) = create_bound_engine(&dir, "seed.bpack");

    let media_len = 16 * 1024 * 1024 + 1_234; // > 24-bit 0xFF_FFFF
    let mut big_blob = vec![0x5Au8; media_len];
    big_blob[0] = 0xDE;
    big_blob[media_len - 1] = 0xEF;

    let big_pack_path = dir.join("big_media.bpack");
    let big_bsrc_path = dir.join("big_media.bsrc");
    BsrcStore::write_media(&big_bsrc_path, &big_blob).unwrap();

    let fact = Fact {
        id: 777_001,
        surface_tokens: vec![
            IMG_START,
            BSRC_MEDIA_REF,
            encode_bsrc_media_anchor(0).unwrap(),
            IMG_END,
        ],
        block: TokenBlock {
            tokens: vec![
                IMG_START,
                BSRC_MEDIA_REF,
                encode_bsrc_media_anchor(0).unwrap(),
                IMG_END,
            ],
        },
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
            pack: "big_media".to_string(),
            span: (0, media_len),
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
    };
    let mut store = Store::new();
    let mut index = Index::new();
    index.add(&fact);
    store.insert(fact);
    let pack_bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    std::fs::write(&big_pack_path, &pack_bytes).unwrap();

    let meta_args = parse_json(r#"{"pack_path":"big_media.bpack","fact_dense_id":0}"#).unwrap();
    let meta = handle_media_rpc_method(&mut engine, &tok, "babelea_get_media_meta", &meta_args)
        .expect("meta for 16MiB+ span");
    assert_eq!(meta.get("is_binary_media").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(meta.get("byte_offset").and_then(JsonVal::as_u64), Some(0));
    assert_eq!(
        meta.get("byte_len").and_then(JsonVal::as_u64),
        Some(media_len as u64)
    );
    assert_eq!(meta.get("ext_span_len_64").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(
        meta.get("span_len_safe_64bit").and_then(JsonVal::as_bool),
        Some(true)
    );
    assert_eq!(meta.get("span_resolvable").and_then(JsonVal::as_bool), Some(true));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn p17_10_bproof_tamper_detection_in_query_media() {
    let dir = temp_test_dir("bproof_tamper");
    let tok = O200kTokenizer::new();
    let (mut engine, _verified_pack) = create_empty_bound_engine(&dir, "verified.bpack");

    let mut blue_rgb = Vec::with_capacity(8 * 8 * 3);
    for _ in 0..64 {
        blue_rgb.extend_from_slice(&[20, 40, 240]);
    }
    let blue_hex = hex_encode(&blue_rgb);

    let ingest_args = parse_json(&format!(
        r#"{{"pack_path":"verified.bpack","modality":"image_rgb","width":8,"height":8,"payload_hex":"{blue_hex}","store_bsrc":true}}"#
    ))
    .unwrap();
    let _ = handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &ingest_args)
        .expect("ingest verified.bpack");

    // Issue a valid .bproof file into the bound directory.
    let bsrc = BsrcStore::open(&dir.join("verified.bsrc")).unwrap();
    let tree = BsrcMerkleTree::build(bsrc.raw_bytes());
    let pack = Bpack::open(&dir.join("verified.bpack")).unwrap();
    let fid = pack.fact_meta_v2(0).unwrap().fact_id_hash;
    let cert = BproofCertificate::issue(
        &tree,
        BproofIssueParams {
            manifest_gen: engine.manifest_generation(),
            as_of_day: 20_804,
            modality: 1,
            conformal_alpha_q8: 13,
            min_trust_tier: TRUST_TIER_L2_VERIFIED,
            unsat_checked: true,
        },
        &[BproofSpanInput {
            fact_id: fid,
            byte_start: 0,
            byte_len: blue_rgb.len(),
            trust_tier: TRUST_TIER_L2_VERIFIED,
        }],
    )
    .unwrap();
    std::fs::write(dir.join("verified.bproof"), cert.to_bytes()).unwrap();

    // Valid verification against intact .bsrc.
    let q_ok = parse_json(&format!(
        r#"{{"pack_path":"verified.bpack","modality":"image_rgb","width":8,"height":8,"payload_hex":"{blue_hex}","bproof_path":"verified.bproof"}}"#
    ))
    .unwrap();
    let ok_res = handle_media_rpc_method(&mut engine, &tok, "babelea_query_media", &q_ok).unwrap();
    assert_eq!(
        ok_res
            .get("bproof")
            .and_then(|b| b.get("valid"))
            .and_then(JsonVal::as_bool),
        Some(true)
    );

    // Tamper with .bsrc payload and rewrite valid BSRM checksum -> Merkle root must fail!
    let mut tampered = blue_rgb.clone();
    tampered[0] ^= 0xFF;
    BsrcStore::write_media(&dir.join("verified.bsrc"), &tampered).unwrap();

    let bad_res = handle_media_rpc_method(&mut engine, &tok, "babelea_query_media", &q_ok).unwrap();
    assert_eq!(
        bad_res
            .get("bproof")
            .and_then(|b| b.get("valid"))
            .and_then(JsonVal::as_bool),
        Some(false)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn p17_10_strict_path_confinement_symlink_and_input_size_bounds() {
    let dir = temp_test_dir("confinement");
    let outside = temp_test_dir("outside");
    let tok = O200kTokenizer::new();
    let (mut engine, seed_pack) = create_bound_engine(&dir, "seed.bpack");

    // 1. Unbound engine must fail closed.
    let mut unbound = OverlayEngine::from_bpack(Bpack::open(&seed_pack).unwrap());
    let unbound_args =
        parse_json(r#"{"pack_path":"media.bpack","modality":"vq_tokens","tokens":[1,2,3]}"#)
            .unwrap();
    assert!(
        handle_media_rpc_method(&mut unbound, &tok, "babelea_ingest_media", &unbound_args).is_err()
    );

    // 2. Traversal, absolute outside path, wrong extension must be rejected across all 3 methods.
    let outside_pack = outside.join("escape.bpack");
    let bad_paths = [
        "../escape.bpack".to_string(),
        "sub/../../escape.bpack".to_string(),
        outside_pack.to_string_lossy().into_owned(),
        "not_a_pack.txt".to_string(),
        "".to_string(),
    ];
    for bad in &bad_paths {
        let escaped = bad.replace('\\', "\\\\");
        let ingest_a = parse_json(&format!(
            r#"{{"pack_path":"{escaped}","modality":"vq_tokens","tokens":[10,20]}}"#
        ))
        .unwrap();
        assert!(
            handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &ingest_a).is_err(),
            "ingest must reject {bad}"
        );
        let query_a = parse_json(&format!(
            r#"{{"pack_path":"{escaped}","query_tokens":[10,20]}}"#
        ))
        .unwrap();
        assert!(
            handle_media_rpc_method(&mut engine, &tok, "babelea_query_media", &query_a).is_err(),
            "query must reject {bad}"
        );
        let meta_a = parse_json(&format!(
            r#"{{"pack_path":"{escaped}","fact_dense_id":0}}"#
        ))
        .unwrap();
        assert!(
            handle_media_rpc_method(&mut engine, &tok, "babelea_get_media_meta", &meta_a).is_err(),
            "meta must reject {bad}"
        );
    }

    // 3. Symlink rejection (Unix).
    #[cfg(unix)]
    {
        let target = outside.join("real.bpack");
        std::fs::copy(&seed_pack, &target).unwrap();
        let sym = dir.join("link.bpack");
        std::os::unix::fs::symlink(&target, &sym).unwrap();
        let sym_args = parse_json(r#"{"pack_path":"link.bpack","fact_dense_id":0}"#).unwrap();
        assert!(
            handle_media_rpc_method(&mut engine, &tok, "babelea_get_media_meta", &sym_args)
                .is_err(),
            "symlink pack_path must be rejected"
        );
    }

    // 4. Input size & validation bounds.
    let huge_caption = "a".repeat(MAX_MEDIA_CAPTION_BYTES + 1);
    let huge_cap_args = parse_json(&format!(
        r#"{{"modality":"vq_tokens","caption":"{huge_caption}","tokens":[1]}}"#
    ))
    .unwrap();
    assert!(handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &huge_cap_args).is_err());

    let over_dim_args = parse_json(&format!(
        r#"{{"modality":"image_rgb","width":{},"height":8,"payload_hex":"00"}}"#,
        MAX_MEDIA_IMAGE_DIM + 1
    ))
    .unwrap();
    assert!(handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &over_dim_args).is_err());

    let too_many_toks: Vec<u32> = (0..=(MAX_MEDIA_VQ_TOKENS as u32)).collect();
    let over_vq_args = parse_json(&format!(
        r#"{{"modality":"vq_tokens","tokens":{:?}}}"#,
        too_many_toks
    ))
    .unwrap();
    assert!(handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &over_vq_args).is_err());

    // Out-of-bounds fact_dense_id.
    let oob_meta = parse_json(r#"{"fact_dense_id":999}"#).unwrap();
    assert!(handle_media_rpc_method(&mut engine, &tok, "babelea_get_media_meta", &oob_meta).is_err());

    // Invalid mode in query_media.
    let bad_mode = parse_json(r#"{"query_tokens":[10],"mode":"invalid_engine"}"#).unwrap();
    assert!(handle_media_rpc_method(&mut engine, &tok, "babelea_query_media", &bad_mode).is_err());

    // Verify media_tool_schemas() exposes all 3 schemas while tools/list stays at 21.
    assert_eq!(media_tool_schemas().len(), 3);
    let list_json = parse_json(
        &handle_rpc_line(
            &mut engine,
            &tok,
            r#"{"jsonrpc":"2.0","id":99,"method":"tools/list"}"#,
        )
        .unwrap(),
    )
    .unwrap();
    let listed = list_json
        .get("result")
        .and_then(|r| r.get("tools"))
        .and_then(JsonVal::as_arr)
        .unwrap();
    assert_eq!(listed.len(), 21);

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&outside);
}


// ---------------------------------------------------------------------------
// Regression tests for PR #137 Devin Review findings (#137.1 - #137.9)
// ---------------------------------------------------------------------------

#[test]
fn regression_137_1_wal_less_overlay_text_facts_preserved_across_media_ingest() {
    let dir = temp_test_dir("reg_137_1");
    let tok = O200kTokenizer::new();
    let (mut engine, _pack) = create_bound_engine(&dir, "main.bpack");

    // Upsert a WAL-less in-memory text fact directly into OverlayEngine.
    let ids = engine
        .upsert_fact(
            &tok,
            "Quantum hyperdrive telemetry calibration frequency is 4321 MHz.",
            "delta",
            None,
            vec![],
            None,
        )
        .expect("WAL-less text upsert");
    assert!(!ids.is_empty());
    assert_eq!(engine.stats().delta_facts, 1);

    // Ingest multimodal media into the bound pack.
    let ingest_args = parse_json(
        r#"{"modality":"vq_tokens","caption":"calibration scope snapshot","tokens":[11,22,33],"store_bsrc":true}"#,
    )
    .unwrap();
    let res = handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &ingest_args)
        .expect("media ingest succeeds");
    assert_eq!(res.get("num_facts").and_then(JsonVal::as_u64), Some(3));

    // Text query on OverlayEngine must still find the WAL-less text fact!
    let (hits, _stats) = engine.search(&tok, "Quantum hyperdrive telemetry 4321 MHz", &[], None, 5);
    assert!(
        hits.iter().any(|h| {
            let txt = engine.hit_text(&tok, h);
            txt.contains("4321 MHz")
        }),
        "WAL-less text fact must survive media ingest; hits: {:?}",
        hits.iter().map(|h| engine.hit_text(&tok, h)).collect::<Vec<_>>()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn regression_137_2_tombstone_bitmap_not_misaligned_on_media_ingest() {
    let dir = temp_test_dir("reg_137_2");
    let tok = O200kTokenizer::new();

    // Create a pack with 2 distinct text facts and a tombstone sidecar.
    let mut store = Store::new();
    let mut index = Index::new();
    let f1 = "Obsolete alpha protocol retired in 2020.";
    let f2 = "Active omega reactor coolant pressure nominal at 918 bar.";
    let _ = ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[
            RawFact {
                statement: f1.to_string(),
                source_span: (0, f1.len()),
                aliases: vec![],
                title: Some("f1".to_string()),
                ..Default::default()
            },
            RawFact {
                statement: f2.to_string(),
                source_span: (0, f2.len()),
                aliases: vec![],
                title: Some("f2".to_string()),
                ..Default::default()
            },
        ],
        "seed",
        20_800,
    );
    let bpack_path = dir.join("tomb.bpack");
    let btomb_path = dir.join("tomb.btomb");
    write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();

    let mut engine = OverlayEngine::open(&bpack_path, Some(&btomb_path)).unwrap();
    let (alpha_hits, _) = engine.search(&tok, "Obsolete alpha protocol retired", &[], None, 5);
    assert_eq!(alpha_hits.len(), 1);
    let dead_id = alpha_hits[0].fact_id;
    assert!(engine.tombstone_fact(dead_id).unwrap());
    engine.save_tombstone(&btomb_path).unwrap();
    assert_eq!(engine.stats().base_dead, 1);

    // Ingest media into the bound pack.
    let ingest_args = parse_json(
        r#"{"modality":"vq_tokens","caption":"reactor thermal image","tokens":[501,502,503],"store_bsrc":true}"#,
    )
    .unwrap();
    let res = handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &ingest_args)
        .expect("media ingest with tombstones succeeds");
    // Dead fact purged -> 1 live text fact + 1 new media fact = 2 facts.
    assert_eq!(res.get("num_facts").and_then(JsonVal::as_u64), Some(2));
    assert_eq!(engine.stats().base_dead, 0);

    // Dead fact must stay gone, surviving text fact must remain live & searchable!
    let (dead_check, _) = engine.search(&tok, "Obsolete alpha protocol retired", &[], None, 5);
    assert!(
        dead_check.iter().all(|h| !engine.hit_text(&tok, h).contains("Obsolete alpha")),
        "tombstoned fact must not resurrect"
    );
    let (live_check, _) = engine.search(&tok, "Active omega reactor coolant 918 bar", &[], None, 5);
    assert!(
        live_check
            .iter()
            .any(|h| engine.hit_text(&tok, h).contains("918 bar")),
        "surviving fact must not be masked by misaligned tombstone"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn regression_137_3_stale_bfmi_invalidated_on_rewrite_and_rejected_on_query() {
    let dir = temp_test_dir("reg_137_3");
    let tok = O200kTokenizer::new();
    let (mut engine, _pack) = create_empty_bound_engine(&dir, "idx.bpack");

    // 1. Ingest with build_bfmi=true.
    let first = parse_json(
        r#"{"modality":"vq_tokens","caption":"first clip","tokens":[10,20,30],"vq_slot":0,"build_bfmi":true}"#,
    )
    .unwrap();
    handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &first).unwrap();
    let bfmi_path = dir.join("idx.bfmi");
    assert!(bfmi_path.is_file());
    let stale_bfmi_bytes = std::fs::read(&bfmi_path).unwrap();

    // 2. Ingest a second fact with build_bfmi=false -> stale sibling .bfmi must be invalidated!
    let second = parse_json(
        r#"{"modality":"vq_tokens","caption":"second clip","tokens":[40,50,60],"vq_slot":0,"build_bfmi":false}"#,
    )
    .unwrap();
    handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &second).unwrap();
    assert!(
        !bfmi_path.exists(),
        "stale sibling .bfmi must be removed when pack is rewritten without build_bfmi=true"
    );

    // 3. Query in bfmi mode without sidecar recompiles on the fly and finds the second clip.
    let q_ok = parse_json(
        r#"{"modality":"vq_tokens","tokens":[40,50,60],"vq_slot":0,"mode":"bfmi","top_k":5}"#,
    )
    .unwrap();
    let q_res = handle_media_rpc_method(&mut engine, &tok, "babelea_query_media", &q_ok).unwrap();
    assert_eq!(q_res.get("hit_count").and_then(JsonVal::as_u64), Some(1));

    // 4. Write the stale .bfmi back to disk -> query_media(mode="bfmi") MUST reject it!
    std::fs::write(&bfmi_path, &stale_bfmi_bytes).unwrap();
    let err = handle_media_rpc_method(&mut engine, &tok, "babelea_query_media", &q_ok)
        .expect_err("stale .bfmi sidecar must be rejected");
    assert!(
        err.contains("stale") || err.contains("mismatch"),
        "expected stale/mismatch error, got: {err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn regression_137_4_conflicting_bsrc_path_rejected_across_all_methods() {
    let dir = temp_test_dir("reg_137_4");
    let tok = O200kTokenizer::new();
    let (mut engine, _pack) = create_empty_bound_engine(&dir, "canon.bpack");

    // Conflicting bsrc_path on ingest must be rejected.
    let bad_ingest = parse_json(
        r#"{"modality":"vq_tokens","tokens":[1,2,3],"store_bsrc":true,"bsrc_path":"other.bsrc"}"#,
    )
    .unwrap();
    assert!(
        handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &bad_ingest).is_err()
    );

    // Canonical bsrc_path (canon.bsrc) succeeds.
    let ok_ingest = parse_json(
        r#"{"modality":"vq_tokens","tokens":[1,2,3],"store_bsrc":true,"bsrc_path":"canon.bsrc"}"#,
    )
    .unwrap();
    handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &ok_ingest).unwrap();

    // Conflicting bsrc_path on query and meta must also be rejected.
    let bad_query = parse_json(
        r#"{"modality":"vq_tokens","tokens":[1,2,3],"include_bproof":true,"bsrc_path":"other.bsrc"}"#,
    )
    .unwrap();
    assert!(
        handle_media_rpc_method(&mut engine, &tok, "babelea_query_media", &bad_query).is_err()
    );

    let bad_meta = parse_json(r#"{"fact_dense_id":0,"bsrc_path":"other.bsrc"}"#).unwrap();
    assert!(
        handle_media_rpc_method(&mut engine, &tok, "babelea_get_media_meta", &bad_meta).is_err()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn regression_137_5_relative_bound_pack_path_not_doubled() {
    let tok = O200kTokenizer::new();
    let rel_dir = PathBuf::from(format!("target/p17_rel_137_5_{}", std::process::id()));
    let rel_sub = rel_dir.join("data");
    let _ = std::fs::remove_dir_all(&rel_dir);
    std::fs::create_dir_all(&rel_sub).unwrap();

    // Cleanup guard so the relative test directory is always removed even on panic.
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _guard = Cleanup(rel_dir.clone());

    let rel_pack = rel_sub.join("main.bpack");
    write_bpack(
        &rel_pack,
        &Store::new(),
        &Index::new(),
        &tok,
        &BuildOptions::default(),
    )
    .unwrap();

    // Open OverlayEngine using the RELATIVE path (e.g. target/p17_rel_.../data/main.bpack).
    let mut engine = OverlayEngine::open(&rel_pack, None).unwrap();

    // Omitting pack_path must resolve to the bound pack without doubling parent dirs!
    let ingest_args = parse_json(
        r#"{"modality":"vq_tokens","caption":"relative path test","tokens":[77,88,99],"store_bsrc":true}"#,
    )
    .unwrap();
    let res = handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &ingest_args)
        .expect("relative bound pack ingest must succeed");
    assert_eq!(res.get("num_facts").and_then(JsonVal::as_u64), Some(1));

    let query_args = parse_json(
        r#"{"modality":"vq_tokens","tokens":[77,88,99],"include_bproof":true}"#,
    )
    .unwrap();
    let q = handle_media_rpc_method(&mut engine, &tok, "babelea_query_media", &query_args)
        .expect("relative bound pack query must succeed");
    assert_eq!(q.get("hit_count").and_then(JsonVal::as_u64), Some(1));

    let meta_args = parse_json(r#"{"fact_dense_id":0}"#).unwrap();
    let m = handle_media_rpc_method(&mut engine, &tok, "babelea_get_media_meta", &meta_args)
        .expect("relative bound pack meta must succeed");
    assert_eq!(m.get("is_binary_media").and_then(JsonVal::as_bool), Some(true));
}

#[test]
fn regression_137_6_and_7_bproof_handles_oversized_spans_zero_hits_and_spanless_hits() {
    let dir = temp_test_dir("reg_137_6_7");
    let tok = O200kTokenizer::new();
    let (mut engine, _pack) = create_empty_bound_engine(&dir, "proof_edge.bpack");

    // 1. Ingest a spanless fact (store_bsrc=false) -> include_bproof: true must NOT fail!
    let spanless_ingest = parse_json(
        r#"{"modality":"vq_tokens","caption":"spanless item","tokens":[301,302,303],"store_bsrc":false}"#,
    )
    .unwrap();
    handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &spanless_ingest).unwrap();

    let q_spanless = parse_json(
        r#"{"modality":"vq_tokens","tokens":[301,302,303],"include_bproof":true}"#,
    )
    .unwrap();
    let res_spanless =
        handle_media_rpc_method(&mut engine, &tok, "babelea_query_media", &q_spanless)
            .expect("include_bproof on spanless hit must not fail");
    assert_eq!(res_spanless.get("hit_count").and_then(JsonVal::as_u64), Some(1));
    assert!(matches!(res_spanless.get("bproof"), Some(JsonVal::Null)));
    assert!(res_spanless.get("bproof_note").and_then(JsonVal::as_str).is_some());

    // 2. 0 hits with include_bproof: true must NOT fail!
    let q_zero = parse_json(
        r#"{"modality":"vq_tokens","tokens":[9991,9992,9993],"include_bproof":true}"#,
    )
    .unwrap();
    let res_zero = handle_media_rpc_method(&mut engine, &tok, "babelea_query_media", &q_zero)
        .expect("include_bproof on 0 hits must not fail");
    assert_eq!(res_zero.get("hit_count").and_then(JsonVal::as_u64), Some(0));
    assert!(matches!(res_zero.get("bproof"), Some(JsonVal::Null)));
    assert!(res_zero.get("bproof_note").and_then(JsonVal::as_str).is_some());

    // 3. Large RGB image > 65,535 bytes (160x160x3 = 76,800 bytes) with store_bsrc=true.
    let big_rgb = vec![120u8; 160 * 160 * 3];
    let big_b64 = encode_base64(&big_rgb);
    let ingest_big = parse_json(&format!(
        r#"{{"modality":"image_rgb","caption":"oversized rgb frame","width":160,"height":160,"payload_base64":"{big_b64}","store_bsrc":true}}"#
    ))
    .unwrap();
    handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &ingest_big)
        .expect("large RGB ingest succeeds");

    // Querying the oversized RGB hit with include_bproof=true must NOT fail; it skips the >65535B span.
    let q_big = parse_json(&format!(
        r#"{{"modality":"image_rgb","width":160,"height":160,"payload_base64":"{big_b64}","plane_filter":"visual","include_bproof":true}}"#
    ))
    .unwrap();
    let res_big = handle_media_rpc_method(&mut engine, &tok, "babelea_query_media", &q_big)
        .expect("include_bproof on >65535B RGB span must not crash");
    assert_eq!(res_big.get("hit_count").and_then(JsonVal::as_u64), Some(1));
    assert!(matches!(res_big.get("bproof"), Some(JsonVal::Null)));
    let skipped = res_big
        .get("bproof_skipped_spans")
        .and_then(JsonVal::as_arr)
        .expect("bproof_skipped_spans array");
    assert_eq!(skipped.len(), 1);
    assert_eq!(
        skipped[0].get("reason").and_then(JsonVal::as_str),
        Some("span_exceeds_bproof_u16_max")
    );
    assert!(res_big.get("bproof_note").and_then(JsonVal::as_str).is_some());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn regression_137_8_sec_refuses_overwriting_sibling_packs_in_bound_dir() {
    let dir = temp_test_dir("reg_137_8");
    let tok = O200kTokenizer::new();
    let (mut engine, _bound_pack) = create_bound_engine(&dir, "writable.bpack");
    let (_sibling_eng, sibling_pack) = create_bound_engine(&dir, "readonly_sibling.bpack");
    let sibling_before = std::fs::read(&sibling_pack).unwrap();

    // Attempting to ingest into a sibling .bpack in the same directory MUST be rejected.
    let attack = parse_json(
        r#"{"pack_path":"readonly_sibling.bpack","modality":"vq_tokens","tokens":[666,777]}"#,
    )
    .unwrap();
    let err = handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &attack)
        .expect_err("must refuse overwriting sibling .bpack");
    assert!(
        err.contains("bound writable"),
        "expected bound writable error, got: {err}"
    );
    assert_eq!(
        std::fs::read(&sibling_pack).unwrap(),
        sibling_before,
        "sibling pack bytes must remain untouched"
    );

    // Attempting to create an arbitrary new sibling .bpack MUST also be rejected.
    let attack_new = parse_json(
        r#"{"pack_path":"rogue_new.bpack","modality":"vq_tokens","tokens":[1,2,3]}"#,
    )
    .unwrap();
    assert!(
        handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &attack_new).is_err()
    );
    assert!(!dir.join("rogue_new.bpack").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn regression_137_9_sec_pcm_encode_dos_bounds_enforced() {
    let dir = temp_test_dir("reg_137_9");
    let tok = O200kTokenizer::new();
    let (mut engine, _pack) = create_empty_bound_engine(&dir, "pcm.bpack");

    // 1. Huge frame_samples > MAX_AUDIO_FRAME_LEN rejected.
    let huge_frame = parse_json(&format!(
        r#"{{"modality":"audio_pcm","pcm_samples":[100,200,300,400],"frame_samples":{},"hop_samples":512}}"#,
        MAX_AUDIO_FRAME_LEN + 1
    ))
    .unwrap();
    assert!(
        handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &huge_frame).is_err()
    );

    // 2. Too-small frame_samples < MIN_AUDIO_FRAME_LEN rejected.
    let tiny_frame = parse_json(&format!(
        r#"{{"modality":"audio_pcm","pcm_samples":[100,200,300,400],"frame_samples":{},"hop_samples":16}}"#,
        MIN_AUDIO_FRAME_LEN - 1
    ))
    .unwrap();
    assert!(
        handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &tiny_frame).is_err()
    );

    // 3. Tiny hop_samples < MIN_AUDIO_HOP_LEN rejected.
    let tiny_hop = parse_json(&format!(
        r#"{{"modality":"audio_pcm","pcm_samples":[100,200,300,400],"frame_len":256,"hop_len":{}}}"#,
        MIN_AUDIO_HOP_LEN - 1
    ))
    .unwrap();
    assert!(
        handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &tiny_hop).is_err()
    );

    // 4. hop_samples < frame_samples / 8 rejected (e.g. frame=4096 -> min_hop=512, hop=64 rejected).
    let extreme_overlap = parse_json(
        r#"{"modality":"audio_pcm","pcm_samples":[100,200,300,400],"frame_samples":4096,"hop_samples":64}"#,
    )
    .unwrap();
    assert!(
        handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &extreme_overlap)
            .is_err()
    );

    // 5. Generated frame count > MAX_PCM_FRAMES rejected before encode_pcm_stream runs.
    // With frame_samples=16, hop_samples=16, (MAX_PCM_FRAMES + 1) * 16 samples -> MAX_PCM_FRAMES + 1 frames.
    let too_many_samples = vec![0u8; (MAX_PCM_FRAMES + 2) * 16 * 2];
    let too_many_b64 = encode_base64(&too_many_samples);
    let dos_frames = parse_json(&format!(
        r#"{{"modality":"audio_pcm","payload_base64":"{too_many_b64}","frame_samples":16,"hop_samples":16}}"#
    ))
    .unwrap();
    let err = handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &dos_frames)
        .expect_err("must reject excessive generated PCM frame count");
    assert!(
        err.contains("frame count"),
        "expected frame count limit error, got: {err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Regression tests for PR #137 Round-2 Devin Review findings (R2.1 - R2.3)
// ---------------------------------------------------------------------------

#[test]
fn regression_137_r2_1_delete_and_reingest_does_not_collide_or_overwrite_existing_fact() {
    let dir = temp_test_dir("reg_137_r2_1");
    let tok = O200kTokenizer::new();
    let bpack_path = dir.join("r2_fid.bpack");
    let btomb_path = dir.join("r2_fid.btomb");
    write_bpack(
        &bpack_path,
        &Store::new(),
        &Index::new(),
        &tok,
        &BuildOptions::default(),
    )
    .unwrap();
    let mut engine = OverlayEngine::open(&bpack_path, Some(&btomb_path)).unwrap();

    // 1. Ingest media A and media B.
    let ingest_a = parse_json(
        r#"{"modality":"vq_tokens","caption":"media A","tokens":[101,102,103],"store_bsrc":false}"#,
    )
    .unwrap();
    let res_a = handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &ingest_a)
        .expect("ingest A");
    let fid_a: u64 = res_a
        .get("fact_id")
        .and_then(JsonVal::as_str)
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(res_a.get("num_facts").and_then(JsonVal::as_u64), Some(1));

    let ingest_b = parse_json(
        r#"{"modality":"vq_tokens","caption":"media B","tokens":[201,202,203],"store_bsrc":false}"#,
    )
    .unwrap();
    let res_b = handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &ingest_b)
        .expect("ingest B");
    let fid_b: u64 = res_b
        .get("fact_id")
        .and_then(JsonVal::as_str)
        .unwrap()
        .parse()
        .unwrap();
    assert_ne!(fid_a, 0, "fact ID A must be non-zero");
    assert_ne!(fid_b, 0, "fact ID B must be non-zero");
    assert_ne!(fid_b, fid_a, "fact IDs A and B must be distinct");
    assert_eq!(res_b.get("num_facts").and_then(JsonVal::as_u64), Some(2));

    // 2. Delete (tombstone) media A so surviving pack count drops back to 1.
    assert!(engine.tombstone_fact(fid_a).unwrap());
    engine.save_tombstone(&btomb_path).unwrap();

    // 3. Re-ingest identical payload/caption to media B: must NOT collide with fid_b or overwrite it!
    let res_c = handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &ingest_b)
        .expect("re-ingest after deletion");
    let fid_c: u64 = res_c
        .get("fact_id")
        .and_then(JsonVal::as_str)
        .unwrap()
        .parse()
        .unwrap();
    assert_ne!(fid_c, 0, "re-ingested fact ID C must be non-zero");
    assert_ne!(
        fid_c, fid_a,
        "new fact ID ({fid_c}) must not reuse tombstoned fact ID ({fid_a})"
    );
    assert_ne!(
        fid_c, fid_b,
        "new fact ID ({fid_c}) must not collide with surviving fact ID ({fid_b})"
    );
    assert_eq!(
        res_c.get("num_facts").and_then(JsonVal::as_u64),
        Some(2),
        "re-ingest must add a new fact rather than overwriting surviving media B"
    );

    // Verify both fid_b and fid_c exist in the resulting .bpack.
    let pack = Bpack::open(&bpack_path).unwrap();
    assert!(pack.contains_fact_id(fid_b), "surviving fid_b must remain intact");
    assert!(pack.contains_fact_id(fid_c), "newly ingested fid_c must exist");

    // 4. Delete the highest fact (fid_c) and ingest media D: must not reuse tombstoned fid_c either.
    assert!(engine.tombstone_fact(fid_c).unwrap());
    engine.save_tombstone(&btomb_path).unwrap();
    let ingest_d = parse_json(
        r#"{"modality":"vq_tokens","caption":"media D","tokens":[301,302,303],"store_bsrc":false}"#,
    )
    .unwrap();
    let res_d = handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &ingest_d)
        .expect("ingest D after deleting highest ID");
    let fid_d: u64 = res_d
        .get("fact_id")
        .and_then(JsonVal::as_str)
        .unwrap()
        .parse()
        .unwrap();
    assert_ne!(fid_d, 0, "fact ID D must be non-zero");
    assert_ne!(
        fid_d, fid_a,
        "new fact ID ({fid_d}) must not collide with prior fact ID ({fid_a})"
    );
    assert_ne!(
        fid_d, fid_b,
        "new fact ID ({fid_d}) must not collide with surviving fact ID ({fid_b})"
    );
    assert_ne!(
        fid_d, fid_c,
        "new fact ID ({fid_d}) must not reuse recently tombstoned fact ID ({fid_c})"
    );
    assert_eq!(res_d.get("num_facts").and_then(JsonVal::as_u64), Some(2));

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn regression_137_r2_2_symlink_bfmi_rejects_before_mutating_bpack_or_bsrc() {
    let dir = temp_test_dir("reg_137_r2_2");
    let outside = temp_test_dir("reg_137_r2_2_out");
    let tok = O200kTokenizer::new();
    let (mut engine, pack_path) = create_bound_engine(&dir, "sym_bfmi.bpack");
    let bpack_before = std::fs::read(&pack_path).unwrap();

    // Place a symlink at sibling sym_bfmi.bfmi pointing outside allowed_root.
    let outside_bfmi = outside.join("escape.bfmi");
    let sym_bfmi = dir.join("sym_bfmi.bfmi");
    std::os::unix::fs::symlink(&outside_bfmi, &sym_bfmi).unwrap();

    // Both build_bfmi=true and build_bfmi=false must reject BEFORE mutating .bpack or .bsrc.
    for build_bfmi in [true, false] {
        let req = parse_json(&format!(
            r#"{{"modality":"vq_tokens","caption":"should fail cleanly","tokens":[11,22,33],"store_bsrc":true,"build_bfmi":{build_bfmi}}}"#
        ))
        .unwrap();
        let err = handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &req)
            .expect_err("symlink .bfmi must be rejected");
        assert!(
            err.contains("symlink"),
            "expected symlink error for build_bfmi={build_bfmi}, got: {err}"
        );
        assert_eq!(
            std::fs::read(&pack_path).unwrap(),
            bpack_before,
            ".bpack must remain completely unmutated when .bfmi path validation fails"
        );
        assert!(
            !dir.join("sym_bfmi.bsrc").exists(),
            ".bsrc must not be written when .bfmi path validation fails"
        );
        assert!(
            !outside_bfmi.exists(),
            "symlink target outside allowed root must never be created"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&outside);
}

#[test]
fn regression_137_r2_3_pcm_exact_frame_count_when_hop_exceeds_frame_len() {
    let dir = temp_test_dir("reg_137_r2_3");
    let tok = O200kTokenizer::new();
    let (mut engine, _pack) = create_empty_bound_engine(&dir, "pcm_hop.bpack");

    // 1. Small hop > frame case: frame_samples=16, hop_samples=32, 32 samples -> exactly 1 frame (3 tokens).
    let small_32 = vec![0u8; 32 * 2];
    let small_b64 = encode_base64(&small_32);
    let req_small = parse_json(&format!(
        r#"{{"modality":"audio_pcm","payload_base64":"{small_b64}","frame_samples":16,"hop_samples":32}}"#
    ))
    .unwrap();
    let res_small =
        handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &req_small)
            .expect("32 samples with frame=16, hop=32 must succeed");
    assert_eq!(
        res_small.get("num_tokens").and_then(JsonVal::as_u64),
        Some(3),
        "AUDIO_START + 1 frame + AUDIO_END = 3 tokens"
    );

    // 2. Boundary case: frame_samples=16, hop_samples=32, MAX_PCM_FRAMES * 32 samples.
    // encode_pcm_stream emits exactly MAX_PCM_FRAMES frames (MAX_PCM_FRAMES + 2 tokens).
    // Previous formula (n - frame).div_ceil(hop) + 1 over-counted this as MAX_PCM_FRAMES + 1 and rejected it!
    let exact_max_bytes = vec![0u8; MAX_PCM_FRAMES * 32 * 2];
    let exact_max_b64 = encode_base64(&exact_max_bytes);
    let req_exact = parse_json(&format!(
        r#"{{"modality":"audio_pcm","payload_base64":"{exact_max_b64}","frame_samples":16,"hop_samples":32}}"#
    ))
    .unwrap();
    let res_exact =
        handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &req_exact)
            .expect("exact MAX_PCM_FRAMES with hop_samples > frame_samples must be accepted");
    assert_eq!(
        res_exact.get("num_tokens").and_then(JsonVal::as_u64),
        Some((MAX_PCM_FRAMES + 2) as u64),
        "AUDIO_START + MAX_PCM_FRAMES frames + AUDIO_END"
    );

    // 3. One sample past the boundary: MAX_PCM_FRAMES * 32 + 1 samples -> MAX_PCM_FRAMES + 1 frames -> rejected!
    let over_max_bytes = vec![0u8; (MAX_PCM_FRAMES * 32 + 1) * 2];
    let over_max_b64 = encode_base64(&over_max_bytes);
    let req_over = parse_json(&format!(
        r#"{{"modality":"audio_pcm","payload_base64":"{over_max_b64}","frame_samples":16,"hop_samples":32}}"#
    ))
    .unwrap();
    let err = handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &req_over)
        .expect_err("MAX_PCM_FRAMES + 1 frames with hop_samples > frame_samples must be rejected");
    assert!(
        err.contains("frame count"),
        "expected frame count limit error, got: {err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
