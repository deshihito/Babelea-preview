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
    handle_media_rpc_method, media_tool_schemas, MAX_MEDIA_CAPTION_BYTES, MAX_MEDIA_IMAGE_DIM,
    MAX_MEDIA_VQ_TOKENS,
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
    let (mut engine, _seed_pack) = create_bound_engine(&dir, "seed.bpack");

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
    let (mut engine, _seed_pack) = create_bound_engine(&dir, "seed.bpack");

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
        r#"{{"pack_path":"m.bpack","modality":"vq_tokens","caption":"{huge_caption}","tokens":[1]}}"#
    ))
    .unwrap();
    assert!(handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &huge_cap_args).is_err());

    let over_dim_args = parse_json(&format!(
        r#"{{"pack_path":"m.bpack","modality":"image_rgb","width":{},"height":8,"payload_hex":"00"}}"#,
        MAX_MEDIA_IMAGE_DIM + 1
    ))
    .unwrap();
    assert!(handle_media_rpc_method(&mut engine, &tok, "babelea_ingest_media", &over_dim_args).is_err());

    let too_many_toks: Vec<u32> = (0..=(MAX_MEDIA_VQ_TOKENS as u32)).collect();
    let over_vq_args = parse_json(&format!(
        r#"{{"pack_path":"m.bpack","modality":"vq_tokens","tokens":{:?}}}"#,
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
