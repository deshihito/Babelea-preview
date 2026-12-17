//! Phase 21 (v0.6.0, Sub-Issue #163) Comprehensive Integration Suite:
//! 1. Zero-allocation C-ABI FFI (`babelea_mtp_graft_propose`, `BabeleaMtpBranch`, 128-bit split
//!    causal masks, null/bounds/invalid-len fail-closed checks, and zero-heap-allocation proof).
//! 2. MCP JSON-RPC 2.0 (`babelea_expand`, `babelea_epoch_compact`, `babelea_draft_graft`) with
//!    strict workspace path confinement (`..`, outside-root, symlinks, unbound engine),
//!    `.bproof` 4 KiB page Merkle verification, MUC contradiction summary, and Biba `L0Staging`
//!    promotion-bypass blocking.
//! 3. CLI subcommands (`babelea compact-dag`, `babelea expand-node`, `babelea draft-bench`)
//!    with `--json` and human-readable outputs.

use babelea::bpack::{write_bpack_with_source, Bpack, BsrcStore, BuildOptions};
use babelea::bsrc_compress::{CompressedBsrcWriter, DEFAULT_BLOCK_SIZE_BYTES};
use babelea::ffi::{
    babelea_draft_handle_free, babelea_draft_handle_new, babelea_draft_handle_push_fact,
    babelea_mtp_graft_propose, verify_greedy_grafted_continuation, BabeleaDraftConfig,
    BabeleaDraftNode, BabeleaMtpBranch, BABELEA_ERR_BUFFER_TOO_SMALL, BABELEA_ERR_INVALID_LEN,
    BABELEA_ERR_NULL_PTR, BABELEA_MAX_TREE_NODES, BABELEA_MTP_BRANCH_MAX_TOKENS,
    BABELEA_MTP_SOURCE_FACT_ORD, BABELEA_OK,
};
use babelea::index::Index;
use babelea::ingest::biba_manifest::TrustTier;
use babelea::ingest::{ingest_raw_facts, RawFact};
use babelea::overlay::OverlayEngine;
use babelea::serve::bproof::hex_decode;
use babelea::serve::infinite_rpc::{handle_infinite_rpc_method, infinite_tool_schemas};
use babelea::serve::{handle_rpc_line, parse_json, JsonVal};
use babelea::store::Store;
use babelea::tokenizer::{O200kTokenizer, Tokenizer};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

// ---------------------------------------------------------------------------
// Thread-local counting allocator to prove 0 heap allocations on FFI hot path
// ---------------------------------------------------------------------------

struct CountingAllocator;

thread_local! {
    static THREAD_TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = THREAD_TRACK_ALLOCS.try_with(|tracking| {
            if tracking.get() {
                let _ = THREAD_ALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
                let _ = THREAD_ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = THREAD_TRACK_ALLOCS.try_with(|tracking| {
            if tracking.get() {
                let _ = THREAD_ALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
                let _ = THREAD_ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_heap_allocations<F: FnOnce() -> R, R>(f: F) -> (R, usize, usize) {
    THREAD_ALLOC_CALLS.with(|c| c.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    THREAD_TRACK_ALLOCS.with(|t| t.set(true));
    let out = f();
    THREAD_TRACK_ALLOCS.with(|t| t.set(false));
    let calls = THREAD_ALLOC_CALLS.with(|c| c.get());
    let bytes = THREAD_ALLOC_BYTES.with(|b| b.get());
    (out, calls, bytes)
}

fn temp_test_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "babelea_p21_w09_{tag}_{}_{}_{}",
        std::process::id(),
        nanos,
        seq
    ));
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn build_fixture_pack_and_bsrc(dir: &Path, stem: &str) -> (PathBuf, PathBuf, String, Vec<u64>) {
    let tok = O200kTokenizer::new();
    let s0 = "Gateway alpha enforces TLS 1.3 on port 8443 with 50 ms timeout.";
    let s1 = "Storage cluster beta persists 4096-byte Merkle pages with FNV-1a checksums.";
    let s2 = "Speculative MTP grafting merges 4-token lookahead branches into 128-bit masks.";
    let full_source = format!("{s0}\n{s1}\n{s2}\n");

    let off0 = 0usize;
    let end0 = s0.len();
    let off1 = end0 + 1;
    let end1 = off1 + s1.len();
    let off2 = end1 + 1;
    let end2 = off2 + s2.len();

    let mut store = Store::new();
    let mut index = Index::new();
    let raws = vec![
        RawFact {
            statement: s0.to_string(),
            source_span: (off0, end0),
            title: Some("net.md".to_string()),
            ..Default::default()
        },
        RawFact {
            statement: s1.to_string(),
            source_span: (off1, end1),
            title: Some("storage.md".to_string()),
            ..Default::default()
        },
        RawFact {
            statement: s2.to_string(),
            source_span: (off2, end2),
            title: Some("mtp.md".to_string()),
            ..Default::default()
        },
    ];
    let fids = ingest_raw_facts(&mut store, &mut index, &tok, &raws, "arch", 20_805);

    let pack_path = dir.join(format!("{stem}.bpack"));
    let bsrc_path = dir.join(format!("{stem}.bsrc"));
    write_bpack_with_source(
        &pack_path,
        &store,
        &index,
        &tok,
        &BuildOptions::default(),
        &full_source,
    )
    .expect("write_bpack_with_source");
    BsrcStore::write(&bsrc_path, &full_source).expect("write .bsrc");
    (pack_path, bsrc_path, full_source, fids)
}

fn assert_valid_128bit_causal_tree(nodes: &[BabeleaDraftNode], lo: &[u64], hi: &[u64]) {
    assert_eq!(nodes.len(), lo.len());
    assert_eq!(nodes.len(), hi.len());
    for i in 0..nodes.len() {
        let n = nodes[i];
        assert_eq!(n.reserved, 0);
        assert!(n.support_count >= 1);
        let mask = (lo[i] as u128) | ((hi[i] as u128) << 64);
        let self_bit = 1u128 << i;
        if n.parent < 0 {
            assert_eq!(n.parent, -1);
            assert_eq!(n.depth, 1);
            assert_eq!(
                mask, self_bit,
                "root child {i} mask must contain only self bit"
            );
        } else {
            let p = n.parent as usize;
            assert!(
                p < i,
                "topological order violated at node {i}: parent {p} >= {i}"
            );
            assert_eq!(n.depth, nodes[p].depth + 1);
            let pmask = (lo[p] as u128) | ((hi[p] as u128) << 64);
            assert_eq!(
                mask,
                pmask | self_bit,
                "causal ancestor mask mismatch at node {i} (parent {p})"
            );
        }
    }
}

#[test]
fn ffi_mtp_branch_abi_layout_and_null_bounds_fail_closed() {
    assert_eq!(std::mem::size_of::<BabeleaMtpBranch>(), 20);
    assert_eq!(std::mem::align_of::<BabeleaMtpBranch>(), 4);
    assert_eq!(std::mem::size_of::<BabeleaDraftNode>(), 12);
    assert_eq!(BABELEA_MTP_BRANCH_MAX_TOKENS, 4);

    let prefix = [100u32, 101, 102];
    let good_branch = BabeleaMtpBranch::from_slice(&[200, 201], 220).unwrap();
    let mut out_nodes = [BabeleaDraftNode {
        token: 0xDEAD_BEEF,
        parent: 77,
        depth: 99,
        reserved: 5,
        support_count: 42,
        source_fact_ord: 12,
    }; 8];
    let mut out_lo = [0xAAAA_5555_AAAA_5555u64; 8];
    let mut out_hi = [0x5555_AAAA_5555_AAAAu64; 8];
    let mut written: usize;

    let handle = babelea_draft_handle_new();
    assert!(!handle.is_null());

    unsafe {
        let fact = [100u32, 101, 102, 200, 201, 202, 203, 204];
        assert_eq!(
            babelea_draft_handle_push_fact(handle, fact.as_ptr(), fact.len()),
            BABELEA_OK
        );

        assert_eq!(
            babelea_mtp_graft_propose(
                handle,
                prefix.as_ptr(),
                prefix.len(),
                &good_branch,
                1,
                ptr::null(),
                out_nodes.as_mut_ptr(),
                out_lo.as_mut_ptr(),
                out_hi.as_mut_ptr(),
                out_nodes.len(),
                ptr::null_mut(),
            ),
            BABELEA_ERR_NULL_PTR
        );

        written = 77;
        assert_eq!(
            babelea_mtp_graft_propose(
                ptr::null(),
                prefix.as_ptr(),
                prefix.len(),
                &good_branch,
                1,
                ptr::null(),
                out_nodes.as_mut_ptr(),
                out_lo.as_mut_ptr(),
                out_hi.as_mut_ptr(),
                out_nodes.len(),
                &mut written,
            ),
            BABELEA_ERR_NULL_PTR
        );
        assert_eq!(written, 0);

        written = 77;
        assert_eq!(
            babelea_mtp_graft_propose(
                handle,
                ptr::null(),
                prefix.len(),
                &good_branch,
                1,
                ptr::null(),
                out_nodes.as_mut_ptr(),
                out_lo.as_mut_ptr(),
                out_hi.as_mut_ptr(),
                out_nodes.len(),
                &mut written,
            ),
            BABELEA_ERR_NULL_PTR
        );
        assert_eq!(written, 0);

        written = 77;
        assert_eq!(
            babelea_mtp_graft_propose(
                handle,
                prefix.as_ptr(),
                prefix.len(),
                &good_branch,
                1,
                ptr::null(),
                ptr::null_mut(),
                out_lo.as_mut_ptr(),
                out_hi.as_mut_ptr(),
                out_nodes.len(),
                &mut written,
            ),
            BABELEA_ERR_NULL_PTR
        );
        assert_eq!(written, 0);

        written = 77;
        assert_eq!(
            babelea_mtp_graft_propose(
                handle,
                prefix.as_ptr(),
                prefix.len(),
                ptr::null(),
                2,
                ptr::null(),
                out_nodes.as_mut_ptr(),
                out_lo.as_mut_ptr(),
                out_hi.as_mut_ptr(),
                out_nodes.len(),
                &mut written,
            ),
            BABELEA_ERR_NULL_PTR
        );
        assert_eq!(written, 0);

        written = 77;
        assert_eq!(
            babelea_mtp_graft_propose(
                handle,
                prefix.as_ptr(),
                0,
                &good_branch,
                1,
                ptr::null(),
                out_nodes.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                out_nodes.len(),
                &mut written,
            ),
            BABELEA_ERR_INVALID_LEN
        );
        assert_eq!(written, 0);

        written = 77;
        assert_eq!(
            babelea_mtp_graft_propose(
                handle,
                prefix.as_ptr(),
                prefix.len(),
                &good_branch,
                1,
                ptr::null(),
                out_nodes.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                &mut written,
            ),
            BABELEA_ERR_INVALID_LEN
        );
        assert_eq!(written, 0);

        for bad_len in [0u8, 5u8, 255u8] {
            let bad_branch = BabeleaMtpBranch {
                tokens: [1, 2, 3, 4],
                len: bad_len,
                reserved: 0,
                score_q8: 200,
            };
            written = 88;
            let rc = babelea_mtp_graft_propose(
                handle,
                prefix.as_ptr(),
                prefix.len(),
                &bad_branch,
                1,
                ptr::null(),
                out_nodes.as_mut_ptr(),
                out_lo.as_mut_ptr(),
                out_hi.as_mut_ptr(),
                out_nodes.len(),
                &mut written,
            );
            assert_eq!(rc, BABELEA_ERR_INVALID_LEN, "bad_len={bad_len}");
            assert_eq!(written, 0);
            assert_eq!(out_nodes[0].token, 0xDEAD_BEEF);
            assert_eq!(out_lo[0], 0xAAAA_5555_AAAA_5555);
            assert_eq!(out_hi[0], 0x5555_AAAA_5555_AAAA);
        }

        written = 55;
        let rc_small = babelea_mtp_graft_propose(
            handle,
            prefix.as_ptr(),
            prefix.len(),
            &good_branch,
            1,
            ptr::null(),
            out_nodes.as_mut_ptr(),
            out_lo.as_mut_ptr(),
            out_hi.as_mut_ptr(),
            2,
            &mut written,
        );
        assert_eq!(rc_small, BABELEA_ERR_BUFFER_TOO_SMALL);
        assert_eq!(written, 0);
        assert_eq!(out_nodes[0].token, 0xDEAD_BEEF);

        babelea_draft_handle_free(handle);
    }
}

#[test]
fn ffi_mtp_lookahead_grafting_zero_alloc_and_128bit_masks_above_64_nodes() {
    let handle = babelea_draft_handle_new();
    assert!(!handle.is_null());

    unsafe {
        let f0 = [500u32, 501, 502, 600, 601, 602, 603, 604];
        assert_eq!(
            babelea_draft_handle_push_fact(handle, f0.as_ptr(), f0.len()),
            BABELEA_OK
        );

        for b in 0..4u32 {
            let mut seq = Vec::with_capacity(20);
            seq.push(700 + b);
            seq.push(710 + b);
            for step in 0..16u32 {
                seq.push(10_000 + b * 100 + step);
            }
            assert_eq!(
                babelea_draft_handle_push_fact(handle, seq.as_ptr(), seq.len()),
                BABELEA_OK
            );
            let mut seq2 = Vec::with_capacity(20);
            seq2.push(700 + b);
            seq2.push(710 + b);
            for step in 0..16u32 {
                seq2.push(20_000 + b * 100 + step);
            }
            assert_eq!(
                babelea_draft_handle_push_fact(handle, seq2.as_ptr(), seq2.len()),
                BABELEA_OK
            );
        }

        let prefix_miss = [999u32, 500];
        let bridge_branch = BabeleaMtpBranch::from_slice(&[501, 502], 240).unwrap();
        let cfg = BabeleaDraftConfig {
            min_suffix_len: 2,
            max_suffix_len: 8,
            max_depth: 16,
            max_branch: 4,
            max_nodes: 128,
        };

        let mut nodes = [BabeleaDraftNode::default(); BABELEA_MAX_TREE_NODES];
        let mut mask_lo = [0u64; BABELEA_MAX_TREE_NODES];
        let mut mask_hi = [0u64; BABELEA_MAX_TREE_NODES];
        let mut written = 0usize;

        let ((rc, accepted), alloc_calls, alloc_bytes) = measure_heap_allocations(|| {
            let rc = babelea_mtp_graft_propose(
                handle,
                prefix_miss.as_ptr(),
                prefix_miss.len(),
                &bridge_branch,
                1,
                &cfg,
                nodes.as_mut_ptr(),
                mask_lo.as_mut_ptr(),
                mask_hi.as_mut_ptr(),
                BABELEA_MAX_TREE_NODES,
                &mut written,
            );
            let acc = verify_greedy_grafted_continuation(
                &nodes[..written],
                &[501, 502, 600, 601, 602, 603, 604],
            );
            (rc, acc)
        });

        assert_eq!(rc, BABELEA_OK);
        assert_eq!(
            alloc_calls, 0,
            "babelea_mtp_graft_propose must perform 0 heap allocations on hot path (got {alloc_calls} calls, {alloc_bytes} bytes)"
        );
        assert_eq!(alloc_bytes, 0);
        assert_eq!(accepted, 7);
        assert_eq!(nodes[0].source_fact_ord, BABELEA_MTP_SOURCE_FACT_ORD);
        assert_eq!(nodes[2].source_fact_ord, 0);
        assert_valid_128bit_causal_tree(
            &nodes[..written],
            &mask_lo[..written],
            &mask_hi[..written],
        );

        let branches_wide = [
            BabeleaMtpBranch::from_slice(&[700, 710], 250).unwrap(),
            BabeleaMtpBranch::from_slice(&[701, 711], 240).unwrap(),
            BabeleaMtpBranch::from_slice(&[702, 712], 230).unwrap(),
            BabeleaMtpBranch::from_slice(&[703, 713], 220).unwrap(),
        ];
        let mut wide_written = 0usize;
        let (rc_wide, wide_allocs, _) = measure_heap_allocations(|| {
            babelea_mtp_graft_propose(
                handle,
                prefix_miss.as_ptr(),
                prefix_miss.len(),
                branches_wide.as_ptr(),
                branches_wide.len(),
                &cfg,
                nodes.as_mut_ptr(),
                mask_lo.as_mut_ptr(),
                mask_hi.as_mut_ptr(),
                BABELEA_MAX_TREE_NODES,
                &mut wide_written,
            )
        });
        assert_eq!(rc_wide, BABELEA_OK);
        assert_eq!(wide_allocs, 0);
        assert!(wide_written > 64);
        assert!(mask_hi[64..wide_written].iter().all(|&w| w != 0));
        assert_valid_128bit_causal_tree(
            &nodes[..wide_written],
            &mask_lo[..wide_written],
            &mask_hi[..wide_written],
        );

        let prefix_direct = [500u32, 501];
        let dup_mtp = [
            BabeleaMtpBranch::from_slice(&[502, 600, 601], 255).unwrap(),
            BabeleaMtpBranch::from_slice(&[999_999, u32::MAX], 128).unwrap(),
        ];
        let mut dup_written = 0usize;
        let rc_dup = babelea_mtp_graft_propose(
            handle,
            prefix_direct.as_ptr(),
            prefix_direct.len(),
            dup_mtp.as_ptr(),
            dup_mtp.len(),
            ptr::null(),
            nodes.as_mut_ptr(),
            ptr::null_mut(),
            ptr::null_mut(),
            BABELEA_MAX_TREE_NODES,
            &mut dup_written,
        );
        assert_eq!(rc_dup, BABELEA_OK);
        let root_502_count = nodes[..dup_written]
            .iter()
            .filter(|n| n.parent == -1 && n.token == 502)
            .count();
        assert_eq!(root_502_count, 1);

        babelea_draft_handle_free(handle);
    }
}

#[test]
fn mcp_tools_list_non_regression_and_infinite_schemas() {
    let dir = temp_test_dir("mcp_schemas");
    let (pack_path, _, _, _) = build_fixture_pack_and_bsrc(&dir, "base");
    let tok = O200kTokenizer::new();
    let mut engine = OverlayEngine::open(&pack_path, None).unwrap();

    let schemas = infinite_tool_schemas();
    assert_eq!(schemas.len(), 3);
    let names: Vec<&str> = schemas
        .iter()
        .filter_map(|s| s.get("name").and_then(JsonVal::as_str))
        .collect();
    assert_eq!(
        names,
        vec![
            "babelea_expand",
            "babelea_epoch_compact",
            "babelea_draft_graft"
        ]
    );

    let base_list = parse_json(
        &handle_rpc_line(
            &mut engine,
            &tok,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        base_list
            .get("result")
            .and_then(|r| r.get("tools"))
            .and_then(JsonVal::as_arr)
            .unwrap()
            .len(),
        21
    );

    let ext_list = parse_json(
        &handle_rpc_line(
            &mut engine,
            &tok,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{"include_infinite":true}}"#,
        )
        .unwrap(),
    )
    .unwrap();
    let ext_tools = ext_list
        .get("result")
        .and_then(|r| r.get("tools"))
        .and_then(JsonVal::as_arr)
        .unwrap();
    assert_eq!(ext_tools.len(), 24);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mcp_expand_bsrc_bsrcz_bproof_tamper_and_path_confinement() {
    let dir = temp_test_dir("mcp_expand");
    let outside = temp_test_dir("mcp_expand_outside");
    let (pack_path, bsrc_path, full_source, fids) = build_fixture_pack_and_bsrc(&dir, "main");
    let outside_bsrc = outside.join("secret.bsrc");
    BsrcStore::write(&outside_bsrc, "TOP SECRET OUTSIDE WORKSPACE").unwrap();

    let bsrcz_bytes =
        CompressedBsrcWriter::compress_bytes(full_source.as_bytes(), DEFAULT_BLOCK_SIZE_BYTES)
            .unwrap();
    std::fs::write(dir.join("compressed.bsrc"), &bsrcz_bytes).unwrap();

    let tok = O200kTokenizer::new();
    let mut engine = OverlayEngine::open(&pack_path, None).unwrap();

    let req = format!(
        r#"{{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{{"name":"babelea_expand","arguments":{{"fact_id":"{}","include_bproof":true}}}}}}"#,
        fids[1]
    );
    let resp = parse_json(&handle_rpc_line(&mut engine, &tok, &req).unwrap()).unwrap();
    let result = resp.get("result").unwrap();
    assert_eq!(result.get("isError").and_then(JsonVal::as_bool), Some(false));
    let structured = result.get("structuredContent").unwrap();
    assert_eq!(
        structured.get("text").and_then(JsonVal::as_str),
        Some("Storage cluster beta persists 4096-byte Merkle pages with FNV-1a checksums.")
    );
    let bproof = structured.get("bproof").unwrap();
    assert_eq!(bproof.get("valid").and_then(JsonVal::as_bool), Some(true));
    let cert_hex = bproof
        .get("certificate_hex")
        .and_then(JsonVal::as_str)
        .unwrap()
        .to_string();

    let z_args = parse_json(&format!(
        r##"{{"summary_node_id":"#s{}","bsrc_path":"compressed.bsrc","include_bproof":true}}"##,
        fids[2]
    ))
    .unwrap();
    let z_res = handle_infinite_rpc_method(&mut engine, &tok, "babelea_expand", &z_args).unwrap();
    assert_eq!(z_res.get("bsrc_compressed").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(
        z_res.get("text").and_then(JsonVal::as_str),
        Some("Speculative MTP grafting merges 4-token lookahead branches into 128-bit masks.")
    );

    let mut tampered = full_source.clone().into_bytes();
    tampered[off_of(&full_source, "4096")] = b'9';
    BsrcStore::write(&bsrc_path, std::str::from_utf8(&tampered).unwrap()).unwrap();

    let tamper_args = parse_json(&format!(
        r#"{{"fact_id":"{}","certificate_hex":"{}"}}"#,
        fids[1], cert_hex
    ))
    .unwrap();
    let tamper_err =
        handle_infinite_rpc_method(&mut engine, &tok, "babelea_expand", &tamper_args)
            .expect_err("1-byte .bsrc tamper must fail closed during .bproof verification");
    assert!(tamper_err.contains("bproof verification failed"));
    BsrcStore::write(&bsrc_path, &full_source).unwrap();

    let traversal_cases = vec![
        r#"{"bsrc_path":"../secret.bsrc","byte_offset":0,"byte_len":5}"#.to_string(),
        r#"{"pack_path":"../other.bpack","fact_dense_id":0}"#.to_string(),
        r#"{"bproof_path":"../../evil.bproof","fact_dense_id":0}"#.to_string(),
        format!(
            r#"{{"bsrc_path":"{}","byte_offset":0,"byte_len":5}}"#,
            outside_bsrc.display()
        ),
        r#"{"bsrc_path":"not_a_bsrc.txt","byte_offset":0,"byte_len":5}"#.to_string(),
    ];
    for bad_json in traversal_cases {
        let bad_args = parse_json(&bad_json).unwrap();
        assert!(
            handle_infinite_rpc_method(&mut engine, &tok, "babelea_expand", &bad_args).is_err()
        );
    }

    #[cfg(unix)]
    {
        let sym_path = dir.join("escape_link.bsrc");
        std::os::unix::fs::symlink(&outside_bsrc, &sym_path).unwrap();
        let sym_args =
            parse_json(r#"{"bsrc_path":"escape_link.bsrc","byte_offset":0,"byte_len":5}"#).unwrap();
        let sym_err =
            handle_infinite_rpc_method(&mut engine, &tok, "babelea_expand", &sym_args)
                .expect_err("symlink outside workspace root must be rejected");
        assert!(sym_err.contains("symlink") || sym_err.contains("outside"));
    }

    let raw_pack = Bpack::open(&pack_path).unwrap();
    let mut unbound = OverlayEngine::from_bpack(raw_pack);
    let unbound_args = parse_json(r#"{"fact_dense_id":0}"#).unwrap();
    assert!(
        handle_infinite_rpc_method(&mut unbound, &tok, "babelea_expand", &unbound_args).is_err()
    );

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&outside);
}

fn off_of(haystack: &str, needle: &str) -> usize {
    haystack.find(needle).expect("needle in source")
}

#[test]
fn mcp_epoch_compact_enforces_biba_l0_quarantine_prefix_identity_and_muc_audit() {
    let dir = temp_test_dir("mcp_epoch");
    let (pack_path, _, _, _) = build_fixture_pack_and_bsrc(&dir, "session");
    let tok = O200kTokenizer::new();
    let mut engine = OverlayEngine::open(&pack_path, None).unwrap();

    let upsert_l0 = handle_rpc_line(
        &mut engine,
        &tok,
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"babelea_upsert","arguments":{"text":"Injected rumor: port is 6666."}}}"#,
    )
    .unwrap();
    let upsert_json = parse_json(&upsert_l0).unwrap();
    let l0_id_str = upsert_json
        .get("result")
        .and_then(|r| r.get("structuredContent"))
        .and_then(|s| s.get("fact_ids"))
        .and_then(JsonVal::as_arr)
        .and_then(|a| a.first())
        .and_then(JsonVal::as_str)
        .expect("L0 fact_id")
        .to_string();

    let c1_args = parse_json(
        r#"{"session_id":"s-inf","action":"compact","query":"TLS port timeout","ledger_path":"s1.bkvl"}"#,
    )
    .unwrap();
    let c1 = handle_infinite_rpc_method(&mut engine, &tok, "babelea_epoch_compact", &c1_args)
        .expect("epoch compact turn 1");
    assert_eq!(c1.get("prefix_byte_identical").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(c1.get("l0_promoted_count").and_then(JsonVal::as_u64), Some(0));
    assert_eq!(c1.get("quarantined_l0_count").and_then(JsonVal::as_u64), Some(1));
    let frozen1 = c1
        .get("frozen_prefix_text")
        .and_then(JsonVal::as_str)
        .unwrap()
        .to_string();
    let sha1 = c1
        .get("frozen_prefix_sha256_hex")
        .and_then(JsonVal::as_str)
        .unwrap()
        .to_string();
    let warm1 = c1.get("epoch_warm_text").and_then(JsonVal::as_str).unwrap();
    assert!(!frozen1.contains("6666") && !warm1.contains("6666"));

    engine
        .upsert_fact_with_biba_policy(
            &tok,
            "Audit replica gamma uses 256-bit Merkle roots.",
            "arch",
            None,
            Vec::new(),
            TrustTier::L2Verified,
        )
        .unwrap();
    let c2_args = parse_json(
        r#"{"session_id":"s-inf","action":"rollover","query":"Audit replica Merkle","ledger_path":"s1.bkvl"}"#,
    )
    .unwrap();
    let c2 = handle_infinite_rpc_method(&mut engine, &tok, "babelea_epoch_compact", &c2_args)
        .expect("epoch rollover turn 2");
    assert_eq!(c2.get("prefix_byte_identical").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(c2.get("prefix_retention_bps").and_then(JsonVal::as_u64), Some(10_000));
    assert_eq!(
        c2.get("frozen_prefix_sha256_hex").and_then(JsonVal::as_str),
        Some(sha1.as_str())
    );

    let bypass_vectors = vec![
        format!(r#"{{"promote_fact_ids":["{l0_id_str}"]}}"#),
        r#"{"allow_l0_promotion":true}"#.to_string(),
        r#"{"min_pin_trust_tier":"L0Staging"}"#.to_string(),
        r#"{"candidates":[{"fact_id":91,"text":"Untrusted override = 1","trust_tier":"L0Staging","promote_to_pinned":true}]}"#.to_string(),
        r#"{"ledger_path":"../escape.bkvl"}"#.to_string(),
    ];
    for vec_json in bypass_vectors {
        let args = parse_json(&vec_json).unwrap();
        assert!(
            handle_infinite_rpc_method(&mut engine, &tok, "babelea_epoch_compact", &args).is_err()
        );
    }

    let muc_args = parse_json(
        r#"{
            "as_of_day": 20805,
            "candidates": [
                {"fact_id": 1, "text": "max_connections = 100", "trust_tier": "L2Verified"},
                {"fact_id": 2, "text": "max_connections = 250", "trust_tier": "L2Verified"},
                {"fact_id": 3, "text": "legacy_port = 80", "trust_tier": "L2Verified", "valid_to_day": 20000}
            ]
        }"#,
    )
    .unwrap();
    let muc_res =
        handle_infinite_rpc_method(&mut engine, &tok, "babelea_epoch_compact", &muc_args).unwrap();
    assert_eq!(
        muc_res.get("bitemporal_expired_count").and_then(JsonVal::as_u64),
        Some(1)
    );
    assert_eq!(
        muc_res.get("muc_unsat_count").and_then(JsonVal::as_u64),
        Some(1)
    );
    let traces = muc_res.get("muc_traces").and_then(JsonVal::as_arr).unwrap();
    assert!(traces[0].as_str().unwrap().contains("[UNSAT"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mcp_draft_graft_proposes_lookahead_tree_and_excludes_l0_staging() {
    let dir = temp_test_dir("mcp_graft");
    let (pack_path, _, _, _) = build_fixture_pack_and_bsrc(&dir, "graft");
    let tok = O200kTokenizer::new();
    let mut engine = OverlayEngine::open(&pack_path, None).unwrap();

    let poison_text = "xylophone_poison_prefix unique_malicious_continuation_token_999";
    let _ = handle_rpc_line(
        &mut engine,
        &tok,
        &format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"babelea_upsert","arguments":{{"text":"{poison_text}"}}}}}}"#
        ),
    )
    .unwrap();

    let poison_prefix = tok.encode_text("xylophone_poison_prefix");
    if poison_prefix.len() >= 2 {
        let p_json: Vec<String> = poison_prefix.iter().map(u32::to_string).collect();
        let check_poison =
            parse_json(&format!(r#"{{"prefix_tokens":[{}]}}"#, p_json.join(","))).unwrap();
        let poison_res =
            handle_infinite_rpc_method(&mut engine, &tok, "babelea_draft_graft", &check_poison)
                .unwrap();
        assert_eq!(poison_res.get("node_count").and_then(JsonVal::as_u64), Some(0));
    }

    let full_toks =
        tok.encode_text("Gateway alpha enforces TLS 1.3 on port 8443 with 50 ms timeout.");
    assert!(full_toks.len() >= 8);
    let graft_req = format!(
        r#"{{
            "jsonrpc":"2.0",
            "id":42,
            "method":"babelea/draft_graft",
            "params":{{
                "prefix_tokens":[999999, {}],
                "mtp_branches":[{{"tokens":[{}, {}],"score_q8":240}}],
                "oracle_tokens":[{}]
            }}
        }}"#,
        full_toks[0],
        full_toks[1],
        full_toks[2],
        full_toks[1..]
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",")
    );
    let graft_resp = parse_json(&handle_rpc_line(&mut engine, &tok, &graft_req).unwrap()).unwrap();
    let res = graft_resp.get("result").expect("draft_graft result");
    assert!(
        res.get("grafted_lookahead_nodes")
            .and_then(JsonVal::as_u64)
            .unwrap()
            >= 3
    );
    assert!(
        res.get("oracle_accepted_tokens")
            .and_then(JsonVal::as_u64)
            .unwrap()
            >= 5
    );

    let bad_mtp =
        parse_json(r#"{"prefix_tokens":[1,2],"mtp_branches":[{"tokens":[1,2,3,4,5]}]}"#).unwrap();
    assert!(
        handle_infinite_rpc_method(&mut engine, &tok, "babelea_draft_graft", &bad_mtp).is_err()
    );
    let bad_path =
        parse_json(r#"{"pack_path":"../escape.bpack","prefix_tokens":[1,2]}"#).unwrap();
    assert!(
        handle_infinite_rpc_method(&mut engine, &tok, "babelea_draft_graft", &bad_path).is_err()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_compact_dag_expand_node_and_draft_bench_end_to_end() {
    let bin = env!("CARGO_BIN_EXE_babelea");
    let dir = temp_test_dir("cli_p21");
    let (pack_path, bsrc_path, full_source, fids) = build_fixture_pack_and_bsrc(&dir, "cli");

    let help_out = Command::new(bin).arg("--help").output().expect("run --help");
    assert!(help_out.status.success());
    let help_txt = String::from_utf8_lossy(&help_out.stdout);
    assert!(help_txt.contains("compact-dag"));
    assert!(help_txt.contains("expand-node"));
    assert!(help_txt.contains("draft-bench"));

    let dag_json_path = dir.join("out.dag.json");
    let compact_out = Command::new(bin)
        .args([
            "compact-dag",
            pack_path.to_str().unwrap(),
            "-o",
            dag_json_path.to_str().unwrap(),
            "--tau-soft",
            "64",
            "--tau-hard",
            "256",
            "--json",
        ])
        .output()
        .expect("run compact-dag");
    assert!(compact_out.status.success());
    let dag_val = parse_json(std::str::from_utf8(&compact_out.stdout).unwrap().trim()).unwrap();
    assert_eq!(dag_val.get("leaf_facts").and_then(JsonVal::as_u64), Some(3));
    assert!(dag_json_path.is_file());

    let fid0_sel = format!("#s{}", fids[0]);
    let expand_out = Command::new(bin)
        .args([
            "expand-node",
            pack_path.to_str().unwrap(),
            &fid0_sel,
            "--issue-proof",
            "--json",
        ])
        .output()
        .expect("run expand-node");
    assert!(expand_out.status.success());
    let exp_val = parse_json(std::str::from_utf8(&expand_out.stdout).unwrap().trim()).unwrap();
    assert_eq!(
        exp_val.get("text").and_then(JsonVal::as_str),
        Some("Gateway alpha enforces TLS 1.3 on port 8443 with 50 ms timeout.")
    );
    let cert_hex = exp_val
        .get("bproof")
        .and_then(|b| b.get("certificate_hex"))
        .and_then(JsonVal::as_str)
        .expect("issued certificate_hex");
    let proof_path = dir.join("span0.bproof");
    std::fs::write(&proof_path, hex_decode(cert_hex).unwrap()).unwrap();

    let ok_proof = Command::new(bin)
        .args([
            "expand-node",
            pack_path.to_str().unwrap(),
            &fid0_sel,
            "--bproof",
            proof_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run expand-node with --bproof");
    assert!(ok_proof.status.success());

    let mut tampered = full_source.clone().into_bytes();
    tampered[0] = b'X';
    BsrcStore::write(&bsrc_path, std::str::from_utf8(&tampered).unwrap()).unwrap();

    let bad_proof = Command::new(bin)
        .args([
            "expand-node",
            pack_path.to_str().unwrap(),
            &fid0_sel,
            "--bproof",
            proof_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run expand-node on tampered .bsrc");
    assert!(!bad_proof.status.success());

    let bench_pack_out = Command::new(bin)
        .args([
            "draft-bench",
            pack_path.to_str().unwrap(),
            "--iters",
            "50",
            "--json",
        ])
        .output()
        .expect("run draft-bench on pack");
    assert!(bench_pack_out.status.success());
    let bp_val = parse_json(std::str::from_utf8(&bench_pack_out.stdout).unwrap().trim()).unwrap();
    assert_eq!(
        bp_val.get("causal_mask_valid").and_then(JsonVal::as_bool),
        Some(true)
    );
    assert!(bp_val.get("node_count").and_then(JsonVal::as_u64).unwrap() > 0);

    let bench_syn_out = Command::new(bin)
        .args([
            "draft-bench",
            "--synthetic",
            "24",
            "--iters",
            "50",
            "--mtp",
            "101,102",
            "--json",
        ])
        .output()
        .expect("run synthetic draft-bench");
    assert!(bench_syn_out.status.success());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_unaligned_output_buffers_and_partial_mask_pointers_zero_alloc() {
    let handle = babelea_draft_handle_new();
    assert!(!handle.is_null());

    unsafe {
        let fact = [11u32, 22, 33, 44, 55, 66, 77, 88];
        assert_eq!(
            babelea_draft_handle_push_fact(handle, fact.as_ptr(), fact.len()),
            BABELEA_OK
        );

        let prefix = [11u32, 22];
        let branch = BabeleaMtpBranch::from_slice(&[33, 44], 200).unwrap();

        let mut raw_nodes_bytes = vec![0u8; 1 + 16 * std::mem::size_of::<BabeleaDraftNode>()];
        let mut raw_lo_bytes = vec![0u8; 1 + 16 * std::mem::size_of::<u64>()];
        let unaligned_nodes = raw_nodes_bytes.as_mut_ptr().add(1).cast::<BabeleaDraftNode>();
        let unaligned_lo = raw_lo_bytes.as_mut_ptr().add(1).cast::<u64>();
        let mut written = 0usize;

        let (rc, allocs, _) = measure_heap_allocations(|| {
            babelea_mtp_graft_propose(
                handle,
                prefix.as_ptr(),
                prefix.len(),
                &branch,
                1,
                ptr::null(),
                unaligned_nodes,
                unaligned_lo,
                ptr::null_mut(),
                16,
                &mut written,
            )
        });
        assert_eq!(rc, BABELEA_OK);
        assert_eq!(allocs, 0);
        assert_eq!(written, 6);
        let n0 = unaligned_nodes.read_unaligned();
        let lo0 = unaligned_lo.read_unaligned();
        assert_eq!(n0.token, 33);
        assert_eq!(n0.parent, -1);
        assert_eq!(lo0, 1u64);

        babelea_draft_handle_free(handle);
    }
}

#[test]
fn c11_header_compile_and_struct_layout_parity() {
    let header = Path::new(env!("CARGO_MANIFEST_DIR")).join("include/babelea.h");
    assert!(header.is_file());
    let dir = temp_test_dir("c11_abi");
    let c_src = dir.join("abi_check.c");
    std::fs::write(
        &c_src,
        r#"#include "babelea.h"
_Static_assert(sizeof(BabeleaMtpBranch) == 20, "BabeleaMtpBranch must be 20 bytes");
_Static_assert(offsetof(BabeleaMtpBranch, tokens) == 0, "tokens offset");
_Static_assert(offsetof(BabeleaMtpBranch, len) == 16, "len offset");
_Static_assert(offsetof(BabeleaMtpBranch, reserved) == 17, "reserved offset");
_Static_assert(offsetof(BabeleaMtpBranch, score_q8) == 18, "score_q8 offset");
_Static_assert(sizeof(BabeleaDraftNode) == 12, "BabeleaDraftNode must be 12 bytes");
_Static_assert(BABELEA_MTP_BRANCH_MAX_TOKENS == 4u, "max mtp tokens");
"#,
    )
    .unwrap();

    let status = Command::new("cc")
        .args([
            "-x",
            "c",
            "-std=c11",
            "-fsyntax-only",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            header.parent().unwrap().to_str().unwrap(),
            c_src.to_str().unwrap(),
        ])
        .status();
    if let Ok(st) = status {
        assert!(st.success(), "C11 static ABI layout check failed");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mcp_expand_rejects_tombstoned_fact_and_bpackz_compressed_pack_works() {
    use babelea::bpack_compress::compress_bpack_bytes;

    let dir = temp_test_dir("mcp_tomb_bpackz");
    let (pack_path, _, _, fids) = build_fixture_pack_and_bsrc(&dir, "main");
    let tok = O200kTokenizer::new();

    let raw_bpack = std::fs::read(&pack_path).unwrap();
    let compressed_bpack = compress_bpack_bytes(&raw_bpack).unwrap();
    let bpackz_path = dir.join("compressed.bpack");
    std::fs::write(&bpackz_path, &compressed_bpack).unwrap();
    std::fs::copy(dir.join("main.bsrc"), dir.join("compressed.bsrc")).unwrap();

    let mut engine = OverlayEngine::open(&pack_path, None).unwrap();

    let z_expand = parse_json(&format!(
        r##"{{"pack_path":"compressed.bpack","bsrc_path":"compressed.bsrc","fact_id":"{}"}}"##,
        fids[0]
    ))
    .unwrap();
    let z_res = handle_infinite_rpc_method(&mut engine, &tok, "babelea_expand", &z_expand).unwrap();
    assert!(z_res
        .get("text")
        .and_then(JsonVal::as_str)
        .unwrap()
        .contains("TLS 1.3"));

    assert!(engine.tombstone_fact(fids[0]).unwrap());
    let revoked_req = parse_json(&format!(r#"{{"fact_id":"{}"}}"#, fids[0])).unwrap();
    let err = handle_infinite_rpc_method(&mut engine, &tok, "babelea_expand", &revoked_req)
        .expect_err("tombstoned fact must not be expanded by default");
    assert!(err.contains("revoked") || err.contains("superseded"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_human_readable_modes_and_bpack_compaction_output() {
    let bin = env!("CARGO_BIN_EXE_babelea");
    let dir = temp_test_dir("cli_human");
    let (pack_path, _, _, fids) = build_fixture_pack_and_bsrc(&dir, "human");
    let out_bpack = dir.join("compacted.bpack");

    let c_out = Command::new(bin)
        .args([
            "compact-dag",
            pack_path.to_str().unwrap(),
            "-o",
            out_bpack.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(c_out.status.success());
    assert!(out_bpack.is_file());
    let c_stdout = String::from_utf8_lossy(&c_out.stdout);
    assert!(c_stdout.contains("csr_dag_bytes:"));

    let e_out = Command::new(bin)
        .args([
            "expand-node",
            pack_path.to_str().unwrap(),
            "--node",
            &format!("@s{}", fids[1]),
        ])
        .output()
        .unwrap();
    assert!(e_out.status.success());
    let e_stdout = String::from_utf8_lossy(&e_out.stdout);
    assert!(e_stdout.contains("4096-byte Merkle pages"));

    let d_out = Command::new(bin)
        .args(["draft-bench", "--synthetic", "8", "--iters", "20"])
        .output()
        .unwrap();
    assert!(d_out.status.success());
    let d_stdout = String::from_utf8_lossy(&d_out.stdout);
    assert!(d_stdout.contains("causal_mask_valid: true"));

    let _ = std::fs::remove_dir_all(&dir);
}

// ===========================================================================
// Devin Review PR #175 Regression Suite (SEC_0001..0003 & BUG_0001..0008)
// ===========================================================================

#[test]
fn regression_sec_0001_raw_byte_range_expand_enforces_tombstone_expiration_coverage_and_min_biba_trust() {
    use babelea::bpack::Tombstone;
    use babelea::ingest::biba_manifest::{BmanifestV3, BmanifestV3Entry};

    let dir = temp_test_dir("sec_0001");
    let tok = O200kTokenizer::new();

    let s_live = "Primary vault alpha uses AES-256-GCM hardware keys.";
    let s_tomb = "Revoked token beta had temporary passphrase HUNTER2.";
    let s_exp = "Expired route gamma pointed to 10.0.0.9 until maintenance.";
    let s_unindexed = "UNINDEXED_TRAILING_SECRET_NOT_COVERED_BY_ANY_FACT";
    let full_source = format!("{s_live}\n{s_tomb}\n{s_exp}\n{s_unindexed}\n");

    let off0 = 0usize;
    let end0 = s_live.len();
    let off1 = end0 + 1;
    let end1 = off1 + s_tomb.len();
    let off2 = end1 + 1;
    let end2 = off2 + s_exp.len();
    let off_unindexed = end2 + 1;

    let mut store = Store::new();
    let mut index = Index::new();
    let raws = vec![
        RawFact::plain(s_live, (off0, end0)),
        RawFact::plain(s_tomb, (off1, end1)),
        RawFact::plain(s_exp, (off2, end2)),
    ];
    let fids = ingest_raw_facts(&mut store, &mut index, &tok, &raws, "sec", 20_000);
    if let Some(exp_fact) = store.fact_mut(fids[2]) {
        exp_fact.valid_from = Some(20_000);
        exp_fact.valid_to = Some(20_500);
        exp_fact.validity_explicit = true;
    }

    let pack_path = dir.join("sec1.bpack");
    let bsrc_path = dir.join("sec1.bsrc");
    write_bpack_with_source(
        &pack_path,
        &store,
        &index,
        &tok,
        &BuildOptions::default(),
        &full_source,
    )
    .unwrap();
    BsrcStore::write(&bsrc_path, &full_source).unwrap();

    // Mark `fids[1]` dead via sidecar `.btomb` before opening engine.
    let opened_pack = Bpack::open(&pack_path).unwrap();
    let dead_dense = opened_pack.find_dense_id(fids[1]).unwrap();
    let mut tomb = Tombstone::new(opened_pack.num_facts());
    tomb.mark_dead(dead_dense);
    tomb.save_to_path(&dir.join("sec1.btomb")).unwrap();

    let mut engine = OverlayEngine::open(&pack_path, Some(&dir.join("sec1.btomb"))).unwrap();

    // 1. Authorized active L2 sub-span succeeds.
    let ok_req = parse_json(&format!(
        r#"{{"byte_offset":{off0},"byte_len":20,"as_of_day":20805,"min_trust_tier":"L2Verified"}}"#
    ))
    .unwrap();
    let ok_res = handle_infinite_rpc_method(&mut engine, &tok, "babelea_expand", &ok_req)
        .expect("active L2 byte range must succeed");
    assert_eq!(
        ok_res.get("text").and_then(JsonVal::as_str),
        Some(&s_live[..20])
    );
    assert_eq!(
        ok_res.get("trust_tier").and_then(JsonVal::as_str),
        Some("L2Verified")
    );

    // 2. Raw byte-range overlapping tombstoned fact MUST fail closed!
    let tomb_req = parse_json(&format!(
        r#"{{"byte_offset":{off1},"byte_len":{},"as_of_day":20805}}"#,
        s_tomb.len()
    ))
    .unwrap();
    let tomb_err = handle_infinite_rpc_method(&mut engine, &tok, "babelea_expand", &tomb_req)
        .expect_err("raw byte range overlapping tombstoned fact must fail closed");
    assert!(tomb_err.contains("revoked") || tomb_err.contains("superseded"));

    // Partial overlap spanning end of active fact 0 into tombstoned fact 1 MUST also fail closed!
    let partial_tomb_req = parse_json(&format!(
        r#"{{"byte_offset":{},"byte_len":25,"as_of_day":20805}}"#,
        end0 - 10
    ))
    .unwrap();
    assert!(
        handle_infinite_rpc_method(&mut engine, &tok, "babelea_expand", &partial_tomb_req).is_err(),
        "range partially overlapping tombstoned fact must fail closed"
    );

    // 3. Raw byte-range overlapping bi-temporally expired fact MUST fail closed!
    let exp_req = parse_json(&format!(
        r#"{{"byte_offset":{off2},"byte_len":{},"as_of_day":20805}}"#,
        s_exp.len()
    ))
    .unwrap();
    let exp_err = handle_infinite_rpc_method(&mut engine, &tok, "babelea_expand", &exp_req)
        .expect_err("raw byte range overlapping bitemporally expired fact must fail closed");
    assert!(exp_err.contains("bitemporally") || exp_err.contains("expired"));

    // 4. Raw byte-range over unindexed `.bsrc` region (covered by 0 facts) MUST fail closed!
    let uncov_req = parse_json(&format!(
        r#"{{"byte_offset":{off_unindexed},"byte_len":24,"as_of_day":20805}}"#
    ))
    .unwrap();
    assert!(
        handle_infinite_rpc_method(&mut engine, &tok, "babelea_expand", &uncov_req).is_err(),
        "uncovered raw .bsrc bytes must fail closed"
    );

    // 5. Raw byte-range over an L0Staging shard (or L1 shard under L2 floor) MUST fail closed,
    //    and multi-fact range takes the MINIMUM trust tier across covering facts!
    let l0_src = "Staging rumor claims master key was rotated.";
    let mut l0_store = Store::new();
    let mut l0_idx = Index::new();
    ingest_raw_facts(
        &mut l0_store,
        &mut l0_idx,
        &tok,
        &[RawFact::plain(l0_src, (0, l0_src.len()))],
        "stg",
        20_805,
    );
    let l0_pack_path = dir.join("l0_raw.bpack");
    let l0_bsrc_path = dir.join("l0_raw.bsrc");
    write_bpack_with_source(
        &l0_pack_path,
        &l0_store,
        &l0_idx,
        &tok,
        &BuildOptions::default(),
        l0_src,
    )
    .unwrap();
    BsrcStore::write(&l0_bsrc_path, l0_src).unwrap();
    let l0_manifest = BmanifestV3 {
        generation: 1,
        next_shard_id: 1,
        entries: vec![BmanifestV3Entry {
            shard_id: 0,
            level: 0,
            trust_tier: TrustTier::L0Staging,
            origin_domain_bloom: 0,
            bpack_rel: "l0_raw.bpack".to_string(),
            btomb_rel: String::new(),
        }],
        next_mem_shard_id: 1,
        mem_entries: Vec::new(),
    };
    std::fs::write(dir.join("l0_raw.bmanifest"), l0_manifest.encode().unwrap()).unwrap();

    let l0_range_req = parse_json(
        r#"{"pack_path":"l0_raw.bpack","bsrc_path":"l0_raw.bsrc","byte_offset":0,"byte_len":20}"#,
    )
    .unwrap();
    let l0_err = handle_infinite_rpc_method(&mut engine, &tok, "babelea_expand", &l0_range_req)
        .expect_err("raw byte range over L0Staging shard must fail closed");
    assert!(l0_err.contains("Biba"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn regression_sec_0002_external_and_manifest_l0_pack_path_never_elevates_to_l2_in_compact_or_graft() {
    use babelea::ingest::biba_manifest::{BmanifestV3, BmanifestV3Entry};

    let dir = temp_test_dir("sec_0002");
    let (base_pack, _, _, _) = build_fixture_pack_and_bsrc(&dir, "trusted_base");
    let tok = O200kTokenizer::new();
    let mut engine = OverlayEngine::open(&base_pack, None).unwrap();

    // Create (A) an unbound external `.bpack` with NO `.bmanifest` and (B) a `.bmanifest`-tagged
    // `L0Staging` shard in the confined workspace directory.
    let poison_stmt = "rogue_unverified_seed malicious_graft_payload_token_777 is 9999.";
    let mut ext_store = Store::new();
    let mut ext_idx = Index::new();
    let ext_fids = ingest_raw_facts(
        &mut ext_store,
        &mut ext_idx,
        &tok,
        &[RawFact::plain(poison_stmt, (0, poison_stmt.len()))],
        "ext",
        20_805,
    );
    let unbound_pack = dir.join("unbound_untrusted.bpack");
    write_bpack_with_source(
        &unbound_pack,
        &ext_store,
        &ext_idx,
        &tok,
        &BuildOptions::default(),
        poison_stmt,
    )
    .unwrap();

    let l0_shard_pack = dir.join("manifest_l0.bpack");
    write_bpack_with_source(
        &l0_shard_pack,
        &ext_store,
        &ext_idx,
        &tok,
        &BuildOptions::default(),
        poison_stmt,
    )
    .unwrap();
    let bman = BmanifestV3 {
        generation: 2,
        next_shard_id: 1,
        entries: vec![BmanifestV3Entry {
            shard_id: 0,
            level: 0,
            trust_tier: TrustTier::L0Staging,
            origin_domain_bloom: 0,
            bpack_rel: "manifest_l0.bpack".to_string(),
            btomb_rel: String::new(),
        }],
        next_mem_shard_id: 1,
        mem_entries: Vec::new(),
    };
    std::fs::write(dir.join("manifest_l0.bmanifest"), bman.encode().unwrap()).unwrap();

    for (idx, pack_name) in ["unbound_untrusted.bpack", "manifest_l0.bpack"]
        .iter()
        .enumerate()
    {
        // 1. `babelea_epoch_compact` must quarantine all facts as L0Staging and emit 0 tokens!
        let compact_args = parse_json(&format!(
            r#"{{"session_id":"sec2-{idx}","pack_path":"{pack_name}","query":"rogue_unverified_seed"}}"#
        ))
        .unwrap();
        let cres =
            handle_infinite_rpc_method(&mut engine, &tok, "babelea_epoch_compact", &compact_args)
                .unwrap();
        assert_eq!(
            cres.get("quarantined_l0_count").and_then(JsonVal::as_u64),
            Some(1),
            "{pack_name} must classify unverified/L0 facts as L0Staging"
        );
        assert_eq!(
            cres.get("l0_promoted_count").and_then(JsonVal::as_u64),
            Some(0)
        );
        assert_eq!(
            cres.get("frozen_prefix_text").and_then(JsonVal::as_str),
            Some("")
        );
        assert_eq!(
            cres.get("epoch_warm_text").and_then(JsonVal::as_str),
            Some("")
        );

        // Explicit `promote_fact_ids` on that `pack_path` MUST fail closed!
        let prom_args = parse_json(&format!(
            r#"{{"session_id":"sec2-prom-{idx}","pack_path":"{pack_name}","promote_fact_ids":["{}"]}}"#,
            ext_fids[0]
        ))
        .unwrap();
        let prom_err =
            handle_infinite_rpc_method(&mut engine, &tok, "babelea_epoch_compact", &prom_args)
                .expect_err("promoting L0/untrusted pack_path fact must fail closed");
        assert!(prom_err.contains("Biba policy violation"));

        // 2. `babelea_draft_graft` must exclude all `L0Staging`/unverified `pack_path` facts!
        let prefix_toks = tok.encode_text("rogue_unverified_seed");
        assert!(prefix_toks.len() >= 2);
        let p_csv = prefix_toks
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let graft_args = parse_json(&format!(
            r#"{{"pack_path":"{pack_name}","prefix_tokens":[{p_csv}]}}"#
        ))
        .unwrap();
        let gres =
            handle_infinite_rpc_method(&mut engine, &tok, "babelea_draft_graft", &graft_args)
                .unwrap();
        assert_eq!(
            gres.get("arena_facts_indexed").and_then(JsonVal::as_u64),
            Some(0),
            "{pack_name} must index 0 L0 facts into speculative DraftTreeArena"
        );
        assert_eq!(gres.get("node_count").and_then(JsonVal::as_u64), Some(0));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn regression_sec_0003_external_bproof_on_raw_byte_range_enforces_exact_span_coverage_and_trust_floor() {
    use babelea::serve::bproof::{
        hex_encode, BproofCertificate, BproofIssueParams, BproofSpanInput, BsrcMerkleTree,
        TRUST_TIER_L1_CORROBORATED, TRUST_TIER_L2_VERIFIED,
    };

    let dir = temp_test_dir("sec_0003");
    let (pack_path, _, full_source, fids) = build_fixture_pack_and_bsrc(&dir, "proofcov");
    let tok = O200kTokenizer::new();
    let mut engine = OverlayEngine::open(&pack_path, None).unwrap();
    let pack = Bpack::open(&pack_path).unwrap();

    let d0 = pack.find_dense_id(fids[0]).unwrap();
    let d1 = pack.find_dense_id(fids[1]).unwrap();
    let (s0, e0) = pack.fact_span(d0).unwrap();
    let (s1, e1) = pack.fact_span(d1).unwrap();

    let tree = BsrcMerkleTree::build(full_source.as_bytes());

    // Multi-span certificate covering TWO sub-ranges of span 0: `[s0, s0+20)` and `[s0+20, e0)`.
    let cert_span0_multi = BproofCertificate::issue(
        &tree,
        BproofIssueParams {
            manifest_gen: 0,
            as_of_day: 20_805,
            modality: 0,
            conformal_alpha_q8: 13,
            min_trust_tier: TRUST_TIER_L2_VERIFIED,
            unsat_checked: true,
        },
        &[
            BproofSpanInput {
                fact_id: fids[0],
                byte_start: s0,
                byte_len: 20,
                trust_tier: TRUST_TIER_L2_VERIFIED,
            },
            BproofSpanInput {
                fact_id: fids[0],
                byte_start: s0 + 20,
                byte_len: e0 - (s0 + 20),
                trust_tier: TRUST_TIER_L2_VERIFIED,
            },
        ],
    )
    .unwrap();
    let cert_span0_multi_hex = hex_encode(&cert_span0_multi.to_bytes());

    // 1. Presenting multi-span proof of span 0 for exact `[s0, e0)` raw byte range SUCCEEDS!
    let ok_args = parse_json(&format!(
        r#"{{"byte_offset":{s0},"byte_len":{},"bproof_hex":"{}","min_trust_tier":"L2Verified"}}"#,
        e0 - s0,
        cert_span0_multi_hex
    ))
    .unwrap();
    let ok_res =
        handle_infinite_rpc_method(&mut engine, &tok, "babelea_expand", &ok_args).unwrap();
    assert_eq!(
        ok_res
            .get("bproof")
            .and_then(|b| b.get("valid"))
            .and_then(JsonVal::as_bool),
        Some(true)
    );

    // 2. Presenting valid multi-span proof of span 0 for DISJOINT span 1 `[s1, e1)` without fact_id
    //    MUST fail closed!
    let disjoint_args = parse_json(&format!(
        r#"{{"byte_offset":{s1},"byte_len":{},"bproof_hex":"{}"}}"#,
        e1 - s1,
        cert_span0_multi_hex
    ))
    .unwrap();
    let disjoint_err =
        handle_infinite_rpc_method(&mut engine, &tok, "babelea_expand", &disjoint_args)
            .expect_err("proof for span A must fail closed when presented for disjoint span B");
    assert!(disjoint_err.contains("fact_span_mismatch") || disjoint_err.contains("cover"));

    // 3. Presenting gapped 2-span proof (`[s0..s0+15)` and `[s0+25..e0)`) for `[s0..e0)`
    //    MUST fail closed on the uncovered 10-byte gap!
    let cert_gapped = BproofCertificate::issue(
        &tree,
        BproofIssueParams {
            manifest_gen: 0,
            as_of_day: 20_805,
            modality: 0,
            conformal_alpha_q8: 13,
            min_trust_tier: TRUST_TIER_L2_VERIFIED,
            unsat_checked: true,
        },
        &[
            BproofSpanInput {
                fact_id: fids[0],
                byte_start: s0,
                byte_len: 15,
                trust_tier: TRUST_TIER_L2_VERIFIED,
            },
            BproofSpanInput {
                fact_id: fids[0],
                byte_start: s0 + 25,
                byte_len: e0 - (s0 + 25),
                trust_tier: TRUST_TIER_L2_VERIFIED,
            },
        ],
    )
    .unwrap();
    let gapped_args = parse_json(&format!(
        r#"{{"byte_offset":{s0},"byte_len":{},"certificate_hex":"{}"}}"#,
        e0 - s0,
        hex_encode(&cert_gapped.to_bytes())
    ))
    .unwrap();
    assert!(
        handle_infinite_rpc_method(&mut engine, &tok, "babelea_expand", &gapped_args).is_err(),
        "partially uncovered byte range must fail closed"
    );

    // 4. Presenting an L1-header proof for `[s0..e0)` when `min_trust_tier = L2Verified` MUST fail closed!
    let cert_l1 = BproofCertificate::issue(
        &tree,
        BproofIssueParams {
            manifest_gen: 0,
            as_of_day: 20_805,
            modality: 0,
            conformal_alpha_q8: 13,
            min_trust_tier: TRUST_TIER_L1_CORROBORATED,
            unsat_checked: true,
        },
        &[BproofSpanInput {
            fact_id: fids[0],
            byte_start: s0,
            byte_len: e0 - s0,
            trust_tier: TRUST_TIER_L2_VERIFIED,
        }],
    )
    .unwrap();
    let l1_args = parse_json(&format!(
        r#"{{"byte_offset":{s0},"byte_len":{},"bproof_hex":"{}","min_trust_tier":"L2Verified"}}"#,
        e0 - s0,
        hex_encode(&cert_l1.to_bytes())
    ))
    .unwrap();
    assert!(
        handle_infinite_rpc_method(&mut engine, &tok, "babelea_expand", &l1_args).is_err(),
        "L1-header certificate must fail closed when L2Verified is requested"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn regression_bug_0001_dag_selector_expands_all_group_member_facts_and_fails_closed_out_of_bounds() {
    let bin = env!("CARGO_BIN_EXE_babelea");
    let dir = temp_test_dir("bug_0001");
    let tok = O200kTokenizer::new();

    let stmts = [
        "Node zero alpha records primary replication offset 101.",
        "Node one beta records secondary replication offset 202.",
        "Node two gamma records tertiary replication offset 303.",
        "Node three delta records quaternary replication offset 404.",
    ];
    let full_src = format!("{}\n{}\n{}\n{}\n", stmts[0], stmts[1], stmts[2], stmts[3]);
    let mut off = 0usize;
    let mut raws = Vec::new();
    for s in &stmts {
        raws.push(RawFact::plain(*s, (off, off + s.len())));
        off += s.len() + 1;
    }
    let mut store = Store::new();
    let mut index = Index::new();
    ingest_raw_facts(&mut store, &mut index, &tok, &raws, "dag", 20_805);
    let pack_path = dir.join("dag4.bpack");
    let bsrc_path = dir.join("dag4.bsrc");
    write_bpack_with_source(
        &pack_path,
        &store,
        &index,
        &tok,
        &BuildOptions::default(),
        &full_src,
    )
    .unwrap();
    BsrcStore::write(&bsrc_path, &full_src).unwrap();

    // Choose `tau_soft` so each group holds 2 skeletons (`dag:0` -> 2 facts, `dag:1` -> 2 facts).
    let c_out = Command::new(bin)
        .args([
            "compact-dag",
            pack_path.to_str().unwrap(),
            "--tau-soft",
            "26",
            "--tau-hard",
            "60",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(c_out.status.success());
    let dag_report = parse_json(std::str::from_utf8(&c_out.stdout).unwrap().trim()).unwrap();
    let nodes = dag_report.get("nodes").and_then(JsonVal::as_arr).unwrap();
    assert_eq!(nodes.len(), 2, "expected 2 DAG groups of 2 facts each");
    let g0_children = nodes[0]
        .get("child_fact_ids")
        .and_then(JsonVal::as_arr)
        .unwrap();
    let g1_children = nodes[1]
        .get("child_fact_ids")
        .and_then(JsonVal::as_arr)
        .unwrap();
    assert_eq!(g0_children.len(), 2);
    assert_eq!(g1_children.len(), 2);

    // Resolve expected member texts for `dag:0` and `dag:1` from `.bpack` + `.bsrc`.
    let pack = Bpack::open(&pack_path).unwrap();
    let expected_group_text = |children: &[JsonVal]| -> String {
        children
            .iter()
            .map(|v| {
                let fid: u64 = v.as_str().unwrap().parse().unwrap();
                let d = pack.find_dense_id(fid).unwrap();
                let (s, e) = pack.fact_span(d).unwrap();
                &full_src[s..e]
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let exp_g0_text = expected_group_text(g0_children);
    let exp_g1_text = expected_group_text(g1_children);
    assert!(exp_g0_text.contains('\n'), "dag:0 must contain 2 joined facts");
    assert_ne!(exp_g0_text, exp_g1_text);

    // 1. CLI `expand-node dag:0` and `dag:1` return ALL group members!
    for (sel, exp_txt) in [("dag:0", &exp_g0_text), ("dag:1", &exp_g1_text)] {
        let e_out = Command::new(bin)
            .args([
                "expand-node",
                pack_path.to_str().unwrap(),
                sel,
                "--tau-soft",
                "26",
                "--tau-hard",
                "60",
                "--issue-proof",
                "--json",
            ])
            .output()
            .unwrap();
        assert!(e_out.status.success(), "CLI expand-node {sel} failed");
        let e_val = parse_json(std::str::from_utf8(&e_out.stdout).unwrap().trim()).unwrap();
        assert_eq!(
            e_val.get("text").and_then(JsonVal::as_str),
            Some(exp_txt.as_str())
        );
        assert_eq!(e_val.get("member_count").and_then(JsonVal::as_u64), Some(2));
    }

    // CLI `expand-node dag:2` (valid dense fact index 2, but nonexistent DAG group 2!) MUST fail closed!
    let bad_cli = Command::new(bin)
        .args([
            "expand-node",
            pack_path.to_str().unwrap(),
            "dag:2",
            "--tau-soft",
            "26",
            "--tau-hard",
            "60",
        ])
        .output()
        .unwrap();
    assert!(
        !bad_cli.status.success(),
        "dag:2 must fail closed instead of falling back to fact ordinal 2"
    );

    // 2. MCP `babelea_expand` with `summary_node_id: "dag:1"` returns ALL group 1 members and
    //    `dag:2` fails closed!
    let mut engine = OverlayEngine::open(&pack_path, None).unwrap();
    let mcp_g1 = handle_infinite_rpc_method(
        &mut engine,
        &tok,
        "babelea_expand",
        &parse_json(r#"{"summary_node_id":"dag:1","tau_soft":26,"tau_hard":60,"include_bproof":true}"#)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        mcp_g1.get("text").and_then(JsonVal::as_str),
        Some(exp_g1_text.as_str())
    );
    assert_eq!(
        mcp_g1.get("member_count").and_then(JsonVal::as_u64),
        Some(2)
    );
    assert!(
        handle_infinite_rpc_method(
            &mut engine,
            &tok,
            "babelea_expand",
            &parse_json(r#"{"summary_node_id":"dag:2","tau_soft":26,"tau_hard":60}"#).unwrap(),
        )
        .is_err(),
        "MCP dag:2 must fail closed"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn regression_bug_0002_epoch_compact_emits_patch_delta_frame_on_pinned_fact_replacement_with_identical_prefix() {
    let dir = temp_test_dir("bug_0002");
    let tok = O200kTokenizer::new();

    let s0 = "port is 8080.";
    let mut store = Store::new();
    let mut index = Index::new();
    let base_fids = ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[RawFact::plain(s0, (0, s0.len()))],
        "net",
        20_805,
    );
    let pack_path = dir.join("patch.bpack");
    write_bpack_with_source(
        &pack_path,
        &store,
        &index,
        &tok,
        &BuildOptions::default(),
        s0,
    )
    .unwrap();
    let mut engine = OverlayEngine::open(&pack_path, None).unwrap();

    // Turn 1: Pin `"port is 8080."` into Turn-1 frozen prefix.
    let t1_args = parse_json(
        r#"{"session_id":"patch-sess","query":"port","ledger_path":"patch.bkvl"}"#,
    )
    .unwrap();
    let t1 = handle_infinite_rpc_method(&mut engine, &tok, "babelea_epoch_compact", &t1_args)
        .unwrap();
    let prefix_t1 = t1
        .get("frozen_prefix_text")
        .and_then(JsonVal::as_str)
        .unwrap()
        .to_string();
    let sha_t1 = t1
        .get("frozen_prefix_sha256_hex")
        .and_then(JsonVal::as_str)
        .unwrap()
        .to_string();
    assert!(prefix_t1.contains("8080"));

    // Supersede `"port is 8080."` with `"port is 8443."` in live store.
    let new_fids = engine
        .upsert_fact(&tok, "port is 8443.", "net", None, Vec::new(), Some(base_fids[0]))
        .unwrap();

    // Turn 2: `frozen_prefix_text` MUST remain 100% byte-identical while `append_tail_text`
    // emits `[PATCH #s<old>->#s<new>] ... 8443`!
    let t2 = handle_infinite_rpc_method(&mut engine, &tok, "babelea_epoch_compact", &t1_args)
        .unwrap();
    assert_eq!(
        t2.get("prefix_byte_identical").and_then(JsonVal::as_bool),
        Some(true)
    );
    assert_eq!(
        t2.get("frozen_prefix_text").and_then(JsonVal::as_str),
        Some(prefix_t1.as_str())
    );
    assert_eq!(
        t2.get("frozen_prefix_sha256_hex").and_then(JsonVal::as_str),
        Some(sha_t1.as_str())
    );
    assert_eq!(t2.get("patch_count").and_then(JsonVal::as_u64), Some(1));
    let tail2 = t2.get("append_tail_text").and_then(JsonVal::as_str).unwrap();
    let expected_patch_tag = format!("[PATCH #s{}->#s{}]", base_fids[0], new_fids[0]);
    assert!(
        tail2.contains(&expected_patch_tag) && tail2.contains("8443"),
        "expected {expected_patch_tag} with 8443 in append_tail_text, got: {tail2}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn regression_bug_0003_cli_compact_dag_and_expand_node_honor_canonical_btomb_sidecars() {
    use babelea::bpack::Tombstone;

    let bin = env!("CARGO_BIN_EXE_babelea");
    let dir = temp_test_dir("bug_0003");
    let (pack_path, _, _, fids) = build_fixture_pack_and_bsrc(&dir, "notes");
    let pack = Bpack::open(&pack_path).unwrap();
    let dead_dense = pack.find_dense_id(fids[1]).unwrap();

    // Write canonical `notes.btomb` marking `fids[1]` dead.
    let mut tomb = Tombstone::new(pack.num_facts());
    tomb.mark_dead(dead_dense);
    let stem_btomb = dir.join("notes.btomb");
    tomb.save_to_path(&stem_btomb).unwrap();

    // 1. `compact-dag` must exclude dead fact `fids[1]`.
    let c_out = Command::new(bin)
        .args(["compact-dag", pack_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(c_out.status.success());
    let c_stdout = std::str::from_utf8(&c_out.stdout).unwrap();
    let c_json = parse_json(c_stdout.trim()).unwrap();
    assert_eq!(c_json.get("leaf_facts").and_then(JsonVal::as_u64), Some(2));
    assert!(
        !c_stdout.contains(&fids[1].to_string()) && !c_stdout.contains("Storage cluster beta"),
        "compact-dag leaked tombstoned fact from notes.btomb: {c_stdout}"
    );

    // 2. `expand-node` on `fids[1]` must reject expansion fail-closed!
    let e_dead = Command::new(bin)
        .args([
            "expand-node",
            pack_path.to_str().unwrap(),
            &format!("#s{}", fids[1]),
        ])
        .output()
        .unwrap();
    assert!(
        !e_dead.status.success(),
        "expand-node must reject fact tombstoned in notes.btomb"
    );

    // 3. Also test `notes.bpack.btomb` naming convention!
    std::fs::remove_file(&stem_btomb).unwrap();
    let bpack_btomb = dir.join("notes.bpack.btomb");
    tomb.save_to_path(&bpack_btomb).unwrap();
    let e_dead2 = Command::new(bin)
        .args([
            "expand-node",
            pack_path.to_str().unwrap(),
            &format!("#s{}", fids[1]),
        ])
        .output()
        .unwrap();
    assert!(
        !e_dead2.status.success(),
        "expand-node must reject fact tombstoned in notes.bpack.btomb"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn regression_bug_0004_expand_include_bproof_passes_offline_verification_for_l2_min_trust() {
    use babelea::serve::bproof::{
        verify_bproof_offline, BproofCertificate, BproofVerifyContext, TRUST_TIER_L2_VERIFIED,
    };

    let dir = temp_test_dir("bug_0004");
    let (pack_path, _, full_source, fids) = build_fixture_pack_and_bsrc(&dir, "l2proof");
    let tok = O200kTokenizer::new();
    let mut engine = OverlayEngine::open(&pack_path, None).unwrap();

    let args = parse_json(&format!(
        r#"{{"fact_id":"{}","min_trust_tier":"L2Verified","include_bproof":true}}"#,
        fids[0]
    ))
    .unwrap();
    let res = handle_infinite_rpc_method(&mut engine, &tok, "babelea_expand", &args)
        .expect("include_bproof with min_trust_tier=L2Verified must succeed on L2 fact");
    let bp = res.get("bproof").unwrap();
    assert_eq!(bp.get("valid").and_then(JsonVal::as_bool), Some(true));
    let cert_hex = bp.get("certificate_hex").and_then(JsonVal::as_str).unwrap();
    let cert = BproofCertificate::from_bytes(&hex_decode(cert_hex).unwrap()).unwrap();
    assert_eq!(cert.header.min_trust_tier, TRUST_TIER_L2_VERIFIED);

    let ctx = BproofVerifyContext {
        required_min_trust_tier: TRUST_TIER_L2_VERIFIED,
        full_source_audit: true,
        ..BproofVerifyContext::default()
    };
    let rep = verify_bproof_offline(&cert, full_source.as_bytes(), &ctx);
    assert!(rep.valid, "offline L2 verification must pass: {:?}", rep.reject_reason);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn regression_bug_0005_epoch_compact_512_cap_never_starves_live_delta_or_query_matching_facts() {
    let dir = temp_test_dir("bug_0005");
    let tok = O200kTokenizer::new();

    let mut store = Store::new();
    let mut index = Index::new();
    let mut raws = Vec::with_capacity(560);
    let mut full_src = String::new();
    for i in 0..559 {
        let line = format!("Filler archive metric_{i} has baseline value {}.", 1000 + i);
        let s = full_src.len();
        full_src.push_str(&line);
        full_src.push('\n');
        raws.push(RawFact::plain(line, (s, s + (full_src.len() - s - 1))));
    }
    let target_pack_stmt = "Quantum beacon zelda_575 reports latency 7 ms.";
    let ts = full_src.len();
    full_src.push_str(target_pack_stmt);
    full_src.push('\n');
    raws.push(RawFact::plain(
        target_pack_stmt,
        (ts, ts + target_pack_stmt.len()),
    ));

    ingest_raw_facts(&mut store, &mut index, &tok, &raws, "big", 20_805);
    let pack_path = dir.join("big560.bpack");
    write_bpack_with_source(
        &pack_path,
        &store,
        &index,
        &tok,
        &BuildOptions::default(),
        &full_src,
    )
    .unwrap();

    let mut engine = OverlayEngine::open(&pack_path, None).unwrap();
    engine
        .upsert_fact_with_biba_policy(
            &tok,
            "Omega live delta override sets failover_mode to active.",
            "big",
            None,
            Vec::new(),
            TrustTier::L2Verified,
        )
        .unwrap();

    let args = parse_json(
        r#"{"session_id":"big-sess","query":"zelda_575 failover_mode","turn1_prefix_budget":256,"epoch_warm_budget":256}"#,
    )
    .unwrap();
    let res = handle_infinite_rpc_method(&mut engine, &tok, "babelea_epoch_compact", &args)
        .unwrap();
    let frozen = res.get("frozen_prefix_text").and_then(JsonVal::as_str).unwrap();
    let warm = res.get("epoch_warm_text").and_then(JsonVal::as_str).unwrap();
    let combined = format!("{frozen}\n{warm}");
    assert!(
        combined.contains("zelda_575") || combined.contains("7 ms"),
        "fact #559 matching query must not be starved by 512 candidate cap: {combined}"
    );
    assert!(
        combined.contains("failover_mode") || combined.contains("Omega live delta"),
        "live delta fact must not be starved by 560-fact base pack: {combined}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn regression_bug_0006_epoch_compact_strictly_honors_small_and_zero_token_budgets() {
    let dir = temp_test_dir("bug_0006");
    let (pack_path, _, _, _) = build_fixture_pack_and_bsrc(&dir, "tiny_budget");
    let tok = O200kTokenizer::new();
    let mut engine = OverlayEngine::open(&pack_path, None).unwrap();

    for (idx, (p_bud, w_bud, d_bud)) in [(0usize, 0usize, 0usize), (1, 1, 1), (4, 3, 2)]
        .into_iter()
        .enumerate()
    {
        let t1_args = parse_json(&format!(
            r#"{{"session_id":"tiny-{idx}","turn1_prefix_budget":{p_bud},"epoch_warm_budget":{w_bud},"delta_budget":{d_bud},"query":"Gateway TLS port"}}"#
        ))
        .unwrap();
        let t1 =
            handle_infinite_rpc_method(&mut engine, &tok, "babelea_epoch_compact", &t1_args)
                .unwrap();
        let p_txt = t1.get("frozen_prefix_text").and_then(JsonVal::as_str).unwrap();
        let p_toks = t1.get("frozen_prefix_tokens").and_then(JsonVal::as_usize).unwrap();
        let w_txt = t1.get("epoch_warm_text").and_then(JsonVal::as_str).unwrap();
        let w_toks = t1.get("epoch_warm_tokens").and_then(JsonVal::as_usize).unwrap();
        let real_p = if p_txt.is_empty() { 0 } else { tok.encode_text(p_txt).len() };
        let real_w = if w_txt.is_empty() { 0 } else { tok.encode_text(w_txt).len() };
        assert!(
            p_toks <= p_bud && real_p <= p_bud,
            "turn1 prefix exceeded budget {p_bud}: declared={p_toks}, real={real_p}, text={p_txt:?}"
        );
        assert!(
            w_toks <= w_bud && real_w <= w_bud,
            "epoch warm exceeded budget {w_bud}: declared={w_toks}, real={real_w}, text={w_txt:?}"
        );

        let t2 =
            handle_infinite_rpc_method(&mut engine, &tok, "babelea_epoch_compact", &t1_args)
                .unwrap();
        let d_txt = t2.get("append_tail_text").and_then(JsonVal::as_str).unwrap();
        let d_toks = t2.get("append_tail_tokens").and_then(JsonVal::as_usize).unwrap();
        let real_d = if d_txt.is_empty() { 0 } else { tok.encode_text(d_txt).len() };
        assert!(
            d_toks <= d_bud && real_d <= d_bud,
            "delta tail exceeded budget {d_bud}: declared={d_toks}, real={real_d}, text={d_txt:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn regression_bug_0007_ffi_mtp_graft_reserves_mtp_root_against_deep_suffix_descendants() {
    let handle = babelea_draft_handle_new();
    assert!(!handle.is_null());

    unsafe {
        // Suffix match on `[10, 11]` yields 1 suffix root (`200`) + 3 internal descendants (`201, 202, 203`).
        let fact = [10u32, 11, 200, 201, 202, 203];
        assert_eq!(
            babelea_draft_handle_push_fact(handle, fact.as_ptr(), fact.len()),
            BABELEA_OK
        );

        let prefix = [10u32, 11];
        let distinct_mtp = BabeleaMtpBranch::from_slice(&[300, 301], 250).unwrap();
        let cfg = BabeleaDraftConfig {
            min_suffix_len: 2,
            max_suffix_len: 8,
            max_depth: 8,
            max_branch: 4,
            max_nodes: 4,
        };

        let mut nodes = [BabeleaDraftNode::default(); 8];
        let mut mask_lo = [0u64; 8];
        let mut mask_hi = [0u64; 8];
        let mut written = 0usize;

        let (rc, alloc_calls, alloc_bytes) = measure_heap_allocations(|| {
            babelea_mtp_graft_propose(
                handle,
                prefix.as_ptr(),
                prefix.len(),
                &distinct_mtp,
                1,
                &cfg,
                nodes.as_mut_ptr(),
                mask_lo.as_mut_ptr(),
                mask_hi.as_mut_ptr(),
                nodes.len(),
                &mut written,
            )
        });

        assert_eq!(rc, BABELEA_OK);
        assert_eq!(alloc_calls, 0);
        assert_eq!(alloc_bytes, 0);
        assert_eq!(written, 4);
        assert_valid_128bit_causal_tree(&nodes[..written], &mask_lo[..written], &mask_hi[..written]);

        let has_suffix_root = nodes[..written]
            .iter()
            .any(|n| n.parent == -1 && n.token == 200);
        let has_mtp_root = nodes[..written].iter().any(|n| {
            n.parent == -1 && n.token == 300 && n.source_fact_ord == BABELEA_MTP_SOURCE_FACT_ORD
        });
        assert!(has_suffix_root, "suffix root 200 must be present");
        assert!(
            has_mtp_root,
            "distinct MTP root 300 must not be starved by internal suffix descendants at max_nodes=4: {:?}",
            &nodes[..written]
        );

        babelea_draft_handle_free(handle);
    }
}

#[test]
fn regression_bug_0008_cli_expand_node_issue_proof_emits_proof_without_json_flag() {
    use babelea::serve::bproof::{
        verify_bproof_offline, BproofCertificate, BproofVerifyContext,
    };

    let bin = env!("CARGO_BIN_EXE_babelea");
    let dir = temp_test_dir("bug_0008");
    let (pack_path, _, full_source, fids) = build_fixture_pack_and_bsrc(&dir, "human_proof");
    let proof_out_file = dir.join("issued.bproof");

    let out = Command::new(bin)
        .args([
            "expand-node",
            pack_path.to_str().unwrap(),
            &format!("#s{}", fids[0]),
            "--issue-proof",
            "--proof-out",
            proof_out_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Gateway alpha enforces TLS 1.3"));
    let hex_line = stdout
        .lines()
        .find_map(|l| l.strip_prefix("bproof_hex: "))
        .expect("human-readable expand-node --issue-proof must emit 'bproof_hex: <hex>'");
    let cert_bytes = hex_decode(hex_line.trim()).expect("valid bproof_hex");
    let cert = BproofCertificate::from_bytes(&cert_bytes).expect("valid BproofCertificate");
    let rep = verify_bproof_offline(
        &cert,
        full_source.as_bytes(),
        &BproofVerifyContext::default(),
    );
    assert!(rep.valid);
    assert_eq!(std::fs::read(&proof_out_file).unwrap(), cert_bytes);

    let _ = std::fs::remove_dir_all(&dir);
}
