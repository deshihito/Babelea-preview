//! Phase 14 (v0.4.0) Integration Tests:
//! - Sub-Issue #94: C-ABI / FFI zero-alloc draft tree & 25 KB vocab bitmask DFA.

use babelea::ffi::{
    babelea_dfa_handle_free, babelea_dfa_handle_new, babelea_dfa_vocab_mask,
    babelea_draft_handle_clear, babelea_draft_handle_free, babelea_draft_handle_new,
    babelea_draft_handle_push_fact, babelea_draft_propose, BabeleaDraftConfig, BabeleaDraftNode,
    BabeleaSpanInput, BABELEA_DFA_FREE_PROSE, BABELEA_DFA_GROUNDED_NUMERIC_OR_IDENTIFIER,
    BABELEA_DFA_SPAN_TAG_CITATION, BABELEA_DFA_VERBATIM_QUOTE, BABELEA_ERR_BUFFER_TOO_SMALL,
    BABELEA_ERR_INVALID_LEN, BABELEA_ERR_INVALID_STATE, BABELEA_ERR_NULL_PTR,
    BABELEA_MAX_TREE_NODES, BABELEA_OK, BABELEA_VOCAB_200K_WORDS,
};
use babelea::tokenizer::{O200kTokenizer, Tokenizer, O200K_DELIMITER};
use std::ptr;
use std::time::Instant;

#[inline]
fn bit_is_set(words: &[u64; BABELEA_VOCAB_200K_WORDS], token: u32) -> bool {
    let idx = token as usize;
    idx < 200_000 && ((words[idx >> 6] & (1u64 << (idx & 63))) != 0)
}

#[test]
fn ffi_draft_propose_roundtrip_and_clear() {
    let tok = O200kTokenizer::new();
    let f1 = tok.encode_text(
        "According to arXiv:2411.10666, SAM-Decoding achieves 2.3x lossless speedup.",
    );
    let f2 = tok.encode_text(
        "According to arXiv:2311.08252, REST builds retrieval draft trees without weights.",
    );
    let prefix = tok.encode_text("In our benchmark, According to arXiv:");

    let handle = babelea_draft_handle_new();
    assert!(!handle.is_null());

    unsafe {
        assert_eq!(
            babelea_draft_handle_push_fact(handle, f1.as_ptr(), f1.len()),
            BABELEA_OK
        );
        assert_eq!(
            babelea_draft_handle_push_fact(handle, f2.as_ptr(), f2.len()),
            BABELEA_OK
        );

        let cfg = BabeleaDraftConfig {
            min_suffix_len: 2,
            max_suffix_len: 8,
            max_depth: 12,
            max_branch: 4,
            max_nodes: 64,
        };
        let mut out_nodes = [BabeleaDraftNode::default(); BABELEA_MAX_TREE_NODES];
        let mut written = 0usize;

        let rc = babelea_draft_propose(
            handle,
            prefix.as_ptr(),
            prefix.len(),
            &cfg,
            out_nodes.as_mut_ptr(),
            out_nodes.len(),
            &mut written,
        );
        assert_eq!(rc, BABELEA_OK);
        assert!(written >= 6, "expected >= 6 draft nodes, got {written}");
        assert!(out_nodes[0].parent == -1 && out_nodes[0].depth == 1);

        // Default config via NULL cfg pointer must also succeed.
        let mut written_default = 0usize;
        let rc_def = babelea_draft_propose(
            handle,
            prefix.as_ptr(),
            prefix.len(),
            ptr::null(),
            out_nodes.as_mut_ptr(),
            out_nodes.len(),
            &mut written_default,
        );
        assert_eq!(rc_def, BABELEA_OK);
        assert!(written_default >= 6);

        // Buffer too small must fail closed and write 0 to out_written.
        let mut tiny = [BabeleaDraftNode::default(); 2];
        let mut tiny_written = 99usize;
        let rc_small = babelea_draft_propose(
            handle,
            prefix.as_ptr(),
            prefix.len(),
            &cfg,
            tiny.as_mut_ptr(),
            tiny.len(),
            &mut tiny_written,
        );
        assert_eq!(rc_small, BABELEA_ERR_BUFFER_TOO_SMALL);
        assert_eq!(tiny_written, 0);

        // Clear handle and verify empty proposal.
        assert_eq!(babelea_draft_handle_clear(handle), BABELEA_OK);
        let mut cleared_written = 42usize;
        assert_eq!(
            babelea_draft_propose(
                handle,
                prefix.as_ptr(),
                prefix.len(),
                ptr::null(),
                out_nodes.as_mut_ptr(),
                out_nodes.len(),
                &mut cleared_written,
            ),
            BABELEA_OK
        );
        assert_eq!(cleared_written, 0);

        babelea_draft_handle_free(handle);
    }
}

#[test]
fn ffi_fail_closed_null_pointer_and_bounds_guards() {
    let dummy_tokens = [10u32, 20, 30];
    let mut out_nodes = [BabeleaDraftNode::default(); 16];
    let mut written = 123usize;
    let mut mask_words = [0u64; BABELEA_VOCAB_200K_WORDS];

    unsafe {
        // Freeing null pointers must be safe no-ops.
        babelea_draft_handle_free(ptr::null_mut());
        babelea_dfa_handle_free(ptr::null_mut());

        // Draft handle null/zero checks.
        assert_eq!(babelea_draft_handle_clear(ptr::null_mut()), BABELEA_ERR_NULL_PTR);
        assert_eq!(
            babelea_draft_handle_push_fact(ptr::null_mut(), dummy_tokens.as_ptr(), 3),
            BABELEA_ERR_NULL_PTR
        );

        let draft = babelea_draft_handle_new();
        assert!(!draft.is_null());
        assert_eq!(
            babelea_draft_handle_push_fact(draft, ptr::null(), 3),
            BABELEA_ERR_NULL_PTR
        );
        assert_eq!(
            babelea_draft_handle_push_fact(draft, dummy_tokens.as_ptr(), 0),
            BABELEA_ERR_INVALID_LEN
        );
        assert_eq!(
            babelea_draft_propose(
                ptr::null(),
                dummy_tokens.as_ptr(),
                3,
                ptr::null(),
                out_nodes.as_mut_ptr(),
                out_nodes.len(),
                &mut written,
            ),
            BABELEA_ERR_NULL_PTR
        );
        assert_eq!(written, 0);
        assert_eq!(
            babelea_draft_propose(
                draft,
                ptr::null(),
                3,
                ptr::null(),
                out_nodes.as_mut_ptr(),
                out_nodes.len(),
                &mut written,
            ),
            BABELEA_ERR_NULL_PTR
        );
        assert_eq!(
            babelea_draft_propose(
                draft,
                dummy_tokens.as_ptr(),
                0,
                ptr::null(),
                out_nodes.as_mut_ptr(),
                out_nodes.len(),
                &mut written,
            ),
            BABELEA_ERR_INVALID_LEN
        );
        assert_eq!(
            babelea_draft_propose(
                draft,
                dummy_tokens.as_ptr(),
                3,
                ptr::null(),
                out_nodes.as_mut_ptr(),
                0,
                &mut written,
            ),
            BABELEA_ERR_INVALID_LEN
        );
        assert_eq!(
            babelea_draft_propose(
                draft,
                dummy_tokens.as_ptr(),
                3,
                ptr::null(),
                out_nodes.as_mut_ptr(),
                out_nodes.len(),
                ptr::null_mut(),
            ),
            BABELEA_ERR_NULL_PTR
        );
        babelea_draft_handle_free(draft);

        // DFA handle null/invalid checks.
        assert!(babelea_dfa_handle_new(ptr::null(), 1).is_null());
        let bad_utf8: [u8; 2] = [0xFF, 0xFE];
        let bad_span = BabeleaSpanInput {
            span_id_ptr: bad_utf8.as_ptr(),
            span_id_len: bad_utf8.len(),
            tokens_ptr: dummy_tokens.as_ptr(),
            tokens_len: dummy_tokens.len(),
            verbatim_ptr: b"hello".as_ptr(),
            verbatim_len: 5,
        };
        assert!(babelea_dfa_handle_new(&bad_span, 1).is_null());
        assert!(babelea_dfa_handle_new(&bad_span, 0).is_null());

        assert_eq!(
            babelea_dfa_vocab_mask(
                ptr::null(),
                BABELEA_DFA_FREE_PROSE,
                ptr::null(),
                0,
                mask_words.as_mut_ptr(),
                mask_words.len(),
            ),
            BABELEA_ERR_NULL_PTR
        );

        let tok = O200kTokenizer::new();
        let text = "Latency is 0.21 us in Babelea v0.4.0.";
        let toks = tok.encode_text(text);
        let good_span = BabeleaSpanInput {
            span_id_ptr: b"#s0".as_ptr(),
            span_id_len: 3,
            tokens_ptr: toks.as_ptr(),
            tokens_len: toks.len(),
            verbatim_ptr: text.as_ptr(),
            verbatim_len: text.len(),
        };
        let dfa = babelea_dfa_handle_new(&good_span, 1);
        assert!(!dfa.is_null());

        // Null output mask pointer
        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa,
                BABELEA_DFA_FREE_PROSE,
                ptr::null(),
                0,
                ptr::null_mut(),
                BABELEA_VOCAB_200K_WORDS,
            ),
            BABELEA_ERR_NULL_PTR
        );
        // Null recent_tokens with non-zero length
        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa,
                BABELEA_DFA_FREE_PROSE,
                ptr::null(),
                2,
                mask_words.as_mut_ptr(),
                mask_words.len(),
            ),
            BABELEA_ERR_NULL_PTR
        );
        // Output buffer too small (< 3125 words)
        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa,
                BABELEA_DFA_FREE_PROSE,
                ptr::null(),
                0,
                mask_words.as_mut_ptr(),
                BABELEA_VOCAB_200K_WORDS - 1,
            ),
            BABELEA_ERR_BUFFER_TOO_SMALL
        );
        // Invalid state discriminant
        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa,
                99,
                ptr::null(),
                0,
                mask_words.as_mut_ptr(),
                mask_words.len(),
            ),
            BABELEA_ERR_INVALID_STATE
        );

        babelea_dfa_handle_free(dfa);
    }
}

#[test]
fn ffi_dfa_vocab_mask_and_sub_15us_roundtrip_latency() {
    let tok = O200kTokenizer::new();
    let s0_text = "Babelea v0.4.0 achieves 0.21 us draft lookup and 0.14 us DFA masking.";
    let s1_text = "According to arXiv:2411.10666, SAM-Decoding achieves 2.3x lossless speedup.";
    let s0_toks = tok.encode_text(s0_text);
    let s1_toks = tok.encode_text(s1_text);

    let spans = [
        BabeleaSpanInput {
            span_id_ptr: b"#s0".as_ptr(),
            span_id_len: 3,
            tokens_ptr: s0_toks.as_ptr(),
            tokens_len: s0_toks.len(),
            verbatim_ptr: s0_text.as_ptr(),
            verbatim_len: s0_text.len(),
        },
        BabeleaSpanInput {
            span_id_ptr: b"#s1".as_ptr(),
            span_id_len: 3,
            tokens_ptr: s1_toks.as_ptr(),
            tokens_len: s1_toks.len(),
            verbatim_ptr: s1_text.as_ptr(),
            verbatim_len: s1_text.len(),
        },
    ];

    let draft = babelea_draft_handle_new();
    assert!(!draft.is_null());

    unsafe {
        assert_eq!(
            babelea_draft_handle_push_fact(draft, s0_toks.as_ptr(), s0_toks.len()),
            BABELEA_OK
        );
        assert_eq!(
            babelea_draft_handle_push_fact(draft, s1_toks.as_ptr(), s1_toks.len()),
            BABELEA_OK
        );

        let dfa = babelea_dfa_handle_new(spans.as_ptr(), spans.len());
        assert!(!dfa.is_null());

        let mut mask_words = [0u64; BABELEA_VOCAB_200K_WORDS];
        let mut out_nodes = [BabeleaDraftNode::default(); BABELEA_MAX_TREE_NODES];
        let mut written = 0usize;

        // 1. FreeProse: delimiter token must be suppressed, regular tokens allowed.
        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa,
                BABELEA_DFA_FREE_PROSE,
                ptr::null(),
                0,
                mask_words.as_mut_ptr(),
                mask_words.len(),
            ),
            BABELEA_OK
        );
        assert!(!bit_is_set(&mask_words, O200K_DELIMITER));
        assert!(bit_is_set(&mask_words, s0_toks[0]));

        // 2. SpanTagCitation: valid span start token allowed, random prose suppressed.
        let cite_start = tok.encode_text("#s0")[0];
        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa,
                BABELEA_DFA_SPAN_TAG_CITATION,
                ptr::null(),
                0,
                mask_words.as_mut_ptr(),
                mask_words.len(),
            ),
            BABELEA_OK
        );
        assert!(bit_is_set(&mask_words, cite_start));
        assert!(!bit_is_set(&mask_words, O200K_DELIMITER));

        // 3. VerbatimQuote & GroundedNumericOrIdentifier must succeed cleanly.
        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa,
                BABELEA_DFA_VERBATIM_QUOTE,
                ptr::null(),
                0,
                mask_words.as_mut_ptr(),
                mask_words.len(),
            ),
            BABELEA_OK
        );
        assert!(bit_is_set(&mask_words, s0_toks[0]));

        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa,
                BABELEA_DFA_GROUNDED_NUMERIC_OR_IDENTIFIER,
                ptr::null(),
                0,
                mask_words.as_mut_ptr(),
                mask_words.len(),
            ),
            BABELEA_OK
        );
        let num_start = tok.encode_text("0.21")[0];
        assert!(bit_is_set(&mask_words, num_start));

        // 4. Latency check: combined draft_propose + dfa_vocab_mask roundtrip.
        let prefix = tok.encode_text("According to arXiv:");
        // Warm up caches.
        for _ in 0..32 {
            assert_eq!(
                babelea_draft_propose(
                    draft,
                    prefix.as_ptr(),
                    prefix.len(),
                    ptr::null(),
                    out_nodes.as_mut_ptr(),
                    out_nodes.len(),
                    &mut written,
                ),
                BABELEA_OK
            );
            assert_eq!(
                babelea_dfa_vocab_mask(
                    dfa,
                    BABELEA_DFA_SPAN_TAG_CITATION,
                    ptr::null(),
                    0,
                    mask_words.as_mut_ptr(),
                    mask_words.len(),
                ),
                BABELEA_OK
            );
        }

        const ITERS: u32 = 2_000;
        let t0 = Instant::now();
        for _ in 0..ITERS {
            let rc1 = babelea_draft_propose(
                draft,
                prefix.as_ptr(),
                prefix.len(),
                ptr::null(),
                out_nodes.as_mut_ptr(),
                out_nodes.len(),
                &mut written,
            );
            let rc2 = babelea_dfa_vocab_mask(
                dfa,
                BABELEA_DFA_SPAN_TAG_CITATION,
                ptr::null(),
                0,
                mask_words.as_mut_ptr(),
                mask_words.len(),
            );
            debug_assert_eq!(rc1, BABELEA_OK);
            debug_assert_eq!(rc2, BABELEA_OK);
        }
        let elapsed = t0.elapsed();
        let avg_us = elapsed.as_secs_f64() * 1_000_000.0 / (ITERS as f64);
        assert!(written > 0);
        // Release / optimized builds must stay well below 15 us per combined FFI roundtrip.
        #[cfg(not(debug_assertions))]
        assert!(
            avg_us < 15.0,
            "FFI combined roundtrip latency {avg_us:.2} us exceeded 15 us budget"
        );
        // Even in unoptimized debug builds, verify sane upper bound so regressions are caught.
        #[cfg(debug_assertions)]
        assert!(
            avg_us < 250.0,
            "FFI debug roundtrip latency {avg_us:.2} us unexpectedly high"
        );

        babelea_dfa_handle_free(dfa);
        babelea_draft_handle_free(draft);
    }
}

#[test]
fn ffi_uninitialized_and_unaligned_output_buffers() {
    use std::mem::MaybeUninit;

    let tok = O200kTokenizer::new();
    let s0_text = "Babelea v0.4.0 achieves 0.21 us draft lookup and 0.14 us DFA masking.";
    let s0_toks = tok.encode_text(s0_text);
    let prefix = tok.encode_text("Babelea v0.4.0 achieves");

    let draft = babelea_draft_handle_new();
    assert!(!draft.is_null());

    let span = BabeleaSpanInput {
        span_id_ptr: b"#s0".as_ptr(),
        span_id_len: 3,
        tokens_ptr: s0_toks.as_ptr(),
        tokens_len: s0_toks.len(),
        verbatim_ptr: s0_text.as_ptr(),
        verbatim_len: s0_text.len(),
    };

    unsafe {
        assert_eq!(
            babelea_draft_handle_push_fact(draft, s0_toks.as_ptr(), s0_toks.len()),
            BABELEA_OK
        );

        // 1. Uninitialized BabeleaDraftNode output buffer (no pre-initialization).
        let mut uninit_nodes: [MaybeUninit<BabeleaDraftNode>; BABELEA_MAX_TREE_NODES] =
            [MaybeUninit::uninit(); BABELEA_MAX_TREE_NODES];
        let mut written = 0usize;
        assert_eq!(
            babelea_draft_propose(
                draft,
                prefix.as_ptr(),
                prefix.len(),
                ptr::null(),
                uninit_nodes.as_mut_ptr().cast::<BabeleaDraftNode>(),
                uninit_nodes.len(),
                &mut written,
            ),
            BABELEA_OK
        );
        assert!(written > 0 && written <= BABELEA_MAX_TREE_NODES);
        for slot in &uninit_nodes[..written] {
            let node = slot.assume_init();
            assert_eq!(node.reserved, 0);
            assert!(node.depth >= 1);
        }

        // 2. Uninitialized aligned u64 bitmask buffer.
        let dfa = babelea_dfa_handle_new(&span, 1);
        assert!(!dfa.is_null());

        let mut uninit_mask: [MaybeUninit<u64>; BABELEA_VOCAB_200K_WORDS] =
            [MaybeUninit::uninit(); BABELEA_VOCAB_200K_WORDS];
        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa,
                BABELEA_DFA_SPAN_TAG_CITATION,
                ptr::null(),
                0,
                uninit_mask.as_mut_ptr().cast::<u64>(),
                uninit_mask.len(),
            ),
            BABELEA_OK
        );
        let mut aligned_words = [0u64; BABELEA_VOCAB_200K_WORDS];
        for (dst, src) in aligned_words.iter_mut().zip(uninit_mask.iter()) {
            *dst = src.assume_init();
        }
        let cite_start = tok.encode_text("#s0")[0];
        assert!(bit_is_set(&aligned_words, cite_start));
        assert!(!bit_is_set(&aligned_words, O200K_DELIMITER));

        // 3. Uninitialized AND deliberately unaligned (+1 byte) bitmask buffer.
        const UNALIGNED_BYTES: usize = BABELEA_VOCAB_200K_WORDS * 8 + 16;
        let mut unaligned_buf: Vec<MaybeUninit<u8>> = vec![MaybeUninit::uninit(); UNALIGNED_BYTES];
        let base_ptr = unaligned_buf.as_mut_ptr().cast::<u8>();
        let offset = if (base_ptr as usize) % 8 == 0 { 1 } else { 0 };
        let unaligned_u64_ptr = base_ptr.add(offset).cast::<u64>();
        assert_ne!((unaligned_u64_ptr as usize) % 8, 0);

        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa,
                BABELEA_DFA_SPAN_TAG_CITATION,
                ptr::null(),
                0,
                unaligned_u64_ptr,
                BABELEA_VOCAB_200K_WORDS,
            ),
            BABELEA_OK
        );
        let mut roundtrip_words = [0u64; BABELEA_VOCAB_200K_WORDS];
        ptr::copy_nonoverlapping(
            base_ptr.add(offset),
            roundtrip_words.as_mut_ptr().cast::<u8>(),
            BABELEA_VOCAB_200K_WORDS * 8,
        );
        assert_eq!(roundtrip_words, aligned_words);

        // 4. Reject slice-length overflows (> isize::MAX / size_of::<T>()).
        assert_eq!(
            babelea_draft_handle_push_fact(draft, s0_toks.as_ptr(), usize::MAX),
            BABELEA_ERR_INVALID_LEN
        );
        assert_eq!(
            babelea_draft_propose(
                draft,
                prefix.as_ptr(),
                usize::MAX,
                ptr::null(),
                uninit_nodes.as_mut_ptr().cast::<BabeleaDraftNode>(),
                uninit_nodes.len(),
                &mut written,
            ),
            BABELEA_ERR_INVALID_LEN
        );
        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa,
                BABELEA_DFA_FREE_PROSE,
                s0_toks.as_ptr(),
                usize::MAX,
                uninit_mask.as_mut_ptr().cast::<u64>(),
                uninit_mask.len(),
            ),
            BABELEA_ERR_INVALID_LEN
        );

        babelea_dfa_handle_free(dfa);
        babelea_draft_handle_free(draft);
    }
}

#[cfg(unix)]
#[test]
fn ffi_c_header_links_and_executes_against_cdylib() {
    use std::fs;
    use std::path::PathBuf;
    use std::process::Command;

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let lib_name = if cfg!(target_os = "macos") {
        "libbabelea.dylib"
    } else {
        "libbabelea.so"
    };

    // Locate an already-built cdylib near the test binary or in CARGO_TARGET_DIR;
    // otherwise build `--lib` into a dedicated temp target directory (avoiding Cargo lock).
    let mut candidate_dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(5) {
            candidate_dirs.push(ancestor.to_path_buf());
        }
    }
    if let Ok(tdir) = std::env::var("CARGO_TARGET_DIR") {
        candidate_dirs.push(PathBuf::from(&tdir).join("debug"));
        candidate_dirs.push(PathBuf::from(&tdir).join("release"));
    }

    let lib_dir = if let Some(found) = candidate_dirs
        .into_iter()
        .find(|d| d.join(lib_name).is_file())
    {
        found
    } else {
        let isolated_target = std::env::temp_dir().join("babelea_cdylib_smoke_target");
        let cargo_bin = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
        let status = Command::new(&cargo_bin)
            .args(["build", "--lib"])
            .current_dir(&manifest_dir)
            .env("CARGO_TARGET_DIR", &isolated_target)
            .env("CARGO_PROFILE_DEV_DEBUG", "0")
            .status()
            .expect("failed to invoke cargo build --lib");
        assert!(status.success(), "cargo build --lib failed");
        isolated_target.join("debug")
    };
    assert!(
        lib_dir.join(lib_name).is_file(),
        "expected cdylib artifact {} in {}",
        lib_name,
        lib_dir.display()
    );

    let work_dir = std::env::temp_dir().join(format!(
        "babelea_c_ffi_smoke_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&work_dir);
    fs::create_dir_all(&work_dir).expect("create temp dir");

    let c_src = work_dir.join("smoke.c");
    let c_bin = work_dir.join("smoke");
    fs::write(
        &c_src,
        r##"
#include "babelea.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    BabeleaDraftHandle *draft = babelea_draft_handle_new();
    if (!draft) return 1;

    const uint32_t fact[] = { 101u, 202u, 303u, 404u, 505u, 606u };
    if (babelea_draft_handle_push_fact(draft, fact, 6) != BABELEA_OK) return 2;

    /* Deliberately uninitialized stack buffers per C-ABI contract */
    BabeleaDraftNode nodes[BABELEA_MAX_TREE_NODES];
    size_t written = 0;
    const uint32_t prefix[] = { 101u, 202u };
    if (babelea_draft_propose(draft, prefix, 2, NULL, nodes, BABELEA_MAX_TREE_NODES, &written) != BABELEA_OK) {
        return 3;
    }
    if (written == 0 || nodes[0].token != 303u || nodes[0].parent != -1 || nodes[0].depth != 1) {
        return 4;
    }
    babelea_draft_handle_free(draft);

    const char *sid = "#s0";
    const char *text = "Babelea v0.4.0 achieves 0.21 us lookup.";
    BabeleaSpanInput span = {
        (const uint8_t *)sid,
        strlen(sid),
        fact,
        6,
        (const uint8_t *)text,
        strlen(text)
    };
    BabeleaDfaHandle *dfa = babelea_dfa_handle_new(&span, 1);
    if (!dfa) return 5;

    uint64_t mask[BABELEA_VOCAB_200K_WORDS];
    if (babelea_dfa_vocab_mask(dfa, BABELEA_DFA_FREE_PROSE, NULL, 0, mask, BABELEA_VOCAB_200K_WORDS) != BABELEA_OK) {
        return 6;
    }
    if ((mask[101u >> 6] & (1ULL << (101u & 63u))) == 0) {
        return 7;
    }
    babelea_dfa_handle_free(dfa);
    return 0;
}
"##,
    )
    .expect("write smoke.c");

    let cc_out = Command::new("cc")
        .arg("-std=c11")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-Werror")
        .arg("-I")
        .arg(manifest_dir.join("include"))
        .arg(&c_src)
        .arg("-L")
        .arg(&lib_dir)
        .arg("-lbabelea")
        .arg(format!("-Wl,-rpath,{}", lib_dir.display()))
        .arg("-o")
        .arg(&c_bin)
        .output()
        .expect("failed to invoke cc");
    assert!(
        cc_out.status.success(),
        "C smoke compilation failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&cc_out.stdout),
        String::from_utf8_lossy(&cc_out.stderr)
    );

    let run_out = Command::new(&c_bin)
        .output()
        .expect("failed to execute C smoke binary");
    let _ = fs::remove_dir_all(&work_dir);
    assert!(
        run_out.status.success(),
        "C smoke binary failed with status {:?}:\nstdout: {}\nstderr: {}",
        run_out.status.code(),
        String::from_utf8_lossy(&run_out.stdout),
        String::from_utf8_lossy(&run_out.stderr)
    );
}
