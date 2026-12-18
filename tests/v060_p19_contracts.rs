//! Phase 19 (`#153`) integration & adversarial boundary suite for `babelea::infinite`.

use babelea::atomize::span_scope::TAG_SPAN_SCOPE;
use babelea::bpack_compress::{TAG_COMPRESSED_SECTION_TABLE, TAG_HEADER_AND_DIR};
use babelea::code::constraint_atoms::TAG_CONSTRAINT_ATOMS;
use babelea::infinite::{
    infinite_extension_tag_name, is_infinite_extension_tag, sha256_digest, sha256_prefix_8,
    validate_candidate_tree, ActiveEpochFilter, AllActiveEpochFilter, BiTemporalWindow,
    DraftCandidateNode, DraftProposalSummary, EpochFrameLayout, EpochId, ExternalDraftProposal,
    InfiniteContractError, LosslessSpanPtr, MtpShortBranch, NullDraftProposal, SummaryNodeId,
    EPOCH_OPEN, INFINITE_EXTENSION_TAGS, MAX_DRAFT_CANDIDATE_NODES, MAX_LEGACY_BPACK_TAG,
    MAX_MTP_BRANCH_TOKENS, TAG_BITEMPORAL_EPOCH, TAG_POLAR_QJL_INDEX, TAG_SUFFIX_AUTOMATON,
    TAG_SUMMARY_DAG,
};
use babelea::ingest::biba_manifest::{
    TrustTier, TRUST_MASK_ACTIVE_ALL, TRUST_MASK_VERIFIED_DEFAULT,
};
use babelea::reasoning::concept_csr::TAG_CONCEPT_CSR;
use babelea::reasoning::multi_phonetic::TAG_PHONETIC_INDEX;
use babelea::reasoning::ppmi_csr::TAG_PPMI_CSR;

#[test]
fn bpack_tags_21_to_24_do_not_collide_with_tags_0_to_20() {
    // Verify exported legacy section tags remain within 0..=20.
    let exported_legacy = [
        TAG_HEADER_AND_DIR,
        TAG_PHONETIC_INDEX,
        TAG_SPAN_SCOPE,
        TAG_PPMI_CSR,
        TAG_CONCEPT_CSR,
        TAG_CONSTRAINT_ATOMS,
        TAG_COMPRESSED_SECTION_TABLE,
    ];
    for tag in exported_legacy {
        assert!(
            tag <= MAX_LEGACY_BPACK_TAG,
            "legacy tag {tag} exceeded MAX_LEGACY_BPACK_TAG"
        );
        assert!(
            !is_infinite_extension_tag(tag),
            "legacy tag {tag} collided with infinite extension range"
        );
    }

    // Exhaustively check 1..=20 non-collision.
    for legacy_tag in 1..=20u32 {
        assert!(!is_infinite_extension_tag(legacy_tag));
        assert!(!INFINITE_EXTENSION_TAGS.contains(&legacy_tag));
        assert_eq!(infinite_extension_tag_name(legacy_tag), None);
    }

    // Verify exact values, uniqueness, and names of 21..=24.
    assert_eq!(
        INFINITE_EXTENSION_TAGS,
        [21, 22, 23, 24],
        "Phase 19 tags must reserve 21..=24 in deterministic order"
    );
    assert_eq!(TAG_SUMMARY_DAG, 21);
    assert_eq!(TAG_BITEMPORAL_EPOCH, 22);
    assert_eq!(TAG_POLAR_QJL_INDEX, 23);
    assert_eq!(TAG_SUFFIX_AUTOMATON, 24);

    for (i, &ti) in INFINITE_EXTENSION_TAGS.iter().enumerate() {
        assert!(is_infinite_extension_tag(ti));
        assert!(infinite_extension_tag_name(ti).is_some());
        for &tj in &INFINITE_EXTENSION_TAGS[i + 1..] {
            assert_ne!(ti, tj, "duplicate extension tag {ti}");
        }
    }

    assert!(!is_infinite_extension_tag(0));
    assert!(!is_infinite_extension_tag(25));
    assert!(!is_infinite_extension_tag(u32::MAX));
}

#[test]
fn fixed_struct_sizes_and_wire_constants_are_stable() {
    assert_eq!(core::mem::size_of::<EpochId>(), EpochId::WIRE_BYTES);
    assert_eq!(EpochId::WIRE_BYTES, 4);

    assert_eq!(
        core::mem::size_of::<BiTemporalWindow>(),
        BiTemporalWindow::WIRE_BYTES
    );
    assert_eq!(BiTemporalWindow::WIRE_BYTES, 8);

    assert_eq!(
        core::mem::size_of::<SummaryNodeId>(),
        SummaryNodeId::WIRE_BYTES
    );
    assert_eq!(SummaryNodeId::WIRE_BYTES, 4);

    assert_eq!(
        core::mem::size_of::<LosslessSpanPtr>(),
        LosslessSpanPtr::WIRE_BYTES
    );
    assert_eq!(LosslessSpanPtr::WIRE_BYTES, 32);

    assert_eq!(
        core::mem::size_of::<EpochFrameLayout>(),
        EpochFrameLayout::WIRE_BYTES
    );
    assert_eq!(EpochFrameLayout::WIRE_BYTES, 28);

    assert_eq!(
        core::mem::size_of::<MtpShortBranch>(),
        MtpShortBranch::WIRE_BYTES
    );
    assert_eq!(MtpShortBranch::WIRE_BYTES, 20);
    assert_eq!(core::mem::align_of::<MtpShortBranch>(), 4);
    assert_eq!(
        core::mem::size_of::<[u32; 4]>()
            + core::mem::size_of::<u8>()
            + core::mem::size_of::<u8>()
            + core::mem::size_of::<i16>(),
        core::mem::size_of::<MtpShortBranch>(),
        "MtpShortBranch must have zero implicit compiler padding bytes"
    );
    assert_eq!(core::mem::offset_of!(MtpShortBranch, tokens), 0);
    assert_eq!(core::mem::offset_of!(MtpShortBranch, len), 16);
    assert_eq!(core::mem::offset_of!(MtpShortBranch, reserved), 17);
    assert_eq!(core::mem::offset_of!(MtpShortBranch, logprob_q8), 18);

    assert_eq!(
        core::mem::size_of::<DraftCandidateNode>(),
        DraftCandidateNode::WIRE_BYTES
    );
    assert_eq!(DraftCandidateNode::WIRE_BYTES, 12);
    assert_eq!(core::mem::align_of::<DraftCandidateNode>(), 4);
    assert_eq!(
        core::mem::size_of::<u32>()
            + core::mem::size_of::<i16>()
            + core::mem::size_of::<u8>()
            + core::mem::size_of::<u8>()
            + core::mem::size_of::<u16>()
            + core::mem::size_of::<[u8; 2]>(),
        core::mem::size_of::<DraftCandidateNode>(),
        "DraftCandidateNode must have zero implicit compiler padding bytes"
    );
    assert_eq!(core::mem::offset_of!(DraftCandidateNode, token), 0);
    assert_eq!(core::mem::offset_of!(DraftCandidateNode, parent), 4);
    assert_eq!(core::mem::offset_of!(DraftCandidateNode, depth), 6);
    assert_eq!(core::mem::offset_of!(DraftCandidateNode, reserved0), 7);
    assert_eq!(core::mem::offset_of!(DraftCandidateNode, score_q8), 8);
    assert_eq!(core::mem::offset_of!(DraftCandidateNode, reserved1), 10);
}

#[test]
fn epoch_id_and_summary_node_id_wire_and_overflow_contracts() {
    assert_eq!(EPOCH_OPEN, u32::MAX);
    assert!(EpochId::OPEN.is_open());
    assert!(!EpochId::OPEN.is_concrete());

    let e = EpochId::new(17);
    assert_eq!(e.get(), 17);
    assert_eq!(e.checked_add(5), Some(EpochId(22)));
    assert_eq!(e.checked_sub(17), Some(EpochId::GENESIS));
    assert_eq!(e.checked_sub(18), None);
    assert_eq!(
        e.try_sub(18),
        Err(InfiniteContractError::EpochUnderflow {
            epoch: 17,
            delta: 18
        })
    );

    // Concrete epochs must never step into EPOCH_OPEN (u32::MAX).
    let near_open = EpochId(EPOCH_OPEN - 2);
    assert_eq!(near_open.checked_next(), Some(EpochId(EPOCH_OPEN - 1)));
    assert_eq!(near_open.checked_add(2), None);
    assert_eq!(
        EpochId(EPOCH_OPEN - 1).try_next(),
        Err(InfiniteContractError::EpochOverflow {
            epoch: EPOCH_OPEN - 1,
            delta: 1,
        })
    );
    assert_eq!(EpochId::OPEN.checked_distance_since(EpochId::GENESIS), None);

    // Wire roundtrip & slice length rejection.
    let e_wire = EpochId(0x1234_5678).to_le_bytes();
    assert_eq!(e_wire, [0x78, 0x56, 0x34, 0x12]);
    assert_eq!(EpochId::from_le_bytes(e_wire), Ok(EpochId(0x1234_5678)));
    assert_eq!(
        EpochId::from_le_slice(&e_wire[..3]),
        Err(InfiniteContractError::InvalidWireLength {
            expected: 4,
            actual: 3,
        })
    );

    let s = SummaryNodeId::new(0x00AB_CDEF);
    assert!(!s.is_none());
    assert!(SummaryNodeId::NONE.is_none());
    assert_eq!(s.get(), 0x00AB_CDEF);
    assert_eq!(SummaryNodeId::from_le_bytes(s.to_le_bytes()), Ok(s));
    assert_eq!(
        SummaryNodeId::from_le_slice(&[1, 2, 3, 4, 5]),
        Err(InfiniteContractError::InvalidWireLength {
            expected: 4,
            actual: 5,
        })
    );
}

#[test]
fn bitemporal_window_8b_wire_roundtrip_inverted_rejection_and_filter() {
    // Open window [3, EPOCH_OPEN).
    let open_win = BiTemporalWindow::open_from(3);
    assert_eq!(BiTemporalWindow::try_open_from(3), Ok(open_win));
    assert!(open_win.is_open());
    assert!(!open_win.is_empty());

    // try_open_from rejects EPOCH_OPEN, whereas open_from(EPOCH_OPEN) is degenerate/empty.
    assert_eq!(
        BiTemporalWindow::try_open_from(EPOCH_OPEN),
        Err(InfiniteContractError::InvalidConcreteEpoch { epoch: EPOCH_OPEN })
    );
    let max_concrete_open = BiTemporalWindow::try_open_from(EPOCH_OPEN - 1).unwrap();
    assert!(max_concrete_open.is_open());
    assert!(!max_concrete_open.is_empty());
    assert!(max_concrete_open.is_active_at(EPOCH_OPEN - 1));
    let degenerate = BiTemporalWindow::open_from(EPOCH_OPEN);
    assert!(!degenerate.is_open());
    assert!(degenerate.is_empty());
    assert!(!open_win.is_active_at(2));
    assert!(open_win.is_active_at(3));
    assert!(open_win.is_active_at(EPOCH_OPEN - 1));
    assert!(!open_win.is_active_at(EPOCH_OPEN));

    let wire = open_win.to_le_bytes();
    assert_eq!(wire, [3, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF]);
    assert_eq!(BiTemporalWindow::from_le_bytes(wire), Ok(open_win));

    // Non-destructive MUC invalidation at epoch 9 -> [3, 9).
    let retired = open_win.invalidate_at(9).unwrap();
    assert!(!retired.is_open());
    assert!(retired.is_active_at(3));
    assert!(retired.is_active_at(8));
    assert!(!retired.is_active_at(9));
    assert_eq!(
        BiTemporalWindow::from_le_slice(&retired.to_le_bytes()),
        Ok(retired)
    );

    // Zero-width retracted interval [5, 5) is structurally valid but inactive everywhere.
    let zero_win = BiTemporalWindow::new(5, 5).unwrap();
    assert!(zero_win.is_empty());
    assert!(!zero_win.is_active_at(4));
    assert!(!zero_win.is_active_at(5));
    assert_eq!(
        BiTemporalWindow::from_le_bytes(zero_win.to_le_bytes()),
        Ok(zero_win)
    );

    // Retiring before valid_from must fail closed.
    assert_eq!(
        open_win.invalidate_at(2),
        Err(InfiniteContractError::InvertedBiTemporalWindow {
            valid_from: 3,
            invalid_at: 2,
        })
    );

    // Inverted wire payload (valid_from = 100, invalid_at = 99) must fail closed on decode.
    let mut bad_wire = [0u8; 8];
    bad_wire[0..4].copy_from_slice(&100u32.to_le_bytes());
    bad_wire[4..8].copy_from_slice(&99u32.to_le_bytes());
    assert_eq!(
        BiTemporalWindow::from_le_bytes(bad_wire),
        Err(InfiniteContractError::InvertedBiTemporalWindow {
            valid_from: 100,
            invalid_at: 99,
        })
    );
    assert_eq!(
        BiTemporalWindow::from_le_slice(&bad_wire[..7]),
        Err(InfiniteContractError::InvalidWireLength {
            expected: 8,
            actual: 7,
        })
    );

    // ActiveEpochFilter trait checks (AllActiveEpochFilter + slice filter + &dyn dispatch).
    let all_active = AllActiveEpochFilter;
    assert!(all_active.is_fact_active(0, 0));
    assert!(all_active.is_fact_active(999_999, 42));

    let table = [
        BiTemporalWindow::new(0, 4).unwrap(),
        BiTemporalWindow::open_from(4),
    ];
    let dyn_filter: &dyn ActiveEpochFilter = &table;
    assert!(dyn_filter.is_fact_active(0, 3));
    assert!(!dyn_filter.is_fact_active(0, 4));
    assert!(!dyn_filter.is_fact_active(1, 3));
    assert!(dyn_filter.is_fact_active(1, 4));
    // Out-of-bounds dense_id fails closed to false.
    assert!(!dyn_filter.is_fact_active(2, 4));
    assert!(!dyn_filter.is_fact_active(u32::MAX, 0));
}

#[test]
fn lossless_span_ptr_32b_wire_overflow_and_sha256_verification() {
    // Multi-block SHA-256 boundary checks (0B, 55B, 56B, 64B, 129B).
    let msg55 = [b'a'; 55];
    let msg56 = [b'a'; 56];
    let msg64 = [b'b'; 64];
    let msg129 = [b'c'; 129];
    assert_ne!(sha256_prefix_8(&msg55), sha256_prefix_8(&msg56));
    assert_ne!(sha256_digest(&msg64), sha256_digest(&msg129));

    let mut bsrc = Vec::from(&b"/* prologue */\n"[..]);
    let span_offset = bsrc.len() as u64;
    let payload = b"pub struct PolarQjlBucket { pub norm_fp16: u16, pub signs: u64 }\n";
    bsrc.extend_from_slice(payload);
    bsrc.extend_from_slice(b"/* epilogue */\n");

    let ptr = LosslessSpanPtr::from_bsrc_slice(&bsrc, span_offset, payload.len() as u32, 512, 24)
        .expect("valid span pointer");
    assert_eq!(
        ptr.checked_byte_end(),
        Ok(span_offset + payload.len() as u64)
    );
    assert_eq!(ptr.checked_token_end(), Ok(536));

    // 32B wire roundtrip via both encode_32/decode_32 and to_le_bytes/from_le_bytes.
    let wire = ptr.encode_32();
    assert_eq!(wire, ptr.to_le_bytes());
    assert_eq!(&wire[28..32], &[0, 0, 0, 0]);
    let roundtrip = LosslessSpanPtr::decode_32(wire).unwrap();
    assert_eq!(roundtrip, ptr);
    assert_eq!(LosslessSpanPtr::from_le_bytes(wire), Ok(ptr));
    assert_eq!(LosslessSpanPtr::from_le_slice(&wire), Ok(ptr));

    // Verified extraction against full .bsrc and standalone span bytes.
    let extracted = roundtrip.verify_in_bsrc(&bsrc).unwrap();
    assert_eq!(extracted, payload);
    assert!(roundtrip.verify_span_bytes(payload).is_ok());
    assert_eq!(
        roundtrip.verify_span_bytes(&payload[..payload.len() - 1]),
        Err(InfiniteContractError::SpanLengthMismatch {
            expected: payload.len(),
            actual: payload.len() - 1,
        })
    );

    // Reserved padding tamper at byte 31 fails closed.
    let mut dirty_pad = wire;
    dirty_pad[31] = 0x80;
    assert_eq!(
        LosslessSpanPtr::decode_32(dirty_pad),
        Err(InfiniteContractError::NonZeroReservedBytes { offset: 28 })
    );

    // u64 byte range overflow rejection on new and decode_32.
    assert_eq!(
        LosslessSpanPtr::new(u64::MAX - 3, 4, 0, 1, [0; 8]),
        Err(InfiniteContractError::SpanByteRangeOverflow {
            bsrc_offset: u64::MAX - 3,
            byte_len: 4,
        })
    );
    let mut byte_ovf_wire = wire;
    byte_ovf_wire[0..8].copy_from_slice(&u64::MAX.to_le_bytes());
    byte_ovf_wire[8..12].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        LosslessSpanPtr::decode_32(byte_ovf_wire),
        Err(InfiniteContractError::SpanByteRangeOverflow {
            bsrc_offset: u64::MAX,
            byte_len: 1,
        })
    );

    // u32 token range overflow rejection on new and decode_32.
    assert_eq!(
        LosslessSpanPtr::new(0, 8, u32::MAX - 1, 2, [0; 8]),
        Err(InfiniteContractError::SpanTokenRangeOverflow {
            token_start: u32::MAX - 1,
            token_len: 2,
        })
    );
    let mut tok_ovf_wire = wire;
    tok_ovf_wire[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    tok_ovf_wire[16..20].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        LosslessSpanPtr::decode_32(tok_ovf_wire),
        Err(InfiniteContractError::SpanTokenRangeOverflow {
            token_start: u32::MAX,
            token_len: 1,
        })
    );

    // Out-of-bounds .bsrc slice rejection.
    assert_eq!(
        LosslessSpanPtr::from_bsrc_slice(&bsrc, (bsrc.len() - 4) as u64, 5, 0, 1),
        Err(InfiniteContractError::SpanOutOfBounds {
            bsrc_offset: (bsrc.len() - 4) as u64,
            byte_len: 5,
            source_len: bsrc.len(),
        })
    );

    // Single-bit .bsrc corruption fails closed with SpanSha256PrefixMismatch.
    let mut corrupted = bsrc.clone();
    corrupted[span_offset as usize + 5] ^= 0x04;
    assert!(matches!(
        roundtrip.verify_in_bsrc(&corrupted),
        Err(InfiniteContractError::SpanSha256PrefixMismatch { .. })
    ));
}

#[test]
fn epoch_frame_layout_contiguity_budget_overflow_and_monotonicity() {
    let layout = EpochFrameLayout::new(200, 600, 100, 50, 150, 25, 3).unwrap();
    assert_eq!(layout.total_bytes(), Ok(900));
    assert_eq!(layout.total_tokens(), Ok(225));
    assert_eq!(layout.prefix_stable_bytes(), Ok(800));
    assert_eq!(layout.prefix_stable_tokens(), Ok(200));
    assert_eq!(layout.tier_byte_ranges(), Ok((0..200, 200..800, 800..900)));
    assert_eq!(layout.tier_token_ranges(), Ok((0..50, 50..200, 200..225)));

    // Budget boundary enforcement.
    assert_eq!(layout.validate_within_budget(225), Ok(()));
    assert_eq!(
        layout.validate_within_budget(224),
        Err(InfiniteContractError::EpochFrameBudgetExceeded {
            total_tokens: 225,
            hard_budget: 224,
        })
    );

    // 28-byte wire roundtrip.
    let wire = layout.to_le_bytes();
    assert_eq!(EpochFrameLayout::from_le_bytes(wire), Ok(layout));
    assert_eq!(
        EpochFrameLayout::from_le_slice(&wire[..27]),
        Err(InfiniteContractError::InvalidWireLength {
            expected: 28,
            actual: 27,
        })
    );

    // Concrete epoch guard & u32 cumulative overflow rejection.
    assert_eq!(
        EpochFrameLayout::new(10, 10, 10, 1, 1, 1, EPOCH_OPEN),
        Err(InfiniteContractError::InvalidConcreteEpoch { epoch: EPOCH_OPEN })
    );
    let ovf_bytes = EpochFrameLayout {
        frozen_bytes: u32::MAX,
        warm_bytes: 1,
        tail_bytes: 0,
        frozen_tokens: 10,
        warm_tokens: 10,
        tail_tokens: 0,
        epoch: 0,
    };
    assert_eq!(
        EpochFrameLayout::from_le_bytes(ovf_bytes.to_le_bytes()),
        Err(InfiniteContractError::EpochFrameOverflow { field: "bytes" })
    );
    let ovf_tokens = EpochFrameLayout {
        frozen_bytes: 10,
        warm_bytes: 10,
        tail_bytes: 0,
        frozen_tokens: u32::MAX - 5,
        warm_tokens: 3,
        tail_tokens: 3,
        epoch: 0,
    };
    assert_eq!(
        ovf_tokens.validate_within_budget(usize::MAX),
        Err(InfiniteContractError::EpochFrameOverflow { field: "tokens" })
    );

    // 32-bit wasm32 wrap-around probe (0x8000_0000 + 0x8000_0000 == 2^32, which wraps to 0 in u32)
    // must fail closed across total_*, prefix_stable_*, and tier_*_ranges.
    let wrap32 = EpochFrameLayout {
        frozen_bytes: 0x8000_0000,
        warm_bytes: 0x8000_0000,
        tail_bytes: 16,
        frozen_tokens: 0x8000_0000,
        warm_tokens: 0x8000_0000,
        tail_tokens: 4,
        epoch: 1,
    };
    assert_eq!(
        wrap32.prefix_stable_bytes(),
        Err(InfiniteContractError::EpochFrameOverflow { field: "bytes" })
    );
    assert_eq!(
        wrap32.total_bytes(),
        Err(InfiniteContractError::EpochFrameOverflow { field: "bytes" })
    );
    assert_eq!(
        wrap32.tier_byte_ranges(),
        Err(InfiniteContractError::EpochFrameOverflow { field: "bytes" })
    );
    assert_eq!(
        wrap32.prefix_stable_tokens(),
        Err(InfiniteContractError::EpochFrameOverflow { field: "tokens" })
    );
    assert_eq!(
        wrap32.total_tokens(),
        Err(InfiniteContractError::EpochFrameOverflow { field: "tokens" })
    );
    assert_eq!(
        wrap32.tier_token_ranges(),
        Err(InfiniteContractError::EpochFrameOverflow { field: "tokens" })
    );

    // Exact u32::MAX boundary succeeds on both 32-bit wasm32 and 64-bit targets without wrapping.
    let max_u32_layout = EpochFrameLayout::new(u32::MAX - 2, 1, 1, u32::MAX - 3, 2, 1, 0).unwrap();
    assert_eq!(max_u32_layout.total_bytes(), Ok(u32::MAX as usize));
    assert_eq!(max_u32_layout.total_tokens(), Ok(u32::MAX as usize));
    assert_eq!(
        max_u32_layout.tier_byte_ranges(),
        Ok((
            0..(u32::MAX as usize - 2),
            (u32::MAX as usize - 2)..(u32::MAX as usize - 1),
            (u32::MAX as usize - 1)..(u32::MAX as usize),
        ))
    );

    // Monotonic transition failures:
    // 1. Frozen tier mutated.
    let bad_frozen = EpochFrameLayout::new(201, 600, 120, 50, 150, 30, 3).unwrap();
    assert!(matches!(
        layout.validate_monotonic_transition(&bad_frozen),
        Err(InfiniteContractError::EpochFrameNonMonotonic { .. })
    ));
    // 2. Warm tier mutated within the same epoch.
    let bad_warm = EpochFrameLayout::new(200, 604, 120, 50, 151, 30, 3).unwrap();
    assert!(matches!(
        layout.validate_monotonic_transition(&bad_warm),
        Err(InfiniteContractError::EpochFrameNonMonotonic { .. })
    ));
    // 3. Tail shrank within the same epoch.
    let bad_tail = EpochFrameLayout::new(200, 600, 99, 50, 150, 25, 3).unwrap();
    assert!(matches!(
        layout.validate_monotonic_transition(&bad_tail),
        Err(InfiniteContractError::EpochFrameNonMonotonic { .. })
    ));
    // 4. Epoch regressed.
    let bad_epoch = EpochFrameLayout::new(200, 700, 0, 50, 175, 0, 2).unwrap();
    assert!(matches!(
        layout.validate_monotonic_transition(&bad_epoch),
        Err(InfiniteContractError::EpochFrameNonMonotonic { .. })
    ));
}

#[test]
fn mtp_short_branch_rejects_len_0_and_5_and_roundtrips_1_to_4() {
    assert_eq!(MAX_MTP_BRANCH_TOKENS, 4);

    // Construction rejection for len 0 and len 5.
    assert_eq!(
        MtpShortBranch::new(&[], -10),
        Err(InfiniteContractError::InvalidMtpBranchLen { len: 0 })
    );
    assert_eq!(
        MtpShortBranch::new(&[10, 20, 30, 40, 50], -10),
        Err(InfiniteContractError::InvalidMtpBranchLen { len: 5 })
    );

    // Direct struct & wire rejection for len 0 and len 5.
    for bad_len in [0u8, 5u8, u8::MAX] {
        let unvalidated = MtpShortBranch {
            tokens: [1, 2, 3, 4],
            len: bad_len,
            reserved: 0,
            logprob_q8: -128,
        };
        assert_eq!(
            unvalidated.validate(),
            Err(InfiniteContractError::InvalidMtpBranchLen { len: bad_len })
        );
        assert_eq!(
            unvalidated.active_tokens(),
            Err(InfiniteContractError::InvalidMtpBranchLen { len: bad_len })
        );
        assert_eq!(
            MtpShortBranch::from_le_bytes(unvalidated.to_le_bytes()),
            Err(InfiniteContractError::InvalidMtpBranchLen { len: bad_len })
        );
    }

    // Reserved byte 17 tamper fails closed on both struct validate() and wire decode.
    let valid = MtpShortBranch::new(&[11, 22, 33, 44], -512).unwrap();
    let dirty_reserved_struct = MtpShortBranch {
        reserved: 0x42,
        ..valid
    };
    assert_eq!(
        dirty_reserved_struct.validate(),
        Err(InfiniteContractError::NonZeroReservedBytes { offset: 17 })
    );
    let mut dirty = valid.to_le_bytes();
    dirty[17] = 1;
    assert_eq!(
        MtpShortBranch::from_le_bytes(dirty),
        Err(InfiniteContractError::NonZeroReservedBytes { offset: 17 })
    );

    // Non-zero inactive trailing token slots [len..4] must fail closed on struct validate(),
    // active_tokens(), and wire from_le_bytes() / from_le_slice(), while to_le_bytes()
    // canonically zeroes inactive slots >= len.
    let sample = [1001u32, 2002, 3003, 4004];
    for len in 1..=3usize {
        let canonical = MtpShortBranch::new(&sample[..len], -96).unwrap();
        for trailing_slot in len..MAX_MTP_BRANCH_TOKENS {
            let mut non_canonical_struct = canonical;
            non_canonical_struct.tokens[trailing_slot] = 0xDEAD_BEEF;
            assert_eq!(
                non_canonical_struct.validate(),
                Err(InfiniteContractError::NonZeroTrailingMtpSlots {
                    len: len as u8,
                    slot: trailing_slot,
                })
            );
            assert_eq!(
                non_canonical_struct.active_tokens(),
                Err(InfiniteContractError::NonZeroTrailingMtpSlots {
                    len: len as u8,
                    slot: trailing_slot,
                })
            );
            // to_le_bytes() scrubs trailing inactive garbage to canonical zero bytes.
            assert_eq!(non_canonical_struct.to_le_bytes(), canonical.to_le_bytes());

            // Tampered wire payload with non-zero bytes in trailing_slot fails closed on decode.
            let mut tampered_wire = canonical.to_le_bytes();
            let byte_off = trailing_slot * 4;
            tampered_wire[byte_off..byte_off + 4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
            assert_eq!(
                MtpShortBranch::from_le_bytes(tampered_wire),
                Err(InfiniteContractError::NonZeroTrailingMtpSlots {
                    len: len as u8,
                    slot: trailing_slot,
                })
            );
            assert_eq!(
                MtpShortBranch::from_le_slice(&tampered_wire),
                Err(InfiniteContractError::NonZeroTrailingMtpSlots {
                    len: len as u8,
                    slot: trailing_slot,
                })
            );
        }
    }

    // Valid roundtrips for all lengths 1..=4.
    for len in 1..=4usize {
        let branch = MtpShortBranch::new(&sample[..len], -(len as i16 * 64)).unwrap();
        assert_eq!(branch.active_tokens().unwrap(), &sample[..len]);
        let decoded = MtpShortBranch::from_le_slice(&branch.to_le_bytes()).unwrap();
        assert_eq!(decoded, branch);
    }
}

struct MockEpochTrustDrafter {
    entries: Vec<(u32, TrustTier, [u32; 2], [u32; 2])>,
}

impl ExternalDraftProposal for MockEpochTrustDrafter {
    fn propose_draft_candidates(
        &self,
        context_tail: &[u32],
        at_epoch: u32,
        epoch_filter: &dyn ActiveEpochFilter,
        allowed_trust_mask: u8,
        out_nodes: &mut [DraftCandidateNode],
    ) -> Result<DraftProposalSummary, InfiniteContractError> {
        if context_tail.len() < 2 || out_nodes.len() < 2 {
            return Ok(DraftProposalSummary::default());
        }
        let suffix = [
            context_tail[context_tail.len() - 2],
            context_tail[context_tail.len() - 1],
        ];
        for &(dense_id, tier, pat, cont) in &self.entries {
            if pat != suffix {
                continue;
            }
            if (allowed_trust_mask & tier.bit_mask()) == 0 {
                continue;
            }
            if !epoch_filter.is_fact_active(dense_id, at_epoch) {
                continue;
            }
            out_nodes[0] = DraftCandidateNode::new(cont[0], -1, 1, 224)?;
            out_nodes[1] = DraftCandidateNode::new(cont[1], 0, 2, 192)?;
            validate_candidate_tree(&out_nodes[..2])?;
            return Ok(DraftProposalSummary {
                written: 2,
                matched_suffix_len: 2,
                expected_accept_q8: 208,
            });
        }
        Ok(DraftProposalSummary::default())
    }
}

#[test]
fn draft_candidate_node_and_external_draft_proposal_epoch_biba_isolation() {
    // 12-byte wire roundtrip and adversarial rejections on DraftCandidateNode.
    let root = DraftCandidateNode::new(777, -1, 1, 250).unwrap();
    assert_eq!(
        DraftCandidateNode::from_le_bytes(root.to_le_bytes()),
        Ok(root)
    );

    let mut bad_pad = root.to_le_bytes();
    bad_pad[7] = 0xFF;
    assert_eq!(
        DraftCandidateNode::from_le_bytes(bad_pad),
        Err(InfiniteContractError::NonZeroReservedBytes { offset: 7 })
    );
    let mut bad_pad10 = root.to_le_bytes();
    bad_pad10[11] = 0x01;
    assert_eq!(
        DraftCandidateNode::from_le_bytes(bad_pad10),
        Err(InfiniteContractError::NonZeroReservedBytes { offset: 10 })
    );

    // Explicit C-ABI reserved0 / reserved1 fields enforced == 0 in validate_standalone & tree validation.
    let dirty_res0 = DraftCandidateNode {
        reserved0: 1,
        ..root
    };
    assert_eq!(
        dirty_res0.validate_standalone(0),
        Err(InfiniteContractError::NonZeroReservedBytes { offset: 7 })
    );
    assert_eq!(
        validate_candidate_tree(&[dirty_res0]),
        Err(InfiniteContractError::NonZeroReservedBytes { offset: 7 })
    );
    let dirty_res1 = DraftCandidateNode {
        reserved1: [0, 3],
        ..root
    };
    assert_eq!(
        dirty_res1.validate_standalone(0),
        Err(InfiniteContractError::NonZeroReservedBytes { offset: 10 })
    );
    assert_eq!(
        validate_candidate_tree(&[dirty_res1]),
        Err(InfiniteContractError::NonZeroReservedBytes { offset: 10 })
    );

    assert!(DraftCandidateNode::new(1, -2, 1, 10).is_err());
    assert!(DraftCandidateNode::new(1, -1, 0, 10).is_err());
    assert!(DraftCandidateNode::new(1, -1, 2, 10).is_err());
    assert!(DraftCandidateNode::new(1, 0, 1, 10).is_err());

    // Non-topological cycle / self-parent / depth jump / depth regression / u8::MAX depth / duplicate sibling / >128 capacity rejection.
    let self_cycle = [DraftCandidateNode {
        token: 1,
        parent: 0,
        depth: 2,
        reserved0: 0,
        score_q8: 100,
        reserved1: [0; 2],
    }];
    assert!(validate_candidate_tree(&self_cycle).is_err());

    let depth_jump = [
        DraftCandidateNode::new(1, -1, 1, 100).unwrap(),
        DraftCandidateNode {
            token: 2,
            parent: 0,
            depth: 3,
            reserved0: 0,
            score_q8: 90,
            reserved1: [0; 2],
        },
    ];
    assert!(validate_candidate_tree(&depth_jump).is_err());

    let depth_u8_max_mismatch = [
        DraftCandidateNode::new(1, -1, 1, 100).unwrap(),
        DraftCandidateNode::new(2, 0, u8::MAX, 90).unwrap(),
    ];
    assert!(matches!(
        validate_candidate_tree(&depth_u8_max_mismatch),
        Err(InfiniteContractError::InvalidDraftCandidateNode { index: 1, .. })
    ));

    let depth_stagnation = [
        DraftCandidateNode::new(1, -1, 1, 100).unwrap(),
        DraftCandidateNode::new(2, 0, 2, 95).unwrap(),
        DraftCandidateNode::new(3, 1, 2, 90).unwrap(),
    ];
    assert!(matches!(
        validate_candidate_tree(&depth_stagnation),
        Err(InfiniteContractError::InvalidDraftCandidateNode { index: 2, .. })
    ));

    // Duplicate root sibling (parent == -1, same token) must fail closed.
    let dup_root_sibling = [
        DraftCandidateNode::new(42, -1, 1, 220).unwrap(),
        DraftCandidateNode::new(42, -1, 1, 180).unwrap(),
    ];
    assert!(matches!(
        validate_candidate_tree(&dup_root_sibling),
        Err(InfiniteContractError::InvalidDraftCandidateNode { index: 1, .. })
    ));

    // Duplicate internal sibling (parent == 0, same token) must fail closed.
    let dup_internal_sibling = [
        DraftCandidateNode::new(10, -1, 1, 240).unwrap(),
        DraftCandidateNode::new(77, 0, 2, 200).unwrap(),
        DraftCandidateNode::new(88, 0, 2, 195).unwrap(),
        DraftCandidateNode::new(77, 0, 2, 180).unwrap(),
    ];
    assert!(matches!(
        validate_candidate_tree(&dup_internal_sibling),
        Err(InfiniteContractError::InvalidDraftCandidateNode { index: 3, .. })
    ));

    // Same token along parent->child chain or under distinct parents is valid.
    let valid_repeated_tokens = [
        DraftCandidateNode::new(10, -1, 1, 240).unwrap(),
        DraftCandidateNode::new(20, -1, 1, 220).unwrap(),
        DraftCandidateNode::new(10, 0, 2, 200).unwrap(),
        DraftCandidateNode::new(10, 1, 2, 190).unwrap(),
    ];
    assert!(validate_candidate_tree(&valid_repeated_tokens).is_ok());

    let oversized =
        vec![DraftCandidateNode::new(1, -1, 1, 100).unwrap(); MAX_DRAFT_CANDIDATE_NODES + 1];
    assert_eq!(
        validate_candidate_tree(&oversized),
        Err(InfiniteContractError::DraftTreeCapacityExceeded {
            count: MAX_DRAFT_CANDIDATE_NODES + 1,
            max: MAX_DRAFT_CANDIDATE_NODES,
        })
    );

    // NullDraftProposal returns empty summary cleanly.
    let mut buf = [DraftCandidateNode::default(); 8];
    assert_eq!(
        NullDraftProposal.propose_verified_candidates(
            &[10, 20],
            0,
            &AllActiveEpochFilter,
            &mut buf
        ),
        Ok(DraftProposalSummary::default())
    );

    // Decoupled ExternalDraftProposal masks retired epochs and L0Staging quarantine spans.
    let drafter = MockEpochTrustDrafter {
        entries: vec![
            // dense_id 0: L0Staging poisoned continuation (must be quarantined by default).
            (0, TrustTier::L0Staging, [10, 20], [666, 667]),
            // dense_id 1: L2Verified old API retired at epoch 5.
            (1, TrustTier::L2Verified, [10, 20], [100, 101]),
            // dense_id 2: L2Verified new API active from epoch 5 onward.
            (2, TrustTier::L2Verified, [10, 20], [200, 201]),
        ],
    };
    let windows = [
        BiTemporalWindow::open_from(0),
        BiTemporalWindow::new(0, 5).unwrap(),
        BiTemporalWindow::open_from(5),
    ];

    // At epoch 3 with verified mask: L0Staging (id 0) is quarantined, id 1 is active -> [100, 101].
    let sum_e3 = drafter
        .propose_verified_candidates(&[9, 10, 20], 3, &windows, &mut buf)
        .unwrap();
    assert_eq!(sum_e3.written, 2);
    assert_eq!(buf[0].token, 100);
    assert_eq!(buf[1].token, 101);

    // At epoch 5 with verified mask: id 1 is expired ([0, 5)), id 2 is active -> [200, 201].
    let sum_e5 = drafter
        .propose_draft_candidates(
            &[9, 10, 20],
            5,
            &windows,
            TRUST_MASK_VERIFIED_DEFAULT,
            &mut buf,
        )
        .unwrap();
    assert_eq!(sum_e5.written, 2);
    assert_eq!(buf[0].token, 200);
    assert_eq!(buf[1].token, 201);

    // Only when caller explicitly opts into TRUST_MASK_ACTIVE_ALL does L0Staging appear.
    let sum_all = drafter
        .propose_draft_candidates(&[9, 10, 20], 5, &windows, TRUST_MASK_ACTIVE_ALL, &mut buf)
        .unwrap();
    assert_eq!(sum_all.written, 2);
    assert_eq!(buf[0].token, 666);
}

#[test]
fn adversarial_c_abi_zero_padding_canonical_mtp_and_tree_edge_hardening() {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    fn hash64<T: Hash>(val: &T) -> u64 {
        let mut h = DefaultHasher::new();
        val.hash(&mut h);
        h.finish()
    }

    // 1. Canonical MtpShortBranch equality, hash, and wire byte isomorphism:
    // Any two validated MtpShortBranch values with identical active tokens and logprob_q8
    // have identical struct fields, identical hashes, and identical 20-byte LE encodings.
    let b1 = MtpShortBranch::new(&[55, 66], -120).unwrap();
    let b2 = MtpShortBranch::from_le_bytes(b1.to_le_bytes()).unwrap();
    assert_eq!(b1, b2);
    assert_eq!(hash64(&b1), hash64(&b2));
    assert_eq!(b1.reserved, 0);
    assert_eq!(b1.tokens, [55, 66, 0, 0]);

    // On little-endian targets, explicit reserved fields guarantee in-memory #[repr(C)] bytes
    // match canonical to_le_bytes() byte-for-byte with zero uninitialized compiler padding!
    #[cfg(target_endian = "little")]
    {
        let mtp_mem: [u8; MtpShortBranch::WIRE_BYTES] = unsafe {
            core::slice::from_raw_parts(
                (&b1 as *const MtpShortBranch).cast::<u8>(),
                MtpShortBranch::WIRE_BYTES,
            )
            .try_into()
            .unwrap()
        };
        assert_eq!(mtp_mem, b1.to_le_bytes());

        let node = DraftCandidateNode::new(0x00AA_BBCC, -1, 1, 231).unwrap();
        assert_eq!(node.reserved0, 0);
        assert_eq!(node.reserved1, [0, 0]);
        let node_mem: [u8; DraftCandidateNode::WIRE_BYTES] = unsafe {
            core::slice::from_raw_parts(
                (&node as *const DraftCandidateNode).cast::<u8>(),
                DraftCandidateNode::WIRE_BYTES,
            )
            .try_into()
            .unwrap()
        };
        assert_eq!(node_mem, node.to_le_bytes());
    }

    // 2. Maximal 128-node deep linear chain and 128-node wide root fan-out pass tree validation,
    // while injecting a single duplicate sibling or depth mismatch fails closed.
    let mut chain = Vec::with_capacity(MAX_DRAFT_CANDIDATE_NODES);
    for i in 0..MAX_DRAFT_CANDIDATE_NODES {
        let parent = if i == 0 { -1 } else { (i - 1) as i16 };
        let depth = (i + 1) as u8;
        chain.push(DraftCandidateNode::new(1000 + i as u32, parent, depth, 200).unwrap());
    }
    assert_eq!(validate_candidate_tree(&chain), Ok(()));

    let mut wide = Vec::with_capacity(MAX_DRAFT_CANDIDATE_NODES);
    for i in 0..MAX_DRAFT_CANDIDATE_NODES {
        wide.push(DraftCandidateNode::new(5000 + i as u32, -1, 1, 180).unwrap());
    }
    assert_eq!(validate_candidate_tree(&wide), Ok(()));

    // Colliding token on last sibling fails closed at index 127.
    wide[MAX_DRAFT_CANDIDATE_NODES - 1].token = wide[0].token;
    assert_eq!(
        validate_candidate_tree(&wide),
        Err(InfiniteContractError::InvalidDraftCandidateNode {
            index: MAX_DRAFT_CANDIDATE_NODES - 1,
            reason: "duplicate sibling (parent, token) edge in candidate tree",
        })
    );
}
