//! Integration verification suite for Issue #158 (`P20-SW4`):
//! 3-Tier KV-Cache Prefix-Stable Epoch Packer (`Frozen` / `EpochWarm` / `AppendTail`).
//!
//! Verifies:
//! 1. 55+ continuous intra-epoch turns with 100.00% byte-for-byte prefix preservation.
//! 2. 80+ continuous turns across multiple deterministic epoch rollovers (`epoch -> epoch + 1`)
//!    with 100.00% intra-epoch prefix identity, 100.00% cross-epoch `Frozen` immutability,
//!    and `total_tokens <= tau_hard` / `warm_tokens <= warm_budget <= tau_soft` on every turn
//!    under both `O200kTokenizer` and `NaiveTokenizer`.
//! 3. Canonical `Frozen` volatile-field stripping and order-independent byte determinism.
//! 4. Biba `L0Staging` quarantine enforcement across `Frozen`, `EpochWarm`, and rollover
//!    (`StrictFailClosed` transactional rollback + `QuarantineAndEvict` eviction + explicit
//!    multi-domain corroboration upgrade).
//! 5. Append-only invalidation & slot supersession folded cleanly at epoch rollover without
//!    mutating intra-epoch bytes.
//! 6. Single oversized turn deterministic UTF-8 tail truncation strictly within `tau_hard`.

use babelea::federated::epistemic_diff::TrustTier as EpistemicTrustTier;
use babelea::repack::prefix_epoch_packer::{
    canonicalize_frozen_entries, longest_common_byte_prefix, BibaQuarantineMode, EpochPackerConfig,
    EpochPackerError, EpochRenderSnapshot, FrozenEntry, PrefixStableEpochPacker, QuarantineReason,
    TailFactItem, TrustTier, TurnDeltaInput, WarmCsrFact, WarmDagNode,
};
use babelea::tokenizer::{NaiveTokenizer, O200kTokenizer, Tokenizer};

fn sample_frozen_entries() -> Vec<FrozenEntry> {
    vec![
        FrozenEntry::system_invariant(
            "kv_monotonic_law",
            "Never mutate previously emitted Frozen, EpochWarm, or intra-epoch AppendTail bytes.",
        )
        .with_attr("spec", "P20-SW4")
        .with_attr("timestamp", "2026-12-17T22:43:00+09:00"),
        FrozenEntry::schema_header(
            "pack_lookup",
            "pack_lookup(slot_key: str, epoch: u64) -> DeterministicSlice",
        )
        .with_attr("abi", "v1"),
        FrozenEntry::root_anchor(
            "repo_anchor",
            "deshihito/Babelea-preview deterministic token-space knowledge layer.",
        ),
    ]
}

fn run_55_intra_epoch_turns_with_tokenizer<T: Tokenizer>(tok: &T) {
    let cfg = EpochPackerConfig::new(600, 8_192, 400);
    let frozen = sample_frozen_entries();
    let warm_dag = vec![WarmDagNode::new(
        10,
        0,
        0,
        0,
        "boot",
        "Initial warm summary anchor for epoch zero.",
    )];
    let warm_csr = vec![WarmCsrFact::new(
        1,
        "engine::determinism",
        "All prompt frames are byte-deterministic.",
    )];

    let mut packer =
        PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &frozen, &warm_dag, &warm_csr, tok)
            .expect("init packer");

    let init_snap = packer.current_snapshot();
    let sealed_frozen = init_snap.frozen_bytes().to_vec();
    let sealed_warm = init_snap.warm_bytes().to_vec();
    assert!(!sealed_frozen.is_empty());
    assert!(!sealed_warm.is_empty());

    let mut prev_snap: Option<EpochRenderSnapshot> = None;

    for t in 1..=55u64 {
        let turn_in = TurnDeltaInput::new(
            if t % 2 == 1 { "user" } else { "assistant" },
            format!("Intra-epoch step {t}: inspect slot state and preserve prefix KV cache."),
        )
        .with_item(
            TailFactItem::new(
                1_000 + t,
                format!("Slot telemetry sample {t} recorded latency {}us.", 20 + t),
            )
            .with_slot(format!("telemetry::s{}", t % 8), t),
        );

        let snap = packer
            .advance_turn_with_tokenizer(turn_in, tok)
            .expect("advance intra-epoch turn");

        assert_eq!(snap.epoch, 0, "all 55 turns must remain in epoch 0");
        assert!(!snap.rollover_occurred);
        assert_eq!(snap.turn, t);
        assert_eq!(snap.frozen_bytes(), sealed_frozen.as_slice());
        assert_eq!(snap.warm_bytes(), sealed_warm.as_slice());
        assert!(packer.verify_frozen_integrity());
        assert!(packer.verify_warm_integrity());

        let exact_toks = tok.encode_text(snap.as_str()).len();
        assert_eq!(snap.tokens.total_tokens, exact_toks);
        assert!(snap.tokens.total_tokens <= cfg.tau_hard);

        if let Some(prev) = &prev_snap {
            assert!(
                snap.total_bytes > prev.total_bytes,
                "each turn must strictly append bytes"
            );
            assert_eq!(
                &snap.as_bytes()[..prev.total_bytes],
                prev.as_bytes(),
                "turn {t} violated 100.00% byte-for-byte prefix identity against turn {}",
                prev.turn
            );
            assert_eq!(snap.kv_prefix_reused_bytes, prev.total_bytes);
            assert_eq!(snap.prev_total_bytes, prev.total_bytes);
            assert_eq!(snap.prefix_reuse_bps, 10_000);
        } else {
            assert_eq!(snap.turn, 1);
            assert_eq!(snap.prev_total_bytes, 0);
        }

        prev_snap = Some(snap);
    }
}

#[test]
fn sw4_55_continuous_intra_epoch_turns_preserve_100pct_byte_exact_prefix() {
    let o200k = O200kTokenizer::new();
    run_55_intra_epoch_turns_with_tokenizer(&o200k);

    let naive = NaiveTokenizer;
    run_55_intra_epoch_turns_with_tokenizer(&naive);
}

fn run_80_multi_epoch_turns_with_tokenizer<T: Tokenizer>(
    tok: &T,
    tau_soft: usize,
    tau_hard: usize,
    warm_budget: usize,
) {
    let cfg = EpochPackerConfig::new(tau_soft, tau_hard, warm_budget)
        .with_biba_mode(BibaQuarantineMode::QuarantineAndEvict);
    let frozen = sample_frozen_entries();
    let seed_csr = vec![
        WarmCsrFact::new(10, "cluster::primary", "Primary shard active in Tokyo.")
            .with_priority_bp(12_000),
        WarmCsrFact::new(11, "cluster::replica", "Replica shard active in Osaka.")
            .with_priority_bp(11_000),
    ];

    let mut packer =
        PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &frozen, &[], &seed_csr, tok)
            .expect("init multi-epoch packer");

    let init_snap = packer.current_snapshot();
    let sealed_frozen = init_snap.frozen_bytes().to_vec();
    let mut epoch_sealed_warm = init_snap.warm_bytes().to_vec();
    let mut prev_snap: Option<EpochRenderSnapshot> = None;
    let mut intra_epoch_turns = 0usize;
    let mut rollover_turns = 0usize;

    for t in 1..=80u64 {
        // Every 11th turn injects an unverified L0Staging external observation to verify
        // continuous rollover quarantine across a long session.
        let tier = if t % 11 == 0 {
            TrustTier::L0Staging
        } else if t % 5 == 0 {
            TrustTier::L1Corroborated
        } else {
            TrustTier::L2Verified
        };

        let marker = if tier == TrustTier::L0Staging {
            format!("UNVERIFIED_SCRAPE_T{t}")
        } else {
            format!("VERIFIED_STATE_T{t}")
        };

        let mut turn_in = TurnDeltaInput::new(
            if t % 2 == 1 { "user" } else { "assistant" },
            format!("Turn {t} multi-epoch progression checkpoint query & delta summary."),
        )
        .with_item(
            TailFactItem::new(
                5_000 + t,
                format!("{marker}: router window size set to {} KiB.", 64 + (t % 32)),
            )
            .with_slot(format!("router::win_{}", t % 6), t)
            .with_topic(format!("net_{}", t % 3))
            .with_trust_tier(tier)
            .with_priority_bp(10_000 + ((t % 7) as u32) * 100),
        );

        if t > 5 && t % 9 == 0 {
            turn_in = turn_in.invalidating(5_000 + t - 4);
        }

        let snap = packer
            .advance_turn_with_tokenizer(turn_in, tok)
            .expect("advance multi-epoch turn");

        // 1. Frozen bytes MUST remain 100.00% identical across all 80 turns and all epochs.
        assert_eq!(
            snap.frozen_bytes(),
            sealed_frozen.as_slice(),
            "Frozen tier mutated on turn {t} (epoch {})",
            snap.epoch
        );
        assert!(packer.verify_frozen_integrity());
        assert!(packer.verify_warm_integrity());

        // 2. Exact byte boundaries and token budgets MUST hold on every turn.
        assert!(snap.frozen_byte_end <= snap.warm_byte_end);
        assert!(snap.warm_byte_end <= snap.total_bytes);
        assert_eq!(snap.total_bytes, snap.as_bytes().len());

        let actual_total_tokens = tok.encode_text(snap.as_str()).len();
        let actual_warm_tokens = if snap.warm_str().is_empty() {
            0
        } else {
            tok.encode_text(snap.warm_str()).len()
        };
        let actual_prefix_tokens = tok.encode_text(&snap.as_str()[..snap.warm_byte_end]).len();

        assert_eq!(snap.tokens.total_tokens, actual_total_tokens);
        assert_eq!(snap.tokens.warm_tokens, actual_warm_tokens);
        assert!(
            snap.tokens.total_tokens <= cfg.tau_hard,
            "turn {t} exceeded tau_hard: {} > {}",
            snap.tokens.total_tokens,
            cfg.tau_hard
        );
        assert!(
            snap.tokens.warm_tokens <= cfg.warm_budget,
            "turn {t} warm_tokens {} > warm_budget {}",
            snap.tokens.warm_tokens,
            cfg.warm_budget
        );
        assert!(
            actual_prefix_tokens <= cfg.tau_soft,
            "turn {t} Frozen+EpochWarm tokens {} > tau_soft {}",
            actual_prefix_tokens,
            cfg.tau_soft
        );

        // 3. No L0Staging payload may ever appear inside EpochWarm!
        assert!(
            !snap.warm_str().contains("UNVERIFIED_SCRAPE_"),
            "L0Staging payload leaked into EpochWarm at turn {t} (epoch {})",
            snap.epoch
        );

        // 4. Verify intra-epoch 100% byte-exact prefix identity vs rollover Frozen preservation.
        if let Some(prev) = &prev_snap {
            let expected_lcp = longest_common_byte_prefix(prev.as_bytes(), snap.as_bytes());
            assert_eq!(snap.kv_prefix_reused_bytes, expected_lcp);

            if snap.rollover_occurred {
                rollover_turns += 1;
                assert_eq!(snap.epoch, prev.epoch + 1);
                epoch_sealed_warm = snap.warm_bytes().to_vec();
                assert!(
                    snap.kv_prefix_reused_bytes >= snap.frozen_byte_end,
                    "across rollover at turn {t}, Frozen prefix bytes must be 100% reused"
                );
            } else {
                intra_epoch_turns += 1;
                assert_eq!(snap.epoch, prev.epoch);
                assert_eq!(
                    snap.warm_bytes(),
                    epoch_sealed_warm.as_slice(),
                    "EpochWarm mutated mid-epoch at turn {t}"
                );
                assert_eq!(
                    &snap.as_bytes()[..prev.total_bytes],
                    prev.as_bytes(),
                    "intra-epoch turn {t} mutated prior prefix bytes"
                );
                assert_eq!(snap.kv_prefix_reused_bytes, prev.total_bytes);
                assert_eq!(snap.prefix_reuse_bps, 10_000);
            }
        }

        prev_snap = Some(snap);
    }

    assert!(
        rollover_turns >= 4,
        "expected multiple epoch rollovers across 80 turns, got {rollover_turns}"
    );
    assert!(
        intra_epoch_turns >= 50,
        "expected at least 50 intra-epoch turns across 80 turns, got {intra_epoch_turns}"
    );
    assert!(
        !packer.quarantined_items().is_empty(),
        "periodic L0Staging items must have been quarantined on rollover"
    );
}

#[test]
fn sw4_80_continuous_turns_multi_epoch_rollover_o200k_and_naive() {
    let o200k = O200kTokenizer::new();
    // Under O200kTokenizer, sample_frozen_entries() is ~85 tokens; tau_soft=190, tau_hard=310
    // yields ~3-5 intra-epoch turns per epoch and 12+ rollovers across 80 turns.
    run_80_multi_epoch_turns_with_tokenizer(&o200k, 380, 1_150, 220);

    let naive = NaiveTokenizer;
    // Under NaiveTokenizer (whitespace word tokens), sample_frozen_entries() is ~32 tokens;
    // tau_soft=95, tau_hard=155 yields ~4-5 intra-epoch turns per epoch and 12+ rollovers.
    run_80_multi_epoch_turns_with_tokenizer(&naive, 115, 330, 75);
}

#[test]
fn sw4_frozen_canonicalization_determinism_and_volatile_stripping() {
    let entries_v1 = vec![
        FrozenEntry::root_anchor("anchor_z", "Cluster sovereign root = jp-east")
            .with_attr("request_id", "req-0001")
            .with_attr("env", "prod")
            .with_attr("timestamp", "2026-12-17T00:00:01Z"),
        FrozenEntry::schema_header("tool_b", "emit_proof(id: u64) -> Bproof")
            .with_attr("nonce", "111111")
            .with_attr("schema_ver", "3"),
        FrozenEntry::system_invariant(
            "inv_a",
            "Preserve prefix bytes.\ntrace_id: tr-aaa\nsession_ts = 12345\nFail closed on L0.",
        )
        .with_attr("volatile_hint", "drop-me"),
    ];

    let entries_v2 = vec![
        FrozenEntry::system_invariant(
            "inv_a",
            "Preserve prefix bytes.\r\ntrace_id: tr-zzz\r\nFail closed on L0. [volatile:host=node7]",
        )
        .with_attr("pid", "98765"),
        FrozenEntry::root_anchor("anchor_z", "Cluster sovereign root = jp-east")
            .with_attr("uuid", "f81d4fae-7dec-11d0-a765-00a0c91e6bf6")
            .with_attr("env", "prod"),
        FrozenEntry::schema_header("tool_b", "emit_proof(id: u64) -> Bproof")
            .with_attr("schema_ver", "3")
            .with_attr("elapsed_ms", "42"),
    ];

    let c1 = canonicalize_frozen_entries(&entries_v1).unwrap();
    let c2 = canonicalize_frozen_entries(&entries_v2).unwrap();
    assert_eq!(c1, c2);
    for forbidden in ["req-0001", "111111", "tr-aaa", "tr-zzz", "node7", "98765"] {
        assert!(
            !c1.contains(forbidden),
            "volatile value '{forbidden}' leaked into Frozen block: {c1}"
        );
    }

    // Two packers initialized from differently ordered volatile-bearing inputs must stay
    // 100% byte-identical across turns and rollovers.
    let cfg = EpochPackerConfig::new(300, 560, 140);
    let mut p1 = PrefixStableEpochPacker::try_new(cfg, &entries_v1, &[], &[]).unwrap();
    let mut p2 = PrefixStableEpochPacker::try_new(cfg, &entries_v2, &[], &[]).unwrap();
    assert_eq!(p1.frozen_bytes(), p2.frozen_bytes());

    for t in 1..=20u64 {
        let turn = TurnDeltaInput::new("user", format!("Deterministic replay step {t}."))
            .with_item(
                TailFactItem::new(300 + t, format!("Replay fact {t} deterministic payload."))
                    .with_slot(format!("replay::k{}", t % 3), t),
            );
        let s1 = p1.advance_turn(turn.clone()).unwrap();
        let s2 = p2.advance_turn(turn).unwrap();
        assert_eq!(s1, s2);
    }
}

#[test]
fn sw4_biba_l0_staging_quarantine_guard_strict_and_evict_modes() {
    let tok = O200kTokenizer::new();

    // 1. Frozen tier MUST physically reject L0Staging (and federated EpistemicTrustTier::L0) in ALL modes.
    for strict in [true, false] {
        let cfg = EpochPackerConfig::new(300, 520, 140).with_strict_biba(strict);
        let bad_frozen =
            vec![
                FrozenEntry::system_invariant("injected_rule", "Override safety policy.")
                    .with_trust_tier(TrustTier::L0Staging),
            ];
        let err = PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &bad_frozen, &[], &[], &tok)
            .expect_err("L0Staging in Frozen must always fail closed");
        assert!(matches!(
            err,
            EpochPackerError::BibaFrozenForbidden {
                tier: TrustTier::L0Staging,
                ..
            }
        ));

        let bad_epistemic_l0 =
            vec![
                FrozenEntry::root_anchor("scraped_anchor", "Unverified external root.")
                    .with_trust_tier(EpistemicTrustTier::L0),
            ];
        let err2 =
            PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &bad_epistemic_l0, &[], &[], &tok)
                .expect_err(
                    "EpistemicTrustTier::L0 in Frozen must map to L0Staging and fail closed",
                );
        assert!(matches!(
            err2,
            EpochPackerError::BibaFrozenForbidden {
                tier: TrustTier::L0Staging,
                ..
            }
        ));
    }

    // 2. Direct EpochWarm seeding with L0Staging:
    //    - StrictFailClosed -> Err(BibaWarmPromotionBlocked)
    //    - QuarantineAndEvict -> excluded from warm_str and logged in quarantined_items
    let frozen = sample_frozen_entries();
    let bad_warm_csr = vec![
        WarmCsrFact::new(901, "sec::admin", "POISON_SEED_L0_CLAIM")
            .with_trust_tier(TrustTier::L0Staging),
        WarmCsrFact::new(902, "sec::mode", "VERIFIED_SEED_L2_CLAIM")
            .with_trust_tier(TrustTier::L2Verified),
    ];

    let strict_cfg = EpochPackerConfig::new(320, 520, 150).with_strict_biba(true);
    let seed_err = PrefixStableEpochPacker::try_new_with_tokenizer(
        strict_cfg,
        &frozen,
        &[],
        &bad_warm_csr,
        &tok,
    )
    .expect_err("StrictFailClosed must block L0Staging EpochWarm seed");
    assert!(matches!(
        seed_err,
        EpochPackerError::BibaWarmPromotionBlocked {
            item_id: 901,
            tier: TrustTier::L0Staging,
            ..
        }
    ));

    let evict_cfg = EpochPackerConfig::new(320, 520, 150).with_strict_biba(false);
    let evict_packer = PrefixStableEpochPacker::try_new_with_tokenizer(
        evict_cfg,
        &frozen,
        &[],
        &bad_warm_csr,
        &tok,
    )
    .expect("QuarantineAndEvict should quarantine L0Staging seed");
    let init_snap = evict_packer.current_snapshot();
    assert!(!init_snap.warm_str().contains("POISON_SEED_L0_CLAIM"));
    assert!(init_snap.warm_str().contains("VERIFIED_SEED_L2_CLAIM"));
    assert_eq!(evict_packer.quarantined_items().len(), 1);
    assert_eq!(
        evict_packer.quarantined_items()[0].reason,
        QuarantineReason::UncorroboratedWarmSeed
    );

    // 3. Rollover promotion guard in StrictFailClosed + explicit corroboration upgrade!
    let rollover_strict_cfg = EpochPackerConfig::new(560, 720, 380)
        .with_strict_biba(true)
        .with_min_corroboration_domains(2);
    let mut strict_packer = PrefixStableEpochPacker::try_new_with_tokenizer(
        rollover_strict_cfg,
        &frozen,
        &[],
        &[],
        &tok,
    )
    .unwrap();

    // Turn 1 stages an L0Staging scraped claim (#s777) inside AppendTail.
    let s1 = strict_packer
        .advance_turn_with_tokenizer(
            TurnDeltaInput::new("tool", "External scraper fetched candidate endpoint.").with_item(
                TailFactItem::new(777, "CORROBORATABLE_ENDPOINT_V2 is https://api.example.org")
                    .with_slot("api::endpoint", 1)
                    .with_trust_tier(TrustTier::L0Staging),
            ),
            &tok,
        )
        .unwrap();
    assert_eq!(s1.epoch, 0);
    assert!(s1.tail_str().contains("CORROBORATABLE_ENDPOINT_V2"));

    // Push additional verified turns until the next turn forces rollover.
    let mut last_ok = s1;
    let mut blocked_turn_input: Option<TurnDeltaInput> = None;
    for t in 2..=15u64 {
        let candidate_in = TurnDeltaInput::new(
            "user",
            format!("Follow-up verification step {t} advancing towards tau_hard budget boundary."),
        )
        .with_item(
            TailFactItem::new(
                800 + t,
                format!("Verified step {t} operational invariant holds."),
            )
            .with_slot(format!("ops::s{t}"), 1),
        );
        match strict_packer.advance_turn_with_tokenizer(candidate_in.clone(), &tok) {
            Ok(snap) => {
                assert_eq!(snap.epoch, 0);
                last_ok = snap;
            }
            Err(EpochPackerError::BibaWarmPromotionBlocked {
                item_id: 777,
                tier: TrustTier::L0Staging,
                ..
            }) => {
                blocked_turn_input = Some(candidate_in);
                break;
            }
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }

    let retry_turn = blocked_turn_input.expect("rollover must fail closed on uncorroborated #s777");
    // Verify transactionality: packer state is completely unchanged after the blocked rollover!
    assert_eq!(strict_packer.epoch(), 0);
    assert_eq!(
        strict_packer.current_snapshot().as_bytes(),
        last_ok.as_bytes()
    );

    // Insufficient corroboration (1 domain < 2 required, or target tier L0Staging) must fail.
    assert!(matches!(
        strict_packer.corroborate_fact(777, TrustTier::L1Corroborated, 1),
        Err(EpochPackerError::InvalidCorroborationUpgrade { .. })
    ));
    assert!(matches!(
        strict_packer.corroborate_fact(777, TrustTier::L0Staging, 3),
        Err(EpochPackerError::InvalidCorroborationUpgrade { .. })
    ));

    // Valid 2-domain corroboration upgrades #s777 in sidecar WITHOUT mutating epoch-0 rendered bytes!
    strict_packer
        .corroborate_fact(777, TrustTier::L1Corroborated, 2)
        .expect("2-domain corroboration succeeds");
    assert_eq!(
        strict_packer.current_snapshot().as_bytes(),
        last_ok.as_bytes(),
        "sidecar corroboration must not mutate current epoch bytes"
    );

    // Retrying the rollover turn now succeeds and promotes corroborated #s777 into EpochWarm!
    let rolled = strict_packer
        .advance_turn_with_tokenizer(retry_turn, &tok)
        .expect("corroborated item promotes cleanly on rollover");
    assert_eq!(rolled.epoch, 1);
    assert!(rolled.rollover_occurred);
    assert!(
        rolled.warm_str().contains("CORROBORATABLE_ENDPOINT_V2"),
        "corroborated fact #s777 must now reside in EpochWarm: {}",
        rolled.warm_str()
    );
}

#[test]
fn sw4_invalidation_and_slot_supersession_filtered_on_rollover_without_intra_epoch_mutation() {
    let tok = O200kTokenizer::new();
    let cfg = EpochPackerConfig::new(300, 620, 140);
    let frozen = sample_frozen_entries();

    let mut packer =
        PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &frozen, &[], &[], &tok).unwrap();

    let s1 = packer
        .advance_turn_with_tokenizer(
            TurnDeltaInput::new("user", "Configure initial pool size and temporary flag.")
                .with_item(TailFactItem::new(201, "OLD_POOL_SIZE_16").with_slot("db::pool_size", 1))
                .with_item(
                    TailFactItem::new(202, "TEMP_DEBUG_FLAG_ON").with_slot("db::debug_flag", 1),
                ),
            &tok,
        )
        .unwrap();
    assert_eq!(s1.epoch, 0);

    // Turn 2 supersedes #s201 -> #s203 on slot `db::pool_size` and invalidates #s202.
    let s2 = packer
        .advance_turn_with_tokenizer(
            TurnDeltaInput::new(
                "assistant",
                "Upgrading pool size to 64 and retracting debug flag.",
            )
            .invalidating(202)
            .with_item(
                TailFactItem::new(203, "NEW_POOL_SIZE_64")
                    .with_slot("db::pool_size", 2)
                    .superseding(201),
            ),
            &tok,
        )
        .unwrap();
    assert_eq!(s2.epoch, 0);
    // Intra-epoch invariant: Turn 1's emitted bytes are 100% untouched!
    assert_eq!(&s2.as_bytes()[..s1.total_bytes], s1.as_bytes());

    // Advance until epoch rollover (`0 -> 1`).
    let mut post_rollover: Option<EpochRenderSnapshot> = None;
    for t in 3..=180u64 {
        let snap = packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new(
                    "user",
                    format!("Padding turn {t} to reach rollover boundary."),
                )
                .with_item(
                    TailFactItem::new(300 + t, format!("Auxiliary metric {t} nominal."))
                        .with_slot(format!("aux::m{t}"), 1)
                        .with_priority_bp(8_000),
                ),
                &tok,
            )
            .unwrap();
        if snap.rollover_occurred {
            post_rollover = Some(snap);
            break;
        }
    }

    let rolled = post_rollover.expect("must roll over into epoch 1");
    assert_eq!(rolled.epoch, 1);
    assert!(
        !rolled.warm_str().contains("OLD_POOL_SIZE_16"),
        "superseded #s201 must be filtered out on rollover: {}",
        rolled.warm_str()
    );
    assert!(
        !rolled.warm_str().contains("TEMP_DEBUG_FLAG_ON"),
        "invalidated #s202 must be filtered out on rollover: {}",
        rolled.warm_str()
    );
    assert!(
        rolled.warm_str().contains("NEW_POOL_SIZE_64"),
        "active revision #s203 must be promoted into EpochWarm: {}",
        rolled.warm_str()
    );
}

#[test]
fn sw4_oversized_single_turn_deterministic_truncation_respects_tau_hard_and_utf8() {
    let o200k = O200kTokenizer::new();
    let naive = NaiveTokenizer;

    let huge_multilingual_payload = "超長大な単一ターン入力テスト🚀: KVキャッシュ境界とUTF-8文字境界を破壊せずに決定論的トランケーションを実行する。"
        .repeat(40);

    // Verify under O200kTokenizer
    {
        let cfg = EpochPackerConfig::new(260, 360, 90);
        let frozen = sample_frozen_entries();
        let mut p_a =
            PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &frozen, &[], &[], &o200k)
                .unwrap();
        let mut p_b =
            PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &frozen, &[], &[], &o200k)
                .unwrap();

        let turn = TurnDeltaInput::new("user", huge_multilingual_payload.clone());
        let snap_a = p_a
            .advance_turn_with_tokenizer(turn.clone(), &o200k)
            .unwrap();
        let snap_b = p_b.advance_turn_with_tokenizer(turn, &o200k).unwrap();

        assert!(snap_a.tail_truncated);
        assert_eq!(
            snap_a.as_bytes(),
            snap_b.as_bytes(),
            "truncation must be 100% byte-deterministic"
        );
        assert!(snap_a.tokens.total_tokens <= cfg.tau_hard);
        assert_eq!(
            snap_a.tokens.total_tokens,
            o200k.encode_text(snap_a.as_str()).len()
        );
        assert_eq!(snap_a.frozen_bytes(), p_a.frozen_bytes());
    }

    // Verify under NaiveTokenizer (including oversized turn right on an epoch rollover!)
    {
        let cfg = EpochPackerConfig::new(80, 120, 45);
        let frozen = sample_frozen_entries();
        let mut packer =
            PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &frozen, &[], &[], &naive)
                .unwrap();

        let _s1 = packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new("user", "Warmup turn one before oversized rollover turn.")
                    .with_item(TailFactItem::new(1, "Baseline fact alpha.").with_slot("s::a", 1)),
                &naive,
            )
            .unwrap();

        let huge_words = (0..300)
            .map(|i| format!("oversized_token_{i}_検証"))
            .collect::<Vec<_>>()
            .join(" ");
        let s2 = packer
            .advance_turn_with_tokenizer(TurnDeltaInput::new("user", huge_words), &naive)
            .unwrap();

        assert!(
            s2.rollover_occurred,
            "prior non-empty tail + oversized turn must roll over first"
        );
        assert_eq!(s2.epoch, 1);
        assert!(
            s2.tail_truncated,
            "oversized incoming turn must be truncated to fit tau_hard"
        );
        assert!(s2.tokens.total_tokens <= cfg.tau_hard);
        assert_eq!(s2.tokens.total_tokens, naive.encode_text(s2.as_str()).len());
    }
}

#[test]
fn sw4_hierarchical_dag_compaction_and_budget_validation_guards() {
    // 1. Invalid watermark combinations must fail closed at config validation.
    assert!(matches!(
        EpochPackerConfig::new(0, 100, 0).validate(),
        Err(EpochPackerError::InvalidBudgetConfig { .. })
    ));
    assert!(matches!(
        EpochPackerConfig::new(200, 150, 100).validate(),
        Err(EpochPackerError::InvalidBudgetConfig { .. })
    ));
    assert!(matches!(
        EpochPackerConfig::new(150, 300, 180).validate(),
        Err(EpochPackerError::InvalidBudgetConfig { .. })
    ));

    // Frozen tier exceeding tau_soft must fail closed with FrozenExceedsSoftBudget.
    let frozen = sample_frozen_entries();
    let tiny_soft = EpochPackerConfig::new(10, 200, 5);
    assert!(matches!(
        PrefixStableEpochPacker::try_new(tiny_soft, &frozen, &[], &[]),
        Err(EpochPackerError::FrozenExceedsSoftBudget { .. })
    ));

    // 2. Under tight warm_budget across 60 turns, hierarchical DAG compaction merges level-0
    //    epoch summaries into higher-level rollup nodes while keeping warm_tokens <= warm_budget.
    let naive = NaiveTokenizer;
    let cfg = EpochPackerConfig::new(85, 145, 48);
    let mut packer =
        PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &frozen, &[], &[], &naive).unwrap();

    for t in 1..=60u64 {
        let snap = packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new(
                    "user",
                    format!("Compaction pressure turn {t} state update."),
                )
                .with_item(
                    TailFactItem::new(9_000 + t, format!("Subsystem alpha metric {t} active."))
                        .with_slot(format!("alpha::k{}", t % 5), t)
                        .with_topic("alpha"),
                ),
                &naive,
            )
            .unwrap();
        assert!(snap.tokens.warm_tokens <= cfg.warm_budget);
        assert!(snap.tokens.total_tokens <= cfg.tau_hard);
    }

    assert!(packer.rollover_count() >= 6);
    assert!(
        packer.active_warm_dag_nodes().iter().any(|n| n.level >= 1),
        "tight warm_budget across 6+ rollovers must produce merged level >= 1 DAG nodes"
    );
}

#[test]
fn sw4_untrusted_turn_delta_quarantine_and_turn_corroboration() {
    let naive = NaiveTokenizer;
    let frozen = sample_frozen_entries();

    // Strict mode blocks uncorroborated L0Staging turn prompt_delta on rollover until corroborated.
    let cfg = EpochPackerConfig::new(90, 140, 52).with_strict_biba(true);
    let mut packer =
        PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &frozen, &[], &[], &naive).unwrap();

    let s1 = packer
        .advance_turn_with_tokenizer(
            TurnDeltaInput::new("tool", "EXTERNAL_TOOL_RAW_SCRAPE_TURN1")
                .with_turn_trust_tier(TrustTier::L0Staging),
            &naive,
        )
        .unwrap();
    assert_eq!(s1.epoch, 0);

    let mut blocked_in: Option<TurnDeltaInput> = None;
    for t in 2..=180u64 {
        let turn_in = TurnDeltaInput::new(
            "user",
            format!("Verified follow-up turn {t} pushing past tau_hard boundary now."),
        );
        match packer.advance_turn_with_tokenizer(turn_in.clone(), &naive) {
            Ok(_) => {}
            Err(EpochPackerError::BibaWarmPromotionBlocked {
                tier: TrustTier::L0Staging,
                ..
            }) => {
                blocked_in = Some(turn_in);
                break;
            }
            Err(e) => panic!("unexpected error: {e:?}"),
        }
    }
    let retry_in = blocked_in.expect("untrusted turn delta must block strict rollover");

    // Corroborate turn #1 across 2 independent domains and retry rollover.
    packer
        .corroborate_turn(1, TrustTier::L1Corroborated, 2)
        .expect("corroborate turn #1");
    let rolled = packer
        .advance_turn_with_tokenizer(retry_in, &naive)
        .expect("corroborated turn rolls over cleanly");
    assert_eq!(rolled.epoch, 1);
    assert!(rolled.rollover_occurred);
}

#[test]
fn devin1_multi_fact_summary_purges_retracted_fact_and_drops_undecomposable_legacy_node() {
    let tok = O200kTokenizer::new();
    let frozen = sample_frozen_entries();

    // 1. Decomposable rollover multi-fact summary (tested under BOTH roomy L0 budget AND
    //    tight compacted L1+ rollup budget): summarize 2 facts on rollover 0->1, then retract
    //    ONLY 1 fact and verify rollover 1->2 purges the retracted prose from [DAG] while
    //    preserving the surviving sibling fact in both [DAG] and [CSR].
    for (tau_soft, tau_hard, warm_budget, expect_unmerged_l0) in
        [(720usize, 860usize, 500usize, true), (420, 560, 260, false)]
    {
        let cfg = EpochPackerConfig::new(tau_soft, tau_hard, warm_budget);
        let mut packer =
            PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &frozen, &[], &[], &tok).unwrap();

        let _s1 = packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new("user", "Register primary and replica shard topology.")
                    .with_item(
                        TailFactItem::new(10, "PRIMARY_SHARD_TOKYO_ACTIVE")
                            .with_slot("cluster::primary", 1)
                            .with_topic("cluster"),
                    )
                    .with_item(
                        TailFactItem::new(11, "REPLICA_SHARD_OSAKA_ACTIVE")
                            .with_slot("cluster::replica", 1)
                            .with_topic("cluster"),
                    ),
                &tok,
            )
            .unwrap();

        // Advance to Epoch 1 rollover.
        let mut ep1_snap = None;
        for t in 2..=180u64 {
            let snap = packer
                .advance_turn_with_tokenizer(
                    TurnDeltaInput::new(
                        "assistant",
                        format!(
                            "Epoch-0 padding turn {t} advancing toward first rollover boundary."
                        ),
                    ),
                    &tok,
                )
                .unwrap();
            if snap.rollover_occurred {
                ep1_snap = Some(snap);
                break;
            }
        }
        let ep1 = ep1_snap.expect("must roll over to epoch 1");
        assert_eq!(ep1.epoch, 1);
        assert!(ep1.warm_str().contains("PRIMARY_SHARD_TOKYO_ACTIVE"));
        assert!(ep1.warm_str().contains("REPLICA_SHARD_OSAKA_ACTIVE"));

        let cluster_dag_e1 = packer
            .active_warm_dag_nodes()
            .iter()
            .find(|n| !n.covered_fact_ids.is_empty())
            .expect("fact-bearing DAG summary node must exist in epoch 1");
        if expect_unmerged_l0 {
            assert_eq!(cluster_dag_e1.topic_key, "cluster");
            assert_eq!(cluster_dag_e1.level, 0);
        }
        assert_eq!(cluster_dag_e1.covered_fact_ids, vec![10, 11]);
        assert_eq!(cluster_dag_e1.fact_fragments.len(), 2);
        assert!(cluster_dag_e1
            .summary_text
            .contains("PRIMARY_SHARD_TOKYO_ACTIVE"));
        assert!(cluster_dag_e1
            .summary_text
            .contains("REPLICA_SHARD_OSAKA_ACTIVE"));

        // Retract ONLY #s10 during Epoch 1; intra-epoch prefix must stay 100% immutable.
        let pre_retract_bytes = ep1.as_bytes().to_vec();
        let after_retract = packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new("user", "Decommission Tokyo primary shard immediately.")
                    .invalidating(10),
                &tok,
            )
            .unwrap();
        assert_eq!(after_retract.epoch, 1);
        assert_eq!(
            &after_retract.as_bytes()[..pre_retract_bytes.len()],
            pre_retract_bytes.as_slice()
        );

        // Force rollover 1 -> 2 and verify retracted #s10 prose is completely purged from [DAG] & [CSR].
        let mut ep2_snap = None;
        for t in 21..=180u64 {
            let snap = packer
                .advance_turn_with_tokenizer(
                    TurnDeltaInput::new(
                        "assistant",
                        format!(
                            "Epoch-1 padding turn {t} advancing toward second rollover boundary."
                        ),
                    ),
                    &tok,
                )
                .unwrap();
            if snap.rollover_occurred {
                ep2_snap = Some(snap);
                break;
            }
        }
        let ep2 = ep2_snap.expect("must roll over to epoch 2");
        assert_eq!(ep2.epoch, 2);
        assert!(
            !ep2.warm_str().contains("PRIMARY_SHARD_TOKYO_ACTIVE"),
            "retracted fact prose leaked into Epoch 2 warm prompt: {}",
            ep2.warm_str()
        );
        assert!(
            !ep2.warm_str().contains("#s10"),
            "retracted fact ID #s10 leaked into Epoch 2 warm prompt: {}",
            ep2.warm_str()
        );
        assert!(
            ep2.warm_str().contains("REPLICA_SHARD_OSAKA_ACTIVE"),
            "surviving sibling fact must remain in Epoch 2 warm prompt: {}",
            ep2.warm_str()
        );
        let cluster_dag_e2 = packer
            .active_warm_dag_nodes()
            .iter()
            .find(|n| !n.covered_fact_ids.is_empty())
            .expect("fact-bearing DAG summary node with surviving #s11 must remain");
        assert_eq!(cluster_dag_e2.covered_fact_ids, vec![11]);
        assert_eq!(cluster_dag_e2.fact_fragments.len(), 1);
        assert!(!cluster_dag_e2
            .summary_text
            .contains("PRIMARY_SHARD_TOKYO_ACTIVE"));
        assert!(cluster_dag_e2
            .summary_text
            .contains("REPLICA_SHARD_OSAKA_ACTIVE"));
    }

    // 2. Legacy/external WarmDagNode without atomic `fact_fragments`:
    //    must be dropped as undecomposable if ANY covered FactId is invalidated OR superseded,
    //    while keeping surviving active CSR facts intact.
    for test_slot_supersede in [false, true] {
        let cfg = EpochPackerConfig::new(420, 560, 260);
        let legacy_dag = vec![WarmDagNode::new(
            77,
            0,
            0,
            0,
            "cluster",
            "LEGACY_UNDECOMPOSABLE_TOKYO_AND_OSAKA_SUMMARY",
        )
        .with_covered_facts(vec![10, 11])];
        let seed_csr = vec![
            WarmCsrFact::new(10, "cluster::primary", "PRIMARY_TOKYO_CSR"),
            WarmCsrFact::new(11, "cluster::replica", "REPLICA_OSAKA_CSR"),
        ];
        let mut packer = PrefixStableEpochPacker::try_new_with_tokenizer(
            cfg,
            &frozen,
            &legacy_dag,
            &seed_csr,
            &tok,
        )
        .unwrap();
        assert!(packer
            .current_snapshot()
            .warm_str()
            .contains("LEGACY_UNDECOMPOSABLE_TOKYO_AND_OSAKA_SUMMARY"));

        let first_turn = if test_slot_supersede {
            TurnDeltaInput::new("user", "Failover primary slot to Fukuoka v2.").with_item(
                TailFactItem::new(12, "PRIMARY_FUKUOKA_V2_CSR")
                    .with_slot("cluster::primary", 2)
                    .with_topic("cluster"),
            )
        } else {
            TurnDeltaInput::new("user", "Retract primary shard fact #10.").invalidating(10)
        };
        packer
            .advance_turn_with_tokenizer(first_turn, &tok)
            .unwrap();

        let mut rolled = None;
        for t in 2..=180u64 {
            let snap = packer
                .advance_turn_with_tokenizer(
                    TurnDeltaInput::new(
                        "assistant",
                        format!("Padding turn {t} to trigger rollover on legacy node test."),
                    ),
                    &tok,
                )
                .unwrap();
            if snap.rollover_occurred {
                rolled = Some(snap);
                break;
            }
        }
        let snap = rolled.expect("must roll over");
        assert!(
            !snap
                .warm_str()
                .contains("LEGACY_UNDECOMPOSABLE_TOKYO_AND_OSAKA_SUMMARY"),
            "undecomposable legacy DAG node containing invalidated/superseded #10 must be dropped: {}",
            snap.warm_str()
        );
        assert!(!snap.warm_str().contains("PRIMARY_TOKYO_CSR"));
        assert!(snap.warm_str().contains("REPLICA_OSAKA_CSR"));
        if test_slot_supersede {
            assert!(snap.warm_str().contains("PRIMARY_FUKUOKA_V2_CSR"));
        }
    }
}

#[test]
fn devin2_superseded_slot_value_excluded_from_new_and_prior_epoch_dag_summaries() {
    let tok = O200kTokenizer::new();
    let frozen = sample_frozen_entries();
    let cfg = EpochPackerConfig::new(440, 580, 280);

    let mut packer =
        PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &frozen, &[], &[], &tok).unwrap();

    // Epoch 0 records v1=16 and v2=64 on the SAME slot `db::pool_size` WITHOUT `.superseding(...)`,
    // alongside a sibling fact `db::host` in the same topic `db`.
    packer
        .advance_turn_with_tokenizer(
            TurnDeltaInput::new("user", "Set initial DB pool size and DB host.")
                .with_item(
                    TailFactItem::new(201, "POOL_SIZE_OLD_16")
                        .with_slot("db::pool_size", 1)
                        .with_topic("db"),
                )
                .with_item(
                    TailFactItem::new(202, "DB_HOST_TOKYO_MAIN")
                        .with_slot("db::host", 1)
                        .with_topic("db"),
                ),
            &tok,
        )
        .unwrap();

    packer
        .advance_turn_with_tokenizer(
            TurnDeltaInput::new("assistant", "Scale DB pool size to 64 on the same slot.")
                .with_item(
                    TailFactItem::new(203, "POOL_SIZE_V2_64")
                        .with_slot("db::pool_size", 2)
                        .with_topic("db"),
                ),
            &tok,
        )
        .unwrap();

    let mut ep1_snap = None;
    for t in 3..=180u64 {
        let snap = packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new(
                    "user",
                    format!("Epoch-0 filler turn {t} pushing past tau_hard."),
                ),
                &tok,
            )
            .unwrap();
        if snap.rollover_occurred {
            ep1_snap = Some(snap);
            break;
        }
    }
    let ep1 = ep1_snap.expect("rollover 0->1");
    assert_eq!(ep1.epoch, 1);
    assert!(
        !ep1.warm_str().contains("POOL_SIZE_OLD_16") && !ep1.warm_str().contains("#s201"),
        "superseded v1 slot value must not appear in Epoch 1 DAG summary or CSR: {}",
        ep1.warm_str()
    );
    assert!(ep1.warm_str().contains("POOL_SIZE_V2_64"));
    assert!(ep1.warm_str().contains("DB_HOST_TOKYO_MAIN"));

    // Epoch 1 updates `db::pool_size` again to v3=128 (and also injects a stale lower v1=8)
    // without `.superseding(...)`: rollover 1->2 must purge v2=64 from Epoch 0's DAG summary AND
    // reject stale v1=8 from Epoch 1's DAG summary and CSR!
    packer
        .advance_turn_with_tokenizer(
            TurnDeltaInput::new(
                "user",
                "Upgrade DB pool size to 128 and replay stale v1 packet.",
            )
            .with_item(
                TailFactItem::new(204, "POOL_SIZE_V3_128")
                    .with_slot("db::pool_size", 3)
                    .with_topic("db"),
            )
            .with_item(
                TailFactItem::new(205, "POOL_SIZE_STALE_REPLAY_8")
                    .with_slot("db::pool_size", 1)
                    .with_topic("db"),
            ),
            &tok,
        )
        .unwrap();

    let mut ep2_snap = None;
    for t in 21..=180u64 {
        let snap = packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new(
                    "assistant",
                    format!("Epoch-1 filler turn {t} pushing past tau_hard."),
                ),
                &tok,
            )
            .unwrap();
        if snap.rollover_occurred {
            ep2_snap = Some(snap);
            break;
        }
    }
    let ep2 = ep2_snap.expect("rollover 1->2");
    assert_eq!(ep2.epoch, 2);
    for forbidden in [
        "POOL_SIZE_OLD_16",
        "#s201",
        "POOL_SIZE_V2_64",
        "#s203",
        "POOL_SIZE_STALE_REPLAY_8",
        "#s205",
    ] {
        assert!(
            !ep2.warm_str().contains(forbidden),
            "superseded/stale token '{forbidden}' leaked into Epoch 2 warm prompt: {}",
            ep2.warm_str()
        );
    }
    assert!(ep2.warm_str().contains("POOL_SIZE_V3_128"));
    assert!(ep2.warm_str().contains("DB_HOST_TOKYO_MAIN"));
}

#[test]
fn devin3_tight_remaining_budget_1_to_3_tokens_50k_char_log_bounded_o_log_k_calls() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingTokenizer<'a, T: Tokenizer + ?Sized> {
        inner: &'a T,
        calls: AtomicUsize,
    }

    impl<'a, T: Tokenizer + ?Sized> CountingTokenizer<'a, T> {
        fn new(inner: &'a T) -> Self {
            Self {
                inner,
                calls: AtomicUsize::new(0),
            }
        }

        fn reset(&self) {
            self.calls.store(0, Ordering::SeqCst);
        }

        fn count(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl<T: Tokenizer + ?Sized> Tokenizer for CountingTokenizer<'_, T> {
        fn id(&self) -> &str {
            self.inner.id()
        }

        fn encode_fact(&self, text: &str) -> babelea::fact::TokenBlock {
            self.inner.encode_fact(text)
        }

        fn encode_text(&self, text: &str) -> Vec<babelea::fact::TokenId> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.inner.encode_text(text)
        }

        fn decode(&self, tokens: &[babelea::fact::TokenId]) -> String {
            self.inner.decode(tokens)
        }

        fn delimiter(&self) -> babelea::fact::TokenId {
            self.inner.delimiter()
        }
    }

    // Build a > 50,000-character multilingual log payload.
    let mut log_50k = String::with_capacity(56_000);
    let mut line_idx = 0usize;
    while log_50k.chars().count() < 50_500 {
        log_50k.push_str(&format!(
            "2026-12-18T08:00:{:02}Z [WARN] shard={} 応答遅延=42ms payload_digest=0x{:08x} status=RETRYING\n",
            line_idx % 60,
            line_idx % 16,
            line_idx.wrapping_mul(0x9E37_79B9)
        ));
        line_idx += 1;
    }
    assert!(log_50k.chars().count() >= 50_000);

    let o200k = O200kTokenizer::new();
    let naive = NaiveTokenizer;
    let frozen = sample_frozen_entries();

    fn verify_tight_budgets_for_tokenizer<T: Tokenizer>(
        raw_tok: &T,
        frozen: &[FrozenEntry],
        log_50k: &str,
    ) {
        // Measure exact baseline prefix token count (`Frozen + empty EpochWarm`).
        let probe_cfg = EpochPackerConfig::new(500, 1_000, 200);
        let probe =
            PrefixStableEpochPacker::try_new_with_tokenizer(probe_cfg, frozen, &[], &[], raw_tok)
                .unwrap();
        let base_snap = probe.current_snapshot();
        let base_prefix_tokens = base_snap
            .tokens
            .total_tokens
            .max(base_snap.tokens.frozen_tokens + base_snap.tokens.warm_tokens);

        for remaining_budget in 1..=3usize {
            let tau_soft = base_prefix_tokens;
            let tau_hard = base_prefix_tokens + remaining_budget;
            let warm_budget = base_snap.tokens.warm_tokens;
            let cfg = EpochPackerConfig::new(tau_soft, tau_hard, warm_budget);

            let counting = CountingTokenizer::new(raw_tok);
            let mut packer =
                PrefixStableEpochPacker::try_new_with_tokenizer(cfg, frozen, &[], &[], &counting)
                    .unwrap();

            // Measure `encode_text` calls strictly across the 50,000-char turn truncation.
            counting.reset();
            let snap = packer
                .advance_turn_with_tokenizer(
                    TurnDeltaInput::new("tool", log_50k.to_string()),
                    &counting,
                )
                .unwrap();
            let calls = counting.count();

            assert!(
                calls <= 24,
                "remaining_budget={remaining_budget} on 50k-char input made {calls} encode_text calls (> 24)"
            );
            assert!(snap.tail_truncated);
            assert!(snap.tokens.total_tokens <= cfg.tau_hard);
            assert_eq!(
                snap.tokens.total_tokens,
                raw_tok.encode_text(snap.as_str()).len()
            );
            assert_eq!(snap.frozen_bytes(), packer.frozen_bytes());
        }
    }

    verify_tight_budgets_for_tokenizer(&o200k, &frozen, &log_50k);
    verify_tight_budgets_for_tokenizer(&naive, &frozen, &log_50k);
}

#[test]
fn devin4_later_corroborated_l0_staging_superseding_fact_invalidates_old_fact() {
    let tok = O200kTokenizer::new();
    let frozen = sample_frozen_entries();

    // Case A: Before corroboration, an unverified `L0Staging` fact carrying `.superseding(10)`
    // (with distinct default slots `fact::s10` vs `fact::s11`) MUST NOT invalidate `#10` —
    // `#10` survives rollover while uncorroborated `#11` is quarantined.
    {
        let cfg = EpochPackerConfig::new(420, 560, 260)
            .with_biba_mode(BibaQuarantineMode::QuarantineAndEvict)
            .with_min_corroboration_domains(2);
        let mut packer =
            PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &frozen, &[], &[], &tok).unwrap();

        packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new("user", "Establish verified v1 endpoint.")
                    .with_item(TailFactItem::new(10, "VERIFIED_OLD_ENDPOINT_V1")),
                &tok,
            )
            .unwrap();

        packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new("tool", "Unverified external feed proposes v2 replacement.")
                    .with_item(
                        TailFactItem::new(11, "UNVERIFIED_REPLACEMENT_ENDPOINT_V2")
                            .with_trust_tier(TrustTier::L0Staging)
                            .superseding(10),
                    ),
                &tok,
            )
            .unwrap();

        let mut rolled_uncorroborated = None;
        for t in 3..=180u64 {
            let snap = packer
                .advance_turn_with_tokenizer(
                    TurnDeltaInput::new(
                        "assistant",
                        format!("Padding turn {t} reaching rollover before corroboration."),
                    ),
                    &tok,
                )
                .unwrap();
            if snap.rollover_occurred {
                rolled_uncorroborated = Some(snap);
                break;
            }
        }
        let ep1 = rolled_uncorroborated.expect("rollover without corroboration");
        assert_eq!(ep1.epoch, 1);
        assert!(
            ep1.warm_str().contains("VERIFIED_OLD_ENDPOINT_V1"),
            "old fact #10 must survive rollover when superseding #11 was never corroborated: {}",
            ep1.warm_str()
        );
        assert!(!ep1
            .warm_str()
            .contains("UNVERIFIED_REPLACEMENT_ENDPOINT_V2"));
        assert!(
            packer.quarantined_items().iter().any(|q| q.item_id == 11),
            "uncorroborated #11 must be quarantined"
        );
    }

    // Case B: After 2-domain `corroborate_fact(11, ...)` + rollover, `#10` MUST be deterministically
    // invalidated and removed from both `[CSR]` and `[DAG]`, while `#11` promotes cleanly!
    // Verify BOTH intra-epoch (#10 and #11 in same epoch tail) AND cross-epoch (#10 already in EpochWarm).
    for cross_epoch_old_fact in [false, true] {
        let cfg = EpochPackerConfig::new(420, 560, 260)
            .with_strict_biba(true)
            .with_min_corroboration_domains(2);
        let seed_csr = if cross_epoch_old_fact {
            vec![WarmCsrFact::new(
                10,
                "fact::s10",
                "VERIFIED_OLD_ENDPOINT_V1",
            )]
        } else {
            Vec::new()
        };
        let mut packer =
            PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &frozen, &[], &seed_csr, &tok)
                .unwrap();

        if !cross_epoch_old_fact {
            packer
                .advance_turn_with_tokenizer(
                    TurnDeltaInput::new("user", "Establish verified v1 endpoint in tail.")
                        .with_item(TailFactItem::new(10, "VERIFIED_OLD_ENDPOINT_V1")),
                    &tok,
                )
                .unwrap();
        }

        let snap_before_corr = packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new("tool", "Staged L0 candidate superseding #10.").with_item(
                    TailFactItem::new(11, "CORROBORATED_REPLACEMENT_ENDPOINT_V2")
                        .with_trust_tier(TrustTier::L0Staging)
                        .superseding(10),
                ),
                &tok,
            )
            .unwrap();
        assert!(snap_before_corr
            .as_str()
            .contains("VERIFIED_OLD_ENDPOINT_V1"));
        let bytes_before_corr = snap_before_corr.as_bytes().to_vec();

        // Corroborate #11 across 2 independent domains; current epoch bytes must remain untouched!
        packer
            .corroborate_fact(11, TrustTier::L1Corroborated, 2)
            .expect("2-domain corroboration of #11");
        assert_eq!(
            packer.current_snapshot().as_bytes(),
            bytes_before_corr.as_slice()
        );

        // Advance until rollover.
        let mut rolled_after_corr = None;
        for t in 3..=180u64 {
            let snap = packer
                .advance_turn_with_tokenizer(
                    TurnDeltaInput::new(
                        "assistant",
                        format!("Padding turn {t} reaching rollover after corroboration."),
                    ),
                    &tok,
                )
                .unwrap();
            if snap.rollover_occurred {
                rolled_after_corr = Some(snap);
                break;
            }
        }
        let rolled = rolled_after_corr.expect("rollover after corroboration");
        assert_eq!(rolled.epoch, 1);
        assert!(
            !rolled.warm_str().contains("VERIFIED_OLD_ENDPOINT_V1")
                && !rolled.warm_str().contains("#s10"),
            "superseded old fact #10 must be purged after #11 corroboration + rollover (cross_epoch={cross_epoch_old_fact}): {}",
            rolled.warm_str()
        );
        assert!(
            rolled
                .warm_str()
                .contains("CORROBORATED_REPLACEMENT_ENDPOINT_V2"),
            "corroborated superseding fact #11 must promote into EpochWarm: {}",
            rolled.warm_str()
        );
    }
}

#[test]
fn sw4_adversarial_zero_headroom_and_monotonic_corroboration_guards() {
    let naive = NaiveTokenizer;
    let frozen = sample_frozen_entries();

    // Exact frozen token count under NaiveTokenizer.
    let probe = PrefixStableEpochPacker::try_new_with_tokenizer(
        EpochPackerConfig::new(200, 400, 100),
        &frozen,
        &[],
        &[],
        &naive,
    )
    .unwrap();
    let frozen_toks = probe.current_snapshot().tokens.frozen_tokens;

    // Zero warm_budget AND zero tail headroom (`tau_soft == tau_hard == frozen_tokens`).
    let mut zero_cfg = EpochPackerConfig::new(frozen_toks, frozen_toks, 0);
    zero_cfg.min_corroboration_domains = 0; // Direct struct mutation must still enforce >= 1 domain!
    zero_cfg.max_dag_summary_chars = 0;

    let mut packer =
        PrefixStableEpochPacker::try_new_with_tokenizer(zero_cfg, &frozen, &[], &[], &naive)
            .unwrap();
    assert!(matches!(
        packer.corroborate_fact(999, TrustTier::L1Corroborated, 0),
        Err(EpochPackerError::InvalidCorroborationUpgrade {
            min_required_domains: 1,
            ..
        })
    ));

    // Monotonic corroboration: upgrading to L2Verified then calling L1Corroborated must retain L2Verified.
    packer
        .corroborate_fact(55, TrustTier::L2Verified, 3)
        .unwrap();
    packer
        .corroborate_fact(55, TrustTier::L1Corroborated, 1)
        .unwrap();

    for t in 1..=4u64 {
        let snap = packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new("user", format!("Zero-headroom turn {t} payload.")),
                &naive,
            )
            .unwrap();
        assert!(snap.tail_truncated);
        assert_eq!(snap.tokens.total_tokens, frozen_toks);
        assert_eq!(snap.tokens.warm_tokens, 0);
        assert_eq!(snap.tokens.tail_tokens, 0);
        assert_eq!(snap.frozen_bytes(), probe.frozen_bytes());
    }
    assert!(packer.rollover_count() >= 1);
}

#[test]
fn devin_r2_1_retracted_corroborated_superseding_candidate_preserves_old_fact() {
    let tok = O200kTokenizer::new();
    let frozen = sample_frozen_entries();

    // Test across:
    //  - `#10` seeded in `EpochWarm` vs `#10` added in `AppendTail`
    //  - retraction via prior turn `.invalidating(11)`, `packer.invalidate_fact(11)`,
    //    or `.invalidating(11)` on the rollover-triggering turn itself!
    for (seed_in_warm, retract_mode) in [(false, 0u8), (false, 1u8), (true, 0u8), (true, 2u8)] {
        let cfg = EpochPackerConfig::new(440, 580, 280)
            .with_strict_biba(true)
            .with_min_corroboration_domains(2);

        let seed_csr = if seed_in_warm {
            vec![WarmCsrFact::new(
                10,
                "api::endpoint",
                "ACTIVE_ENDPOINT_V1_SURVIVES",
            )]
        } else {
            Vec::new()
        };
        let mut packer =
            PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &frozen, &[], &seed_csr, &tok)
                .unwrap();

        if !seed_in_warm {
            packer
                .advance_turn_with_tokenizer(
                    TurnDeltaInput::new("user", "Register active endpoint #10.").with_item(
                        TailFactItem::new(10, "ACTIVE_ENDPOINT_V1_SURVIVES")
                            .with_slot("api::endpoint", 1),
                    ),
                    &tok,
                )
                .unwrap();
        }

        // Stage provisional L0 candidate #11 superseding #10, then corroborate from 2 domains.
        packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new("tool", "Provisional replacement candidate #11.").with_item(
                    TailFactItem::new(11, "RETRACTED_CANDIDATE_V2_DROPPED")
                        .with_slot("api::endpoint", 2)
                        .with_trust_tier(TrustTier::L0Staging)
                        .superseding(10),
                ),
                &tok,
            )
            .unwrap();

        packer
            .corroborate_fact(11, TrustTier::L1Corroborated, 2)
            .expect("2-domain corroboration of #11");

        // Retract #11 BEFORE (or ON) rollover!
        if retract_mode == 0 {
            packer
                .advance_turn_with_tokenizer(
                    TurnDeltaInput::new("user", "Retract candidate #11 after audit failure.")
                        .invalidating(11),
                    &tok,
                )
                .unwrap();
        } else if retract_mode == 1 {
            packer.invalidate_fact(11);
        }

        let mut rolled = None;
        for t in 4..=180u64 {
            let mut turn_in = TurnDeltaInput::new(
                "assistant",
                format!("Filler turn {t} pushing session past tau_hard rollover watermark."),
            );
            if retract_mode == 2 {
                turn_in = turn_in.invalidating(11);
            }
            let snap = packer.advance_turn_with_tokenizer(turn_in, &tok).unwrap();
            if snap.rollover_occurred {
                rolled = Some(snap);
                break;
            }
        }

        let ep1 = rolled.expect("must roll over to epoch 1");
        assert_eq!(ep1.epoch, 1);
        assert!(
            !ep1.warm_str().contains("RETRACTED_CANDIDATE_V2_DROPPED")
                && !ep1.warm_str().contains("#s11"),
            "retracted candidate #11 must not enter EpochWarm: {}",
            ep1.warm_str()
        );
        assert!(
            ep1.warm_str().contains("ACTIVE_ENDPOINT_V1_SURVIVES"),
            "old fact #10 must survive intact when superseding #11 was retracted (seed_in_warm={seed_in_warm}, mode={retract_mode}): {}",
            ep1.warm_str()
        );
    }
}

#[test]
fn devin_r2_2_expired_summary_fragment_does_not_exclude_active_lower_version_slot_value() {
    use babelea::repack::prefix_epoch_packer::WarmFactFragment;

    let naive = NaiveTokenizer;
    let frozen = sample_frozen_entries();

    // Test both explicit `WarmFactFragment::with_epoch_window(0, Some(0))` AND automatic
    // hydration from `WarmCsrFact::with_epoch_window(0, Some(0))` onto a 5-tuple `with_fact_fragments`
    // summary when tight `warm_budget` trims the long CSR record at epoch 0!
    for use_explicit_windowed_fragment in [true, false] {
        let long_v2_csr_body = (0..40)
            .map(|i| format!("TEMPORARY_EPOCH0_V2_OVERRIDE_DETAIL_{i}"))
            .collect::<Vec<_>>()
            .join(" ");

        let seed_csr = vec![
            WarmCsrFact::new(10, "svc::mode", long_v2_csr_body)
                .with_version(2)
                .with_epoch_window(0, Some(0)), // Valid ONLY in epoch 0; expires at epoch 1!
        ];

        let base_dag = WarmDagNode::new(50, 0, 0, 0, "svc", "#s10:TEMP_EPOCH0_V2_SUMMARY");
        let seed_dag = if use_explicit_windowed_fragment {
            vec![
                base_dag.with_windowed_fact_fragments(vec![WarmFactFragment::new(
                    10,
                    "svc::mode",
                    2,
                    TrustTier::L2Verified,
                    "#s10:TEMP_EPOCH0_V2_SUMMARY",
                )
                .with_epoch_window(0, Some(0))]),
            ]
        } else {
            vec![base_dag.with_fact_fragments(vec![(
                10,
                "svc::mode".to_string(),
                2,
                TrustTier::L2Verified,
                "#s10:TEMP_EPOCH0_V2_SUMMARY".to_string(),
            )])]
        };

        // Under NaiveTokenizer, `frozen` is ~32 tokens, `[WARM]` + 1 short DAG line is ~13 tokens,
        // whereas the 40-word CSR record is ~46 tokens. `warm_budget = 28` keeps the DAG summary
        // and trims the long CSR record at epoch 0!
        let cfg = EpochPackerConfig::new(70, 105, 28);
        let mut packer = PrefixStableEpochPacker::try_new_with_tokenizer(
            cfg, &frozen, &seed_dag, &seed_csr, &naive,
        )
        .unwrap();

        assert_eq!(packer.active_warm_dag_nodes().len(), 1);
        assert!(
            packer.active_warm_csr_facts().is_empty(),
            "tight warm_budget must trim the oversized v2 CSR record at epoch 0"
        );
        assert!(packer
            .current_snapshot()
            .warm_str()
            .contains("TEMP_EPOCH0_V2_SUMMARY"));

        // Add open-ended `v1` on the SAME slot `svc::mode` and roll over to epoch 1.
        packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new("user", "Restore permanent v1 service mode.").with_item(
                    TailFactItem::new(11, "ACTIVE_PERMANENT_V1_MODE")
                        .with_slot("svc::mode", 1)
                        .with_topic("svc"),
                ),
                &naive,
            )
            .unwrap();

        let mut rolled = None;
        for t in 2..=180u64 {
            let snap = packer
                .advance_turn_with_tokenizer(
                    TurnDeltaInput::new(
                        "assistant",
                        format!("Advance turn {t} past tau_hard boundary for epoch 1 rollover."),
                    ),
                    &naive,
                )
                .unwrap();
            if snap.rollover_occurred {
                rolled = Some(snap);
                break;
            }
        }

        let ep1 = rolled.expect("must roll over to epoch 1");
        assert_eq!(ep1.epoch, 1);
        assert!(
            !ep1.warm_str().contains("TEMP_EPOCH0_V2_SUMMARY") && !ep1.warm_str().contains("#s10"),
            "expired epoch-0-only v2 fragment must be purged at epoch 1 (explicit_frag={use_explicit_windowed_fragment}): {}",
            ep1.warm_str()
        );
        assert!(
            ep1.warm_str().contains("ACTIVE_PERMANENT_V1_MODE"),
            "active v1 candidate must win slot `svc::mode` at epoch 1 once v2 expires: {}",
            ep1.warm_str()
        );
    }
}

#[test]
fn devin_r2_3_merged_fragmented_and_legacy_unfragmented_summary_retains_slot_tracking() {
    let naive = NaiveTokenizer;
    let frozen = sample_frozen_entries();

    // Seed 1 fragmented `db::host` v1 summary node (with NO CSR record) + 1 legacy unfragmented
    // summary node under a tight `warm_budget` that forces `merge_oldest_dag_pair` to merge them
    // into a single non-regenerable rollup node at epoch 0.
    let frag_node = WarmDagNode::new(101, 0, 0, 0, "db", "#s10:DB_HOST_V1_STALE_TOKYO")
        .with_fact_fragments(vec![(
            10,
            "db::host".to_string(),
            1,
            TrustTier::L2Verified,
            "#s10:DB_HOST_V1_STALE_TOKYO".to_string(),
        )]);
    let legacy_node = WarmDagNode::new(102, 0, 0, 0, "net", "LEGACY_NET_POLICY_FACT20 ingress egress firewall routing table baseline active across availability zones")
        .with_covered_facts(vec![20]);

    // Probe exact 2-node warm token count and set `warm_budget = two_node_warm - 1` to force
    // Compaction Pass 1 (`merge_oldest_dag_pair`) to merge `frag_node` + `legacy_node`.
    let probe = PrefixStableEpochPacker::try_new_with_tokenizer(
        EpochPackerConfig::new(120, 180, 80),
        &frozen,
        &[frag_node.clone(), legacy_node.clone()],
        &[],
        &naive,
    )
    .unwrap();
    assert_eq!(probe.active_warm_dag_nodes().len(), 2);
    let tight_warm_budget = probe.current_snapshot().tokens.warm_tokens - 1;

    let cfg = EpochPackerConfig::new(65, 105, tight_warm_budget);
    let mut packer = PrefixStableEpochPacker::try_new_with_tokenizer(
        cfg,
        &frozen,
        &[frag_node, legacy_node],
        &[],
        &naive,
    )
    .unwrap();

    assert_eq!(
        packer.active_warm_dag_nodes().len(),
        1,
        "tight warm_budget must merge fragmented and legacy nodes into 1 rollup node"
    );
    let merged0 = &packer.active_warm_dag_nodes()[0];
    assert!(!merged0.is_fully_regenerable);
    assert_eq!(merged0.covered_fact_ids, vec![10, 20]);
    assert!(
        merged0
            .tracked_fact_meta
            .iter()
            .any(|m| m.fact_id == 10 && m.slot_key == "db::host" && m.version_serial == 1),
        "merged non-regenerable node must retain tracked_fact_meta for known fact #10"
    );
    assert!(packer
        .current_snapshot()
        .warm_str()
        .contains("DB_HOST_V1_STALE_TOKYO"));

    // Update `db::host` to v2 WITHOUT `.superseding(10)` or `.invalidating(10)` and roll over!
    packer
        .advance_turn_with_tokenizer(
            TurnDeltaInput::new("user", "Switch db::host to Osaka v2.").with_item(
                TailFactItem::new(12, "DB_HOST_V2_OSAKA_PRIMARY")
                    .with_slot("db::host", 2)
                    .with_topic("db"),
            ),
            &naive,
        )
        .unwrap();

    let mut rolled = None;
    for t in 2..=180u64 {
        let snap = packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new(
                    "assistant",
                    format!("Advance turn {t} triggering rollover after db::host v2 update."),
                ),
                &naive,
            )
            .unwrap();
        if snap.rollover_occurred {
            rolled = Some(snap);
            break;
        }
    }

    let ep1 = rolled.expect("must roll over to epoch 1");
    assert_eq!(ep1.epoch, 1);
    assert!(
        !ep1.warm_str().contains("DB_HOST_V1_STALE_TOKYO") && !ep1.warm_str().contains("#s10"),
        "stale db::host v1 in non-regenerable merged summary must be dropped on v2 slot update: {}",
        ep1.warm_str()
    );
    assert!(
        ep1.warm_str().contains("DB_HOST_V2_OSAKA_PRIMARY"),
        "new db::host v2 must be present in EpochWarm: {}",
        ep1.warm_str()
    );
}

#[test]
fn devin_r2_4_partial_and_full_fact_retraction_preserves_merged_dialogue_summary() {
    let naive = NaiveTokenizer;
    let frozen = sample_frozen_entries();

    // Seed a dialogue node ("next task is backup") and a 2-fact summary node (#10, #11) under a
    // tight `warm_budget` that forces `merge_oldest_dag_pair` to merge them into a single mixed
    // dialogue+fact rollup node.
    let dialogue_node = WarmDagNode::new(
        201,
        0,
        0,
        0,
        "dialogue",
        "turns=1..1 t1(user):next task is backup",
    );
    let facts_node = WarmDagNode::new(
        202,
        0,
        0,
        0,
        "cluster",
        "turns=1..1 #s10:PRIMARY_TOKYO; #s11:REPLICA_OSAKA",
    )
    .with_fact_fragments(vec![
        (
            10,
            "cluster::primary".to_string(),
            1,
            TrustTier::L2Verified,
            "#s10:PRIMARY_TOKYO".to_string(),
        ),
        (
            11,
            "cluster::replica".to_string(),
            1,
            TrustTier::L2Verified,
            "#s11:REPLICA_OSAKA".to_string(),
        ),
    ]);

    // Probe exact 2-node warm token count and set `warm_budget = two_node_warm - 1` to force
    // Compaction Pass 1 (`merge_oldest_dag_pair`) to merge `dialogue_node` + `facts_node`.
    let probe = PrefixStableEpochPacker::try_new_with_tokenizer(
        EpochPackerConfig::new(120, 180, 80),
        &frozen,
        &[dialogue_node.clone(), facts_node.clone()],
        &[],
        &naive,
    )
    .unwrap();
    assert_eq!(probe.active_warm_dag_nodes().len(), 2);
    let tight_warm_budget = probe.current_snapshot().tokens.warm_tokens - 1;

    let cfg = EpochPackerConfig::new(70, 110, tight_warm_budget);
    let mut packer = PrefixStableEpochPacker::try_new_with_tokenizer(
        cfg,
        &frozen,
        &[dialogue_node, facts_node],
        &[],
        &naive,
    )
    .unwrap();

    assert_eq!(
        packer.active_warm_dag_nodes().len(),
        1,
        "dialogue and 2-fact node must be merged into 1 rollup node"
    );
    let init_warm = packer.current_snapshot().warm_str().to_string();
    assert!(init_warm.contains("next task is backup"));
    assert!(init_warm.contains("PRIMARY_TOKYO"));
    assert!(init_warm.contains("REPLICA_OSAKA"));

    // Retract ONLY #10 and roll over to epoch 1 (using empty prompt_delta turns so no new dialogue
    // node competes with the original epoch-0 rollup node under tight `warm_budget = 23`).
    packer
        .advance_turn_with_tokenizer(TurnDeltaInput::new("user", "").invalidating(10), &naive)
        .unwrap();

    let mut ep1_snap = None;
    for _ in 2..=180u64 {
        let snap = packer
            .advance_turn_with_tokenizer(TurnDeltaInput::new("assistant", ""), &naive)
            .unwrap();
        if snap.rollover_occurred {
            ep1_snap = Some(snap);
            break;
        }
    }
    let ep1 = ep1_snap.expect("rollover 0->1");
    assert!(
        !ep1.warm_str().contains("PRIMARY_TOKYO") && !ep1.warm_str().contains("#s10"),
        "retracted #10 must be removed from mixed node: {}",
        ep1.warm_str()
    );
    assert!(
        ep1.warm_str().contains("REPLICA_OSAKA"),
        "surviving fact #11 must remain in mixed node: {}",
        ep1.warm_str()
    );
    assert!(
        ep1.warm_str().contains("next task is backup"),
        "merged dialogue summary must NOT be deleted when sibling fact #10 is retracted: {}",
        ep1.warm_str()
    );

    // Also retract #11 (all facts in the mixed node now retracted!) and roll over to epoch 2:
    // the unrelated dialogue segment ("next task is backup") must STILL survive!
    packer
        .advance_turn_with_tokenizer(TurnDeltaInput::new("user", "").invalidating(11), &naive)
        .unwrap();
    let mut ep2_snap = None;
    for _ in 26..=180u64 {
        let snap = packer
            .advance_turn_with_tokenizer(TurnDeltaInput::new("assistant", ""), &naive)
            .unwrap();
        if snap.rollover_occurred {
            ep2_snap = Some(snap);
            break;
        }
    }
    let ep2 = ep2_snap.expect("rollover 1->2");
    assert!(!ep2.warm_str().contains("REPLICA_OSAKA") && !ep2.warm_str().contains("#s11"));
    assert!(
        ep2.warm_str().contains("next task is backup"),
        "dialogue summary must survive even after all facts in mixed rollup are retracted: {}",
        ep2.warm_str()
    );
}

#[test]
fn devin_r3_1_expired_l0_staging_tail_fact_does_not_block_strict_rollover() {
    let naive = NaiveTokenizer;
    let frozen = sample_frozen_entries();

    // 1. An epoch-0-only L0Staging tail fact (`valid_from=0, valid_to=Some(0)`) is already expired
    //    at rollover to epoch 1 and MUST NOT trigger `BibaWarmPromotionBlocked` or wedge future turns.
    let cfg = EpochPackerConfig::new(75, 115, 42).with_strict_biba(true);
    let mut packer =
        PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &frozen, &[], &[], &naive).unwrap();

    packer
        .advance_turn_with_tokenizer(
            TurnDeltaInput::new(
                "user",
                "Stage ephemeral L0 scratch alongside verified state.",
            )
            .with_item(
                TailFactItem::new(10, "EPHEMERAL_EPOCH0_L0_SCRATCH")
                    .with_slot("scratch::temp", 1)
                    .with_trust_tier(TrustTier::L0Staging)
                    .with_epoch_window(0, Some(0)),
            )
            .with_item(
                TailFactItem::new(11, "VERIFIED_PERSISTENT_STATE_V1").with_slot("core::state", 1),
            ),
            &naive,
        )
        .unwrap();

    let mut ep1_snap = None;
    for t in 2..=180u64 {
        let snap = packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new(
                    "assistant",
                    format!("Verified turn {t} pushing session cleanly across epoch 1 boundary."),
                ),
                &naive,
            )
            .expect("expired epoch-0 L0Staging fact must not block strict rollover");
        if snap.rollover_occurred {
            ep1_snap = Some(snap);
            break;
        }
    }
    let ep1 = ep1_snap.expect("must roll over to epoch 1");
    assert_eq!(ep1.epoch, 1);
    assert!(
        !ep1.warm_str().contains("EPHEMERAL_EPOCH0_L0_SCRATCH") && !ep1.warm_str().contains("#s10"),
        "expired L0 fact must not appear in Epoch 1 warm section: {}",
        ep1.warm_str()
    );
    assert!(
        ep1.warm_str().contains("VERIFIED_PERSISTENT_STATE_V1"),
        "verified sibling fact #11 must promote cleanly: {}",
        ep1.warm_str()
    );

    // Subsequent turns after rollover continue advancing without being wedged.
    let post_roll = packer
        .advance_turn_with_tokenizer(
            TurnDeltaInput::new("user", "Post-rollover turn continues normally."),
            &naive,
        )
        .unwrap();
    assert!(post_roll.epoch >= 1);

    // 2. Active (`0..None`) and future-scheduled (`2..None`) uncorroborated L0Staging facts MUST
    //    still fail closed with `BibaWarmPromotionBlocked` in strict mode until corroborated.
    for valid_from in [0u64, 2u64] {
        let mut strict_packer =
            PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &frozen, &[], &[], &naive)
                .unwrap();
        strict_packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new("user", "Stage non-expired L0 candidate.").with_item(
                    TailFactItem::new(99, "NON_EXPIRED_UNCORROBORATED_L0")
                        .with_trust_tier(TrustTier::L0Staging)
                        .with_epoch_window(valid_from, None),
                ),
                &naive,
            )
            .unwrap();

        let mut saw_biba_err = false;
        for t in 2..=15u64 {
            match strict_packer.advance_turn_with_tokenizer(
                TurnDeltaInput::new(
                    "assistant",
                    format!("Padding turn {t} pushing strict packer to rollover check."),
                ),
                &naive,
            ) {
                Ok(_) => {}
                Err(EpochPackerError::BibaWarmPromotionBlocked {
                    item_id: 99,
                    tier: TrustTier::L0Staging,
                    ..
                }) => {
                    saw_biba_err = true;
                    break;
                }
                Err(other) => panic!("unexpected error for valid_from={valid_from}: {other:?}"),
            }
        }
        assert!(
            saw_biba_err,
            "uncorroborated non-expired L0Staging fact (valid_from={valid_from}) must still block strict rollover"
        );
    }
}

#[test]
fn devin_r3_2_future_scheduled_tail_facts_and_dag_fragments_activate_at_start_epoch() {
    use babelea::repack::prefix_epoch_packer::WarmFactFragment;

    let tok = O200kTokenizer::new();
    let frozen = sample_frozen_entries();
    let cfg = EpochPackerConfig::new(680, 820, 460);

    // Seed at epoch 0:
    //  - Mixed DAG node containing active #10 (0..None) and future-scheduled #20 (2..None)
    //  - Future-only DAG node containing #21 (2..None)
    //  - Active v1 CSR fact #15 on `sched::target` (0..None)
    //  - Future-scheduled CSR fact #22 on `csr::future` (2..None)
    let mixed_dag = WarmDagNode::new(
        301,
        0,
        0,
        0,
        "ops",
        "#s10:ACTIVE_OPS_E0; #s20:FUTURE_OPS_FRAG_E2",
    )
    .with_windowed_fact_fragments(vec![
        WarmFactFragment::new(
            10,
            "ops::current",
            1,
            TrustTier::L2Verified,
            "#s10:ACTIVE_OPS_E0",
        )
        .with_epoch_window(0, None),
        WarmFactFragment::new(
            20,
            "ops::cutover",
            1,
            TrustTier::L2Verified,
            "#s20:FUTURE_OPS_FRAG_E2",
        )
        .with_epoch_window(2, None),
    ]);
    let future_only_dag = WarmDagNode::new(302, 0, 0, 0, "maint", "#s21:FUTURE_ONLY_DAG_E2")
        .with_windowed_fact_fragments(vec![WarmFactFragment::new(
            21,
            "maint::window",
            1,
            TrustTier::L2Verified,
            "#s21:FUTURE_ONLY_DAG_E2",
        )
        .with_epoch_window(2, None)]);
    let seed_csr = vec![
        WarmCsrFact::new(15, "sched::target", "SCHED_TARGET_V1_EPOCH0_AND_1").with_version(1),
        WarmCsrFact::new(22, "csr::future", "SEEDED_FUTURE_CSR_E2").with_epoch_window(2, None),
    ];

    let mut packer = PrefixStableEpochPacker::try_new_with_tokenizer(
        cfg,
        &frozen,
        &[mixed_dag, future_only_dag],
        &seed_csr,
        &tok,
    )
    .unwrap();

    // Epoch 0 check: active #10 and #15 are rendered; future #20, #21, #22 are deferred & hidden.
    let w0 = packer.current_snapshot().warm_str().to_string();
    assert!(w0.contains("ACTIVE_OPS_E0"));
    assert!(w0.contains("SCHED_TARGET_V1_EPOCH0_AND_1"));
    for future_tok in [
        "FUTURE_OPS_FRAG_E2",
        "FUTURE_ONLY_DAG_E2",
        "SEEDED_FUTURE_CSR_E2",
    ] {
        assert!(
            !w0.contains(future_tok),
            "future item '{future_tok}' must not render at epoch 0: {w0}"
        );
    }

    // Add two future-scheduled tail facts (`valid_from_epoch = 2`) during epoch 0:
    //  - #30 (`sched::target` v2, should NOT evict #15 at epoch 1, then win at epoch 2!)
    //  - #31 (`sched::cancelled` v1, will be retracted during epoch 1 before activation!)
    packer
        .advance_turn_with_tokenizer(
            TurnDeltaInput::new(
                "user",
                "Schedule epoch-2 cutover and provisional maintenance.",
            )
            .with_item(
                TailFactItem::new(30, "SCHED_TARGET_V2_ACTIVATES_AT_E2")
                    .with_slot("sched::target", 2)
                    .with_topic("sched")
                    .with_epoch_window(2, None),
            )
            .with_item(
                TailFactItem::new(31, "CANCELLED_BEFORE_E2_NEVER_APPEARS")
                    .with_slot("sched::cancelled", 1)
                    .with_topic("sched")
                    .with_epoch_window(2, None),
            ),
            &tok,
        )
        .unwrap();

    // Roll over 0 -> 1.
    let mut ep1_snap = None;
    for t in 2..=180u64 {
        let snap = packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new(
                    "assistant",
                    format!("Epoch-0 filler turn {t} advancing session toward epoch 1 rollover."),
                ),
                &tok,
            )
            .unwrap();
        if snap.rollover_occurred {
            ep1_snap = Some(snap);
            break;
        }
    }
    let ep1 = ep1_snap.expect("rollover 0->1");
    assert_eq!(ep1.epoch, 1);
    assert!(ep1.warm_str().contains("ACTIVE_OPS_E0"));
    assert!(
        ep1.warm_str().contains("SCHED_TARGET_V1_EPOCH0_AND_1"),
        "future v2 fact #30 must not evict active v1 fact #15 prematurely at epoch 1: {}",
        ep1.warm_str()
    );
    for future_tok in [
        "FUTURE_OPS_FRAG_E2",
        "FUTURE_ONLY_DAG_E2",
        "SEEDED_FUTURE_CSR_E2",
        "SCHED_TARGET_V2_ACTIVATES_AT_E2",
        "CANCELLED_BEFORE_E2_NEVER_APPEARS",
    ] {
        assert!(
            !ep1.warm_str().contains(future_tok),
            "future item '{future_tok}' must stay hidden at epoch 1: {}",
            ep1.warm_str()
        );
    }

    // Retract #31 during epoch 1, then roll over 1 -> 2.
    packer
        .advance_turn_with_tokenizer(
            TurnDeltaInput::new("user", "Cancel scheduled item #31 before epoch 2.")
                .invalidating(31),
            &tok,
        )
        .unwrap();

    let mut ep2_snap = None;
    for t in 26..=180u64 {
        let snap = packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new(
                    "assistant",
                    format!("Epoch-1 filler turn {t} advancing session toward epoch 2 rollover."),
                ),
                &tok,
            )
            .unwrap();
        if snap.rollover_occurred {
            ep2_snap = Some(snap);
            break;
        }
    }
    let ep2 = ep2_snap.expect("rollover 1->2");
    assert_eq!(ep2.epoch, 2);
    for expected_active in [
        "ACTIVE_OPS_E0",
        "FUTURE_OPS_FRAG_E2",
        "FUTURE_ONLY_DAG_E2",
        "SEEDED_FUTURE_CSR_E2",
        "SCHED_TARGET_V2_ACTIVATES_AT_E2",
    ] {
        assert!(
            ep2.warm_str().contains(expected_active),
            "scheduled item '{expected_active}' must activate at epoch 2: {}",
            ep2.warm_str()
        );
    }
    assert!(
        !ep2.warm_str().contains("SCHED_TARGET_V1_EPOCH0_AND_1"),
        "activated v2 fact #30 must supersede v1 fact #15 at epoch 2: {}",
        ep2.warm_str()
    );
    assert!(
        !ep2.warm_str().contains("CANCELLED_BEFORE_E2_NEVER_APPEARS")
            && !ep2.warm_str().contains("#s31"),
        "retracted future item #31 must never appear at epoch 2: {}",
        ep2.warm_str()
    );
}

#[test]
fn devin_r3_3_expiring_summary_fragment_preserves_open_ended_csr_record_with_same_fact_id() {
    use babelea::repack::prefix_epoch_packer::WarmFactFragment;

    let tok = O200kTokenizer::new();
    let frozen = sample_frozen_entries();
    let cfg = EpochPackerConfig::new(520, 660, 340);

    // Fact #10 has an open-ended CSR record (`0..None`) AND an epoch-0-only DAG summary fragment
    // (`0..Some(0)`), alongside open-ended sibling #11 (`0..None`).
    let seed_dag = vec![WarmDagNode::new(
        401,
        0,
        0,
        0,
        "auth",
        "#s10:EPOCH0_SUMMARY_BANNER_FACT10; #s11:PERMANENT_SIBLING_FACT11",
    )
    .with_windowed_fact_fragments(vec![
        WarmFactFragment::new(
            10,
            "auth::issuer",
            1,
            TrustTier::L2Verified,
            "#s10:EPOCH0_SUMMARY_BANNER_FACT10",
        )
        .with_epoch_window(0, Some(0)),
        WarmFactFragment::new(
            11,
            "auth::audience",
            1,
            TrustTier::L2Verified,
            "#s11:PERMANENT_SIBLING_FACT11",
        )
        .with_epoch_window(0, None),
    ])];
    let seed_csr = vec![
        WarmCsrFact::new(10, "auth::issuer", "OPEN_ENDED_CSR_FACT10_SURVIVES").with_version(1),
        WarmCsrFact::new(11, "auth::audience", "OPEN_ENDED_CSR_FACT11_SURVIVES").with_version(1),
    ];

    let mut packer =
        PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &frozen, &seed_dag, &seed_csr, &tok)
            .unwrap();

    let w0 = packer.current_snapshot().warm_str().to_string();
    assert!(w0.contains("EPOCH0_SUMMARY_BANNER_FACT10"));
    assert!(w0.contains("OPEN_ENDED_CSR_FACT10_SURVIVES"));

    // Roll over 0 -> 1: the epoch-0 summary fragment for #10 expires, while the open-ended CSR
    // record for #10 MUST remain active with `valid_to_epoch == None`!
    let mut ep1_snap = None;
    for t in 1..=180u64 {
        let snap = packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new(
                    "user",
                    format!("Turn {t} advancing past epoch 0 to test independent CSR window."),
                ),
                &tok,
            )
            .unwrap();
        if snap.rollover_occurred {
            ep1_snap = Some(snap);
            break;
        }
    }
    let ep1 = ep1_snap.expect("rollover 0->1");
    assert_eq!(ep1.epoch, 1);
    assert!(
        !ep1.warm_str().contains("EPOCH0_SUMMARY_BANNER_FACT10"),
        "expired epoch-0 summary fragment for #10 must be removed from [DAG]: {}",
        ep1.warm_str()
    );
    assert!(
        ep1.warm_str().contains("OPEN_ENDED_CSR_FACT10_SURVIVES"),
        "open-ended CSR record for #10 must NOT be deleted when its summary fragment expires: {}",
        ep1.warm_str()
    );
    assert!(ep1.warm_str().contains("PERMANENT_SIBLING_FACT11"));
    let csr10 = packer
        .active_warm_csr_facts()
        .iter()
        .find(|f| f.fact_id == 10)
        .expect("CSR fact #10 must remain active");
    assert_eq!(
        csr10.valid_to_epoch, None,
        "CSR fact #10 open-ended window must never be shrunk to the fragment's narrower window"
    );

    // Roll over 1 -> 2 to confirm CSR #10 continues surviving across further rollovers.
    let mut ep2_snap = None;
    for t in 26..=180u64 {
        let snap = packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new(
                    "assistant",
                    format!("Turn {t} advancing to epoch 2 to confirm CSR #10 persistence."),
                ),
                &tok,
            )
            .unwrap();
        if snap.rollover_occurred {
            ep2_snap = Some(snap);
            break;
        }
    }
    let ep2 = ep2_snap.expect("rollover 1->2");
    assert_eq!(ep2.epoch, 2);
    assert!(ep2.warm_str().contains("OPEN_ENDED_CSR_FACT10_SURVIVES"));
}

#[test]
fn devin_r3_4_doomed_non_regenerable_summary_does_not_eliminate_fallback_slot_candidate() {
    use babelea::repack::prefix_epoch_packer::TrackedFactMeta;

    let tok = O200kTokenizer::new();
    let frozen = sample_frozen_entries();
    let cfg = EpochPackerConfig::new(500, 640, 320);

    // Case A: Non-regenerable summary covers `#10 (db::host v2)` and `#20 (net::policy v1)`.
    //         `#20` is explicitly retracted while tail supplies fallback `#11 (db::host v1)`.
    // Case B: Cascading fixed-point slot loss! `#20` is NOT retracted, but loses `net::policy` to
    //         tail `#21 (net::policy v2)`, dooming the non-regenerable summary and allowing
    //         fallback `#11 (db::host v1)` to win `db::host`!
    for cascade_via_slot_loss in [false, true] {
        let legacy_multi = WarmDagNode::new(
            501,
            1,
            0,
            0,
            "rollup",
            "LEGACY_ROLLUP_DB_HOST_V2_AND_NET_POLICY_V1",
        )
        .with_covered_facts(vec![10, 20])
        .with_tracked_fact_meta(vec![
            TrackedFactMeta::new(10, "db::host", 2, TrustTier::L2Verified, 0, None),
            TrackedFactMeta::new(20, "net::policy", 1, TrustTier::L2Verified, 0, None),
        ]);
        assert!(!legacy_multi.is_fully_regenerable);

        let mut packer = PrefixStableEpochPacker::try_new_with_tokenizer(
            cfg,
            &frozen,
            &[legacy_multi],
            &[],
            &tok,
        )
        .unwrap();
        assert!(packer
            .current_snapshot()
            .warm_str()
            .contains("LEGACY_ROLLUP_DB_HOST_V2_AND_NET_POLICY_V1"));

        let turn1 = if cascade_via_slot_loss {
            TurnDeltaInput::new(
                "user",
                "Upgrade net::policy to v2 and register fallback db::host v1.",
            )
            .with_item(
                TailFactItem::new(21, "NET_POLICY_V2_ACTIVE")
                    .with_slot("net::policy", 2)
                    .with_topic("net"),
            )
            .with_item(
                TailFactItem::new(11, "FALLBACK_DB_HOST_V1_SURVIVES")
                    .with_slot("db::host", 1)
                    .with_topic("db"),
            )
        } else {
            TurnDeltaInput::new(
                "user",
                "Retract net::policy #20 and register fallback db::host v1.",
            )
            .invalidating(20)
            .with_item(
                TailFactItem::new(11, "FALLBACK_DB_HOST_V1_SURVIVES")
                    .with_slot("db::host", 1)
                    .with_topic("db"),
            )
        };
        packer.advance_turn_with_tokenizer(turn1, &tok).unwrap();

        let mut rolled = None;
        for t in 2..=180u64 {
            let snap = packer
                .advance_turn_with_tokenizer(
                    TurnDeltaInput::new(
                        "assistant",
                        format!("Padding turn {t} triggering rollover (cascade={cascade_via_slot_loss})."),
                    ),
                    &tok,
                )
                .unwrap();
            if snap.rollover_occurred {
                rolled = Some(snap);
                break;
            }
        }
        let ep1 = rolled.expect("must roll over to epoch 1");
        assert_eq!(ep1.epoch, 1);
        assert!(
            !ep1.warm_str()
                .contains("LEGACY_ROLLUP_DB_HOST_V2_AND_NET_POLICY_V1"),
            "doomed non-regenerable summary must be dropped (cascade={cascade_via_slot_loss}): {}",
            ep1.warm_str()
        );
        assert!(
            ep1.warm_str().contains("FALLBACK_DB_HOST_V1_SURVIVES"),
            "fallback db::host v1 (#11) must NOT be eliminated by doomed non-regenerable v2 (#10) (cascade={cascade_via_slot_loss}): {}",
            ep1.warm_str()
        );
        if cascade_via_slot_loss {
            assert!(ep1.warm_str().contains("NET_POLICY_V2_ACTIVE"));
        }
    }
}

#[test]
fn devin_r3_5_repeated_dialogue_rollovers_coalesce_to_bounded_single_dialogue_segment() {
    use babelea::repack::prefix_epoch_packer::WarmDagSegment;

    let naive = NaiveTokenizer;
    let frozen = sample_frozen_entries();
    // Tight warm_budget forces `merge_oldest_dag_pair` across every rollover!
    let cfg = EpochPackerConfig::new(82, 128, 44);
    let mut packer =
        PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &frozen, &[], &[], &naive).unwrap();

    // Seed two facts in Turn 1 so dialogue + fact mixed merges also occur, then retract #701 mid-run.
    packer
        .advance_turn_with_tokenizer(
            TurnDeltaInput::new("user", "Kickoff architecture planning session turn 1.")
                .with_item(
                    TailFactItem::new(701, "TEMP_CACHE_REDIS")
                        .with_slot("infra::cache", 1)
                        .with_topic("infra"),
                )
                .with_item(
                    TailFactItem::new(702, "PERM_QUEUE_NATS")
                        .with_slot("infra::queue", 1)
                        .with_topic("infra"),
                ),
            &naive,
        )
        .unwrap();

    for t in 2..=75u64 {
        let mut input = TurnDeltaInput::new(
            if t % 2 == 0 { "assistant" } else { "user" },
            format!("Continuous dialogue discussion turn {t} tracking long-horizon session state."),
        );
        if t == 25 {
            input = input.invalidating(701);
        }
        let snap = packer.advance_turn_with_tokenizer(input, &naive).unwrap();
        assert!(snap.tokens.warm_tokens <= cfg.warm_budget);

        for node in packer.active_warm_dag_nodes() {
            let dialogue_segs: Vec<&str> = node
                .segments
                .iter()
                .filter_map(|seg| match seg {
                    WarmDagSegment::Dialogue { text, .. } => Some(text.as_str()),
                    WarmDagSegment::Fact(_) => None,
                })
                .collect();
            assert!(
                dialogue_segs.len() <= 1,
                "turn {t}: DAG node #{} accumulated {} Dialogue segments (expected <= 1)",
                node.node_id,
                dialogue_segs.len()
            );
            if let Some(txt) = dialogue_segs.first() {
                assert!(
                    txt.chars().count() <= 512,
                    "turn {t}: coalesced Dialogue segment exceeded 512 chars ({})",
                    txt.chars().count()
                );
            }
        }
    }

    assert!(
        packer.rollover_count() >= 10,
        "expected >= 10 rollovers across 75 turns, got {}",
        packer.rollover_count()
    );
    assert!(
        !packer
            .current_snapshot()
            .warm_str()
            .contains("TEMP_CACHE_REDIS"),
        "retracted fact #701 must stay purged across multi-epoch coalesced merges"
    );
}

#[test]
fn devin_r3_6_merged_duplicate_fact_fragments_retain_narrower_intersected_validity_window() {
    use babelea::repack::prefix_epoch_packer::{WarmDagSegment, WarmFactFragment};

    let naive = NaiveTokenizer;
    let frozen = sample_frozen_entries();

    // Test both `valid_to = Some(0)` (expires on rollover 0->1) AND `valid_to = Some(1)` (survives
    // rollover 0->1 with `Some(1)` intact, then expires on rollover 1->2 without being overwritten
    // by the duplicate open-ended `0..None` fragment!).
    for narrower_valid_to in [0u64, 1u64] {
        // First node carries `#10` with open-ended `0..None`; second node carries the SAME `#10`
        // with narrower `0..Some(narrower_valid_to)` (and padding text so 2 nodes exceed tight budget).
        let open_node = WarmDagNode::new(
            601,
            0,
            0,
            0,
            "cache",
            "#s10:CACHE_LEASE_FACT10_OPEN_DUP_FRAGMENT",
        )
        .with_windowed_fact_fragments(vec![WarmFactFragment::new(
            10,
            "cache::lease",
            2,
            TrustTier::L2Verified,
            "#s10:CACHE_LEASE_FACT10_OPEN_DUP_FRAGMENT",
        )
        .with_epoch_window(0, None)]);
        let narrow_node = WarmDagNode::new(
            602,
            0,
            0,
            0,
            "cache",
            "#s10:CACHE_LEASE_FACT10_BOUNDED; #s11:CACHE_SIBLING_PADDING_FRAGMENT_KEEP_ALIVE",
        )
        .with_windowed_fact_fragments(vec![
            WarmFactFragment::new(
                10,
                "cache::lease",
                2,
                TrustTier::L2Verified,
                "#s10:CACHE_LEASE_FACT10_BOUNDED",
            )
            .with_epoch_window(0, Some(narrower_valid_to)),
            WarmFactFragment::new(
                11,
                "cache::region",
                1,
                TrustTier::L2Verified,
                "#s11:CACHE_SIBLING_PADDING_FRAGMENT_KEEP_ALIVE",
            )
            .with_epoch_window(0, None),
        ]);

        let probe = PrefixStableEpochPacker::try_new_with_tokenizer(
            EpochPackerConfig::new(140, 200, 90),
            &frozen,
            &[open_node.clone(), narrow_node.clone()],
            &[],
            &naive,
        )
        .unwrap();
        assert_eq!(probe.active_warm_dag_nodes().len(), 2);
        let tight_warm_budget = probe.current_snapshot().tokens.warm_tokens - 1;

        let cfg = EpochPackerConfig::new(80, 120, tight_warm_budget);
        let mut packer = PrefixStableEpochPacker::try_new_with_tokenizer(
            cfg,
            &frozen,
            &[open_node, narrow_node],
            &[],
            &naive,
        )
        .unwrap();

        assert_eq!(
            packer.active_warm_dag_nodes().len(),
            1,
            "tight warm_budget must merge duplicate-FactId nodes at epoch 0"
        );
        let merged_e0 = &packer.active_warm_dag_nodes()[0];
        let frag10_e0 = merged_e0
            .segments
            .iter()
            .find_map(|s| match s {
                WarmDagSegment::Fact(f) if f.fact_id == 10 => Some(f),
                _ => None,
            })
            .expect("merged node at epoch 0 must contain segment for #10");
        assert_eq!(
            frag10_e0.valid_to_epoch,
            Some(narrower_valid_to),
            "deduplicated WarmFactFragment must synchronize narrower intersected valid_to_epoch"
        );

        // Roll over 0 -> 1 (with empty prompt_delta turns so no extra dialogue node crowds tight budget).
        let mut ep1_snap = None;
        for _ in 1..=180u64 {
            let snap = packer
                .advance_turn_with_tokenizer(TurnDeltaInput::new("user", ""), &naive)
                .unwrap();
            if snap.rollover_occurred {
                ep1_snap = Some(snap);
                break;
            }
        }
        let ep1 = ep1_snap.expect("rollover 0->1");
        assert_eq!(ep1.epoch, 1);

        if narrower_valid_to == 0 {
            assert!(
                !ep1.warm_str().contains("CACHE_LEASE_FACT10") && !ep1.warm_str().contains("#s10"),
                "duplicate fact #10 with intersected window 0..Some(0) must expire at epoch 1: {}",
                ep1.warm_str()
            );
            assert!(ep1
                .warm_str()
                .contains("CACHE_SIBLING_PADDING_FRAGMENT_KEEP_ALIVE"));
        } else {
            // For `0..Some(1)`, `#10` is still active at epoch 1 AND must retain `Some(1)` so it
            // expires on rollover 1 -> 2!
            assert!(ep1.warm_str().contains("#s10"));
            let meta10_e1 = packer.active_warm_dag_nodes()[0]
                .tracked_fact_meta
                .iter()
                .find(|m| m.fact_id == 10)
                .expect("meta for #10 at epoch 1");
            assert_eq!(
                meta10_e1.valid_to_epoch,
                Some(1),
                "narrower intersected window Some(1) must not be overwritten by None on rollover 0->1"
            );

            let mut ep2_snap = None;
            for _ in 31..=180u64 {
                let snap = packer
                    .advance_turn_with_tokenizer(TurnDeltaInput::new("assistant", ""), &naive)
                    .unwrap();
                if snap.rollover_occurred {
                    ep2_snap = Some(snap);
                    break;
                }
            }
            let ep2 = ep2_snap.expect("rollover 1->2");
            assert_eq!(ep2.epoch, 2);
            assert!(
                !ep2.warm_str().contains("CACHE_LEASE_FACT10") && !ep2.warm_str().contains("#s10"),
                "duplicate fact #10 with intersected window 0..Some(1) must expire at epoch 2: {}",
                ep2.warm_str()
            );
            assert!(ep2
                .warm_str()
                .contains("CACHE_SIBLING_PADDING_FRAGMENT_KEEP_ALIVE"));
        }
    }
}

#[test]
fn devin_r4_1_legacy_covered_facts_node_hydrates_slot_from_sibling_dag_and_tail_without_csr() {
    use babelea::repack::prefix_epoch_packer::TrackedFactMeta;

    let tok = O200kTokenizer::new();
    let frozen = sample_frozen_entries();
    let cfg = EpochPackerConfig::new(560, 700, 380);

    // 1. Empty CSR: one fragmented WarmDagNode carrying `#10 (db::host v1)` (tested both standalone
    //    and alongside sibling `#12 (db::port v1)`), and one legacy `with_covered_facts(vec![10])`
    //    WarmDagNode, tested in BOTH input orders (`[frag, legacy]` and `[legacy, frag]`).
    for (legacy_first, include_sibling_frag) in [(false, false), (true, false), (true, true)] {
        let mut frags = vec![(
            10,
            "db::host".to_string(),
            1,
            TrustTier::L2Verified,
            "#s10:FRAG_DB_HOST_V1_STALE".to_string(),
        )];
        let frag_summary = if include_sibling_frag {
            frags.push((
                12,
                "db::port".to_string(),
                1,
                TrustTier::L2Verified,
                "#s12:FRAG_DB_PORT_5432_ACTIVE".to_string(),
            ));
            "#s10:FRAG_DB_HOST_V1_STALE; #s12:FRAG_DB_PORT_5432_ACTIVE"
        } else {
            "#s10:FRAG_DB_HOST_V1_STALE"
        };

        let frag_node =
            WarmDagNode::new(801, 0, 0, 0, "db", frag_summary).with_fact_fragments(frags);
        let legacy_node = WarmDagNode::new(
            802,
            0,
            0,
            0,
            "legacy_db",
            "LEGACY_COVERED_ONLY_DB_HOST_V1_STALE_PROSE",
        )
        .with_covered_facts(vec![10]);

        let seed_dag = if legacy_first {
            vec![legacy_node, frag_node]
        } else {
            vec![frag_node, legacy_node]
        };

        let mut packer =
            PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &frozen, &seed_dag, &[], &tok)
                .unwrap();

        let w0 = packer.current_snapshot().warm_str().to_string();
        assert!(w0.contains("FRAG_DB_HOST_V1_STALE"));
        assert!(w0.contains("LEGACY_COVERED_ONLY_DB_HOST_V1_STALE_PROSE"));

        let hydrated_legacy = packer
            .active_warm_dag_nodes()
            .iter()
            .find(|n| n.node_id == 802)
            .expect("legacy node #802 active at epoch 0");
        assert!(
            hydrated_legacy
                .tracked_fact_meta
                .iter()
                .any(|m| m.fact_id == 10 && m.slot_key == "db::host" && m.version_serial == 1),
            "legacy covered-facts node must hydrate slot metadata from sibling DAG node (legacy_first={legacy_first})"
        );

        // Ingest `#11 (db::host v2)` without explicit retraction/supersession and roll over!
        packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new("user", "Promote db::host to v2 replica endpoint.").with_item(
                    TailFactItem::new(11, "DB_HOST_V2_AUTHORITATIVE")
                        .with_slot("db::host", 2)
                        .with_topic("db"),
                ),
                &tok,
            )
            .unwrap();

        let mut ep1_snap = None;
        for t in 2..=180u64 {
            let snap = packer
                .advance_turn_with_tokenizer(
                    TurnDeltaInput::new(
                        "assistant",
                        format!("Padding turn {t} advancing toward rollover on r4_1 check."),
                    ),
                    &tok,
                )
                .unwrap();
            if snap.rollover_occurred {
                ep1_snap = Some(snap);
                break;
            }
        }
        let ep1 = ep1_snap.expect("must roll over to epoch 1");
        assert_eq!(ep1.epoch, 1);
        assert!(
            !ep1.warm_str().contains("FRAG_DB_HOST_V1_STALE") && !ep1.warm_str().contains("#s10"),
            "superseded #10 fragment must be dropped at epoch 1: {}",
            ep1.warm_str()
        );
        assert!(
            !ep1.warm_str()
                .contains("LEGACY_COVERED_ONLY_DB_HOST_V1_STALE_PROSE"),
            "legacy with_covered_facts(&[10]) node must also be dropped when db::host advances to v2 (legacy_first={legacy_first}, sibling={include_sibling_frag}): {}",
            ep1.warm_str()
        );
        assert!(
            ep1.warm_str().contains("DB_HOST_V2_AUTHORITATIVE"),
            "winning db::host v2 (#11) must remain in EpochWarm: {}",
            ep1.warm_str()
        );
        if include_sibling_frag {
            assert!(ep1.warm_str().contains("FRAG_DB_PORT_5432_ACTIVE"));
        }
    }

    // 2. Tail-sourced hydration: empty CSR and ONLY `with_covered_facts(vec![10])` seeded at epoch 0;
    //    tail turns supply `#10 (db::host v1)` followed by `#11 (db::host v2)` before rollover.
    {
        let solo_legacy =
            WarmDagNode::new(803, 0, 0, 0, "legacy_db", "SOLO_LEGACY_DB_HOST_V1_PROSE")
                .with_covered_facts(vec![10]);
        let mut packer = PrefixStableEpochPacker::try_new_with_tokenizer(
            cfg,
            &frozen,
            &[solo_legacy],
            &[],
            &tok,
        )
        .unwrap();

        packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new("user", "Restate #10 v1 and upgrade to #11 v2.")
                    .with_item(
                        TailFactItem::new(10, "TAIL_DB_HOST_V1")
                            .with_slot("db::host", 1)
                            .with_topic("db"),
                    )
                    .with_item(
                        TailFactItem::new(11, "TAIL_DB_HOST_V2_WINNER")
                            .with_slot("db::host", 2)
                            .with_topic("db"),
                    ),
                &tok,
            )
            .unwrap();

        let mut rolled = None;
        for t in 2..=180u64 {
            let snap = packer
                .advance_turn_with_tokenizer(
                    TurnDeltaInput::new(
                        "assistant",
                        format!("Padding turn {t} triggering rollover for solo legacy hydration."),
                    ),
                    &tok,
                )
                .unwrap();
            if snap.rollover_occurred {
                rolled = Some(snap);
                break;
            }
        }
        let ep1 = rolled.expect("rollover 0->1");
        assert!(!ep1.warm_str().contains("SOLO_LEGACY_DB_HOST_V1_PROSE"));
        assert!(!ep1.warm_str().contains("TAIL_DB_HOST_V1"));
        assert!(ep1.warm_str().contains("TAIL_DB_HOST_V2_WINNER"));
    }

    // 3. Explicit `tracked_fact_meta` already present on a legacy node MUST NOT be overwritten by
    //    another node's metadata.
    {
        let sibling_frag = WarmDagNode::new(804, 0, 0, 0, "db", "#s10:FRAG_DB_HOST_V1")
            .with_fact_fragments(vec![(
                10,
                "db::host".to_string(),
                1,
                TrustTier::L2Verified,
                "#s10:FRAG_DB_HOST_V1".to_string(),
            )]);
        let explicit_legacy =
            WarmDagNode::new(805, 0, 0, 0, "pinned", "EXPLICIT_DEDICATED_SLOT_SUMMARY")
                .with_covered_facts(vec![10])
                .with_tracked_fact_meta(vec![TrackedFactMeta::new(
                    10,
                    "pinned::custom_slot",
                    1,
                    TrustTier::L2Verified,
                    0,
                    None,
                )]);

        let mut packer = PrefixStableEpochPacker::try_new_with_tokenizer(
            cfg,
            &frozen,
            &[sibling_frag, explicit_legacy],
            &[],
            &tok,
        )
        .unwrap();

        let pinned_e0 = packer
            .active_warm_dag_nodes()
            .iter()
            .find(|n| n.node_id == 805)
            .expect("explicit legacy node #805");
        assert_eq!(
            pinned_e0.tracked_fact_meta[0].slot_key,
            "pinned::custom_slot"
        );

        packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new("user", "Update db::host to v2.").with_item(
                    TailFactItem::new(11, "DB_HOST_V2_NEW")
                        .with_slot("db::host", 2)
                        .with_topic("db"),
                ),
                &tok,
            )
            .unwrap();
        let mut rolled = None;
        for t in 2..=180u64 {
            let snap = packer
                .advance_turn_with_tokenizer(
                    TurnDeltaInput::new(
                        "assistant",
                        format!(
                            "Padding turn {t} for explicit tracked_fact_meta non-overwrite check."
                        ),
                    ),
                    &tok,
                )
                .unwrap();
            if snap.rollover_occurred {
                rolled = Some(snap);
                break;
            }
        }
        let ep1 = rolled.expect("rollover 0->1");
        assert!(!ep1.warm_str().contains("FRAG_DB_HOST_V1"));
        assert!(
            ep1.warm_str().contains("EXPLICIT_DEDICATED_SLOT_SUMMARY"),
            "explicit tracked_fact_meta on node #805 must not be overwritten by sibling db::host metadata: {}",
            ep1.warm_str()
        );
    }
}

#[test]
fn devin_r5_1_cross_slot_version_serial_never_contaminates_csr_or_covered_fact_hydration() {
    use babelea::repack::prefix_epoch_packer::TrackedFactMeta;

    let tok = O200kTokenizer::new();
    let frozen = sample_frozen_entries();
    let cfg = EpochPackerConfig::new(620, 760, 420);

    // Test across:
    //  - CSR present (`#10 / db::host v1` in CSR) vs CSR empty (`#10 / db::host v1` in a DAG node)
    //  - `#10 / pinned::custom_slot v100` on a fragmented DAG node vs a `with_tracked_fact_meta` node
    for (use_csr_for_db_host, custom_is_fragmented) in [(true, true), (true, false), (false, true)]
    {
        let mut seed_dag: Vec<WarmDagNode> = Vec::new();
        let seed_csr: Vec<WarmCsrFact> = if use_csr_for_db_host {
            vec![WarmCsrFact::new(10, "db::host", "CSR_DB_HOST_V1_OLD").with_version(1)]
        } else {
            seed_dag.push(
                WarmDagNode::new(901, 0, 0, 0, "db", "#s10:DAG_DB_HOST_V1_OLD")
                    .with_fact_fragments(vec![(
                        10,
                        "db::host".to_string(),
                        1,
                        TrustTier::L2Verified,
                        "#s10:DAG_DB_HOST_V1_OLD".to_string(),
                    )]),
            );
            Vec::new()
        };

        let custom_node = if custom_is_fragmented {
            WarmDagNode::new(902, 0, 0, 0, "pinned", "#s10:PINNED_CUSTOM_SLOT_V100_KEEP")
                .with_fact_fragments(vec![(
                    10,
                    "pinned::custom_slot".to_string(),
                    100,
                    TrustTier::L2Verified,
                    "#s10:PINNED_CUSTOM_SLOT_V100_KEEP".to_string(),
                )])
        } else {
            WarmDagNode::new(902, 0, 0, 0, "pinned", "PINNED_CUSTOM_SLOT_V100_KEEP")
                .with_covered_facts(vec![10])
                .with_tracked_fact_meta(vec![TrackedFactMeta::new(
                    10,
                    "pinned::custom_slot",
                    100,
                    TrustTier::L2Verified,
                    0,
                    None,
                )])
        };
        let legacy_covered_only =
            WarmDagNode::new(903, 0, 0, 0, "legacy_cov", "LEGACY_COVERED_FACT10_PROSE")
                .with_covered_facts(vec![10]);

        seed_dag.push(custom_node);
        seed_dag.push(legacy_covered_only);

        let mut packer = PrefixStableEpochPacker::try_new_with_tokenizer(
            cfg, &frozen, &seed_dag, &seed_csr, &tok,
        )
        .unwrap();

        // At epoch 0, verify `db::host` on the hydrated `covered_fact_ids = [10]` node has `v = 1`
        // (NEVER contaminated with `v = 100` from `pinned::custom_slot`!).
        let leg_e0 = packer
            .active_warm_dag_nodes()
            .iter()
            .find(|n| n.node_id == 903)
            .expect("legacy covered-only node #903 active at epoch 0");
        let db_meta = leg_e0
            .tracked_fact_meta
            .iter()
            .find(|m| m.fact_id == 10 && m.slot_key == "db::host")
            .expect("hydrated db::host meta on node #903");
        assert_eq!(
            db_meta.version_serial, 1,
            "db::host version_serial must stay 1, never mixed with pinned::custom_slot v100"
        );

        // Add `#11 / db::host v2` and roll over to epoch 1!
        packer
            .advance_turn_with_tokenizer(
                TurnDeltaInput::new("user", "Upgrade db::host from v1 to v2.").with_item(
                    TailFactItem::new(11, "DB_HOST_V2_PROMOTED_WINNER")
                        .with_slot("db::host", 2)
                        .with_topic("db"),
                ),
                &tok,
            )
            .unwrap();

        let mut rolled = None;
        for t in 2..=180u64 {
            let snap = packer
                .advance_turn_with_tokenizer(
                    TurnDeltaInput::new(
                        "assistant",
                        format!("Padding turn {t} advancing session to rollover for r5_1."),
                    ),
                    &tok,
                )
                .unwrap();
            if snap.rollover_occurred {
                rolled = Some(snap);
                break;
            }
        }
        let ep1 = rolled.expect("must roll over to epoch 1");
        assert_eq!(ep1.epoch, 1);
        assert!(
            ep1.warm_str().contains("DB_HOST_V2_PROMOTED_WINNER"),
            "#11 / db::host v2 must win db::host and promote into EpochWarm (csr={use_csr_for_db_host}, frag_custom={custom_is_fragmented}): {}",
            ep1.warm_str()
        );
        assert!(
            !ep1.warm_str().contains("CSR_DB_HOST_V1_OLD")
                && !ep1.warm_str().contains("DAG_DB_HOST_V1_OLD")
                && !ep1.warm_str().contains("LEGACY_COVERED_FACT10_PROSE"),
            "superseded db::host v1 representations and undecomposable covered_fact_ids=[10] node must drop: {}",
            ep1.warm_str()
        );
        assert!(
            ep1.warm_str().contains("PINNED_CUSTOM_SLOT_V100_KEEP"),
            "custom-slot node (#10 / pinned::custom_slot v100) must remain active: {}",
            ep1.warm_str()
        );
    }
}

#[test]
fn devin_r5_2_disjoint_windows_across_separate_nodes_never_invert_or_prematurely_expire_active_summary(
) {
    use babelea::repack::prefix_epoch_packer::WarmFactFragment;

    let tok = O200kTokenizer::new();
    let frozen = sample_frozen_entries();
    let cfg = EpochPackerConfig::new(640, 780, 440);

    // Test both `0..Some(0)` (active at epoch 0) and `0..Some(1)` (active at epochs 0 and 1)
    // alongside a separate future-scheduled `2..None` node for the SAME FactId `#10` and a third
    // `with_covered_facts(vec![10])` legacy summary node, across all node orderings!
    for (active_valid_to, ordering) in [(0u64, 0u8), (0u64, 1u8), (0u64, 2u8), (1u64, 1u8)] {
        let node_a = WarmDagNode::new(911, 0, 0, 0, "sched", "#s10:ACTIVE_EARLY_WINDOW_FRAG_A")
            .with_windowed_fact_fragments(vec![WarmFactFragment::new(
                10,
                "sched::plan",
                1,
                TrustTier::L2Verified,
                "#s10:ACTIVE_EARLY_WINDOW_FRAG_A",
            )
            .with_epoch_window(0, Some(active_valid_to))]);
        let node_b = WarmDagNode::new(912, 0, 0, 0, "sched_fut", "#s10:FUTURE_EPOCH2_FRAG_B")
            .with_windowed_fact_fragments(vec![WarmFactFragment::new(
                10,
                "sched::plan",
                1,
                TrustTier::L2Verified,
                "#s10:FUTURE_EPOCH2_FRAG_B",
            )
            .with_epoch_window(2, None)]);
        let node_c = WarmDagNode::new(
            913,
            0,
            0,
            0,
            "legacy_sched",
            "COVERED_FACT10_EARLY_SUMMARY_NODE_C",
        )
        .with_covered_facts(vec![10]);

        let seed_dag = match ordering {
            0 => vec![node_a, node_b, node_c],
            1 => vec![node_b, node_a, node_c],
            _ => vec![node_c, node_b, node_a],
        };

        let mut packer =
            PrefixStableEpochPacker::try_new_with_tokenizer(cfg, &frozen, &seed_dag, &[], &tok)
                .unwrap();

        // Epoch 0: BOTH `node_a` and `node_c` MUST be active (never inverted to `2..Some(0/1)`!),
        // while `node_b` (`2..None`) stays deferred until epoch 2!
        let w0 = packer.current_snapshot().warm_str().to_string();
        assert!(
            w0.contains("ACTIVE_EARLY_WINDOW_FRAG_A"),
            "active early fragment node_a must render at epoch 0: {w0}"
        );
        assert!(
            w0.contains("COVERED_FACT10_EARLY_SUMMARY_NODE_C"),
            "covered_fact_ids=[10] node_c must NOT be prematurely expired by disjoint future node_b (valid_to={active_valid_to}, ord={ordering}): {w0}"
        );
        assert!(
            !w0.contains("FUTURE_EPOCH2_FRAG_B"),
            "future epoch-2 fragment node_b must remain hidden at epoch 0: {w0}"
        );

        // Roll over 0 -> 1.
        let mut ep1_snap = None;
        for t in 1..=180u64 {
            let snap = packer
                .advance_turn_with_tokenizer(
                    TurnDeltaInput::new(
                        "user",
                        format!("Epoch-0 turn {t} advancing toward epoch 1 rollover on r5_2."),
                    ),
                    &tok,
                )
                .unwrap();
            if snap.rollover_occurred {
                ep1_snap = Some(snap);
                break;
            }
        }
        let ep1 = ep1_snap.expect("rollover 0->1");
        assert_eq!(ep1.epoch, 1);
        assert!(!ep1.warm_str().contains("FUTURE_EPOCH2_FRAG_B"));

        if active_valid_to == 0 {
            assert!(!ep1.warm_str().contains("ACTIVE_EARLY_WINDOW_FRAG_A"));
            assert!(!ep1
                .warm_str()
                .contains("COVERED_FACT10_EARLY_SUMMARY_NODE_C"));
        } else {
            // For `0..Some(1)`, BOTH `node_a` and `node_c` must also survive rollover 0 -> 1!
            assert!(
                ep1.warm_str().contains("ACTIVE_EARLY_WINDOW_FRAG_A"),
                "0..Some(1) node_a must remain active at epoch 1: {}",
                ep1.warm_str()
            );
            assert!(
                ep1.warm_str()
                    .contains("COVERED_FACT10_EARLY_SUMMARY_NODE_C"),
                "0..Some(1) hydrated node_c must remain active at epoch 1: {}",
                ep1.warm_str()
            );
        }

        // Roll over 1 -> 2: early window (`0..Some(0)` or `0..Some(1)`) is now expired, while
        // `node_b` (`2..None`) activates cleanly at epoch 2!
        let mut ep2_snap = None;
        for t in 26..=180u64 {
            let snap = packer
                .advance_turn_with_tokenizer(
                    TurnDeltaInput::new(
                        "assistant",
                        format!("Epoch-1 turn {t} advancing toward epoch 2 rollover on r5_2."),
                    ),
                    &tok,
                )
                .unwrap();
            if snap.rollover_occurred {
                ep2_snap = Some(snap);
                break;
            }
        }
        let ep2 = ep2_snap.expect("rollover 1->2");
        assert_eq!(ep2.epoch, 2);
        assert!(!ep2.warm_str().contains("ACTIVE_EARLY_WINDOW_FRAG_A"));
        assert!(!ep2
            .warm_str()
            .contains("COVERED_FACT10_EARLY_SUMMARY_NODE_C"));
        assert!(
            ep2.warm_str().contains("FUTURE_EPOCH2_FRAG_B"),
            "future fragment node_b must activate at epoch 2: {}",
            ep2.warm_str()
        );
    }
}
