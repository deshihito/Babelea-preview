//! Integration & adversarial test suite for Phase 20 SW2 (#156):
//! Bi-Temporal Epoch CSR (`TAG_BITEMPORAL_EPOCH = 22`), Q16.16 fixed-point survival
//! inertia decay, and Babelea Sigma `unsat_engine` / `muc_trace` non-destructive
//! auto-invalidation.

use babelea::code::bitemporal_muc::{
    compute_inertia_mu_q16, compute_survival_omega_q16, decode_bitemporal_epoch_section,
    effective_half_life_q16, encode_bitemporal_epoch_section, epoch_var_key,
    evaluate_decayed_omega_q16, pow2_neg_q16, ActiveEpochFilter, BiTemporalCodecError,
    BiTemporalEpochTable, BiTemporalError, BiTemporalWindow, DecayConfig, EpochFactInput,
    InvalidationReceipt, OperationalCues, ScheduledActivationSkip, ScheduledSkipReason,
    SurvivalSignals, TrustTier, VictimSelectionPolicy, BITEMPORAL_MAGIC, BITEMPORAL_WIRE_VERSION,
    BITEMPORAL_WIRE_VERSION_V1, EPOCH_ACTIVE, MAX_COMPONENT_CONSTRAINTS, NO_FACT_SENTINEL, Q16_ONE,
    TAG_BITEMPORAL_EPOCH,
};
use babelea::code::constraint_atoms::{ConstraintOp, TypedConstraintAtom, UnitDimension};
use babelea::code::unsat_engine::DifferenceConstraint;
use babelea::ingest::media_deflate::crc32;

fn resign_crc32(buf: &mut [u8]) {
    let payload_end = buf.len() - 4;
    let c = crc32(&buf[..payload_end]);
    buf[payload_end..].copy_from_slice(&c.to_le_bytes());
}

#[test]
fn multi_epoch_spec_mutation_numeric_update_and_refactor_timetravel() {
    let mut table = BiTemporalEpochTable::new();

    let subj_rpc = 0x1111_2222;
    let prop_timeout = 1u16;
    let prop_batch_limit = 2u16;

    let subj_symbol = 0x3333_4444;
    let prop_signature_hash = 10u16;
    let prop_async_enabled = 11u16;

    let subj_bystander = 0x7777_8888;
    let prop_port = 99u16;

    // Epoch 1: Initial architecture spec + bystander fact
    let e1_outcomes = table
        .ingest_epoch_batch(
            1,
            &[
                EpochFactInput::new(100)
                    .with_trust_tier(TrustTier::L2)
                    .with_cues(OperationalCues::CONSTRAINT)
                    .with_numeric_eq(subj_rpc, prop_timeout, UnitDimension::DurationSec, 30.0),
                EpochFactInput::new(101)
                    .with_trust_tier(TrustTier::L2)
                    .with_cues(OperationalCues::CONSTRAINT)
                    .with_numeric_range(
                        subj_rpc,
                        prop_batch_limit,
                        ConstraintOp::Le,
                        UnitDimension::Dimensionless,
                        f32::NEG_INFINITY,
                        64.0,
                    ),
                EpochFactInput::new(102)
                    .with_trust_tier(TrustTier::L1)
                    .with_key_value(subj_symbol, prop_signature_hash, 0xAAAA_0001),
                EpochFactInput::new(103)
                    .with_trust_tier(TrustTier::L1)
                    .with_cues(OperationalCues::PREFERENCE)
                    .with_polarity(subj_symbol, prop_async_enabled, false),
                EpochFactInput::new(104)
                    .with_trust_tier(TrustTier::L3)
                    .with_cues(OperationalCues::CONSTRAINT)
                    .with_numeric_eq(
                        subj_bystander,
                        prop_port,
                        UnitDimension::Dimensionless,
                        8080.0,
                    ),
            ],
        )
        .unwrap();
    assert!(e1_outcomes.iter().all(|o| o.receipts.is_empty()));
    assert!(table.verify_active_satisfiability_at(1).is_sat());

    // Epoch 3: Compatible refinement (`batch_limit >= 16`, compatible with `<= 64`)
    // and identical KV corroboration (`0xAAAA_0001`) -> zero invalidations!
    let e3_outcomes = table
        .ingest_epoch_batch(
            3,
            &[
                EpochFactInput::new(200)
                    .with_trust_tier(TrustTier::L2)
                    .with_cues(OperationalCues::CONSTRAINT)
                    .with_numeric_range(
                        subj_rpc,
                        prop_batch_limit,
                        ConstraintOp::Ge,
                        UnitDimension::Dimensionless,
                        16.0,
                        f32::INFINITY,
                    ),
                EpochFactInput::new(201)
                    .with_trust_tier(TrustTier::L2)
                    .with_key_value(subj_symbol, prop_signature_hash, 0xAAAA_0001),
            ],
        )
        .unwrap();
    assert!(e3_outcomes.iter().all(|o| o.receipts.is_empty()));
    assert_eq!(
        table.active_dense_ids_at(3),
        vec![100, 101, 102, 103, 104, 200, 201]
    );

    // Epoch 5: Numeric spec update (`timeout == 12s` supersedes #100; `batch_limit == 128`
    // supersedes #101 `<= 64` while keeping #200 `>= 16`!)
    let out_timeout = table
        .ingest_fact(
            5,
            EpochFactInput::new(300)
                .with_trust_tier(TrustTier::L2)
                .with_cues(OperationalCues::CONSTRAINT | OperationalCues::STATE_OVERRIDE)
                .with_numeric_eq(subj_rpc, prop_timeout, UnitDimension::DurationSec, 12.0),
        )
        .unwrap();
    assert_eq!(
        out_timeout.receipts,
        vec![InvalidationReceipt {
            victim_id: 100,
            killer_id: 300,
            epoch: 5,
            muc_fact_ids: vec![100, 300],
        }]
    );

    let out_batch = table
        .ingest_fact(
            5,
            EpochFactInput::new(301)
                .with_trust_tier(TrustTier::L2)
                .with_cues(OperationalCues::CONSTRAINT | OperationalCues::STATE_OVERRIDE)
                .with_numeric_eq(
                    subj_rpc,
                    prop_batch_limit,
                    UnitDimension::Dimensionless,
                    128.0,
                ),
        )
        .unwrap();
    assert_eq!(
        out_batch.receipts,
        vec![InvalidationReceipt {
            victim_id: 101,
            killer_id: 301,
            epoch: 5,
            muc_fact_ids: vec![101, 301],
        }]
    );

    // Epoch 8: Code refactor changes signature hash (differing ONLY in upper 16 bits:
    // `0xBBBB_0001` vs `0xAAAA_0001`, superseding BOTH #102 and #201!) and flips polarity
    // (`async_enabled == true`, superseding #103).
    let out_sig = table
        .ingest_fact(
            8,
            EpochFactInput::new(400)
                .with_trust_tier(TrustTier::L2)
                .with_cues(OperationalCues::CORRECTION)
                .with_key_value(subj_symbol, prop_signature_hash, 0xBBBB_0001),
        )
        .unwrap();
    assert_eq!(out_sig.receipts.len(), 2);
    assert_eq!(out_sig.receipts[0].victim_id, 102);
    assert_eq!(out_sig.receipts[0].killer_id, 400);
    assert_eq!(out_sig.receipts[1].victim_id, 201);
    assert_eq!(out_sig.receipts[1].killer_id, 400);

    let out_pol = table
        .ingest_fact(
            8,
            EpochFactInput::new(401)
                .with_trust_tier(TrustTier::L2)
                .with_cues(OperationalCues::STATE_OVERRIDE)
                .with_polarity(subj_symbol, prop_async_enabled, true),
        )
        .unwrap();
    assert_eq!(
        out_pol.receipts,
        vec![InvalidationReceipt {
            victim_id: 103,
            killer_id: 401,
            epoch: 8,
            muc_fact_ids: vec![103, 401],
        }]
    );

    // Epoch 11: Second timeout update (`timeout == 5s`, superseding #300 -> chain 100 -> 300 -> 500)
    let out_timeout2 = table
        .ingest_fact(
            11,
            EpochFactInput::new(500)
                .with_trust_tier(TrustTier::L3)
                .with_cues(OperationalCues::CONSTRAINT | OperationalCues::STATE_OVERRIDE)
                .with_numeric_eq(subj_rpc, prop_timeout, UnitDimension::DurationSec, 5.0),
        )
        .unwrap();
    assert_eq!(out_timeout2.receipts[0].victim_id, 300);
    assert_eq!(table.supersession_chain(100), vec![100, 300, 500]);

    // Zero physical deletions: all 12 historical + current facts remain stored!
    assert_eq!(table.len(), 12);
    assert_eq!(table.row(104).unwrap().invalid_at, EPOCH_ACTIVE);

    // Audit exact time-travel snapshots across both Table and CSR representations!
    let csr = table.build_csr();
    assert_eq!(csr.facts_activated_at_epoch(1), &[100, 101, 102, 103, 104]);
    assert_eq!(csr.facts_invalidated_at_epoch(5), &[100, 101]);
    assert_eq!(csr.facts_invalidated_at_epoch(8), &[102, 103, 201]);
    assert_eq!(csr.facts_invalidated_at_epoch(11), &[300]);

    let expected_snapshots: &[(u32, &[u32])] = &[
        (0, &[]),
        (1, &[100, 101, 102, 103, 104]),
        (2, &[100, 101, 102, 103, 104]),
        (3, &[100, 101, 102, 103, 104, 200, 201]),
        (4, &[100, 101, 102, 103, 104, 200, 201]),
        (5, &[102, 103, 104, 200, 201, 300, 301]),
        (7, &[102, 103, 104, 200, 201, 300, 301]),
        (8, &[104, 200, 300, 301, 400, 401]),
        (10, &[104, 200, 300, 301, 400, 401]),
        (11, &[104, 200, 301, 400, 401, 500]),
        (50, &[104, 200, 301, 400, 401, 500]),
    ];

    for &(epoch, expected) in expected_snapshots {
        assert_eq!(
            table.active_dense_ids_at(epoch),
            expected,
            "table snapshot mismatch at epoch {epoch}"
        );
        assert_eq!(
            csr.active_dense_ids_at(epoch),
            expected,
            "CSR snapshot mismatch at epoch {epoch}"
        );
        assert!(
            table.verify_active_satisfiability_at(epoch).is_sat(),
            "active facts at epoch {epoch} must be formally SAT"
        );
    }

    // 2D bi-temporal audit: at valid_epoch=6, if we only knew history up to ingested_epoch=4,
    // fact #100 was not yet known to be invalidated (invalidated at e=5), whereas by
    // observed_ingested_epoch=5 it is known invalidated!
    assert!(table.is_bitemporally_visible_at(100, 4, 4));
    assert!(table.is_bitemporally_visible_at(100, 6, 4));
    assert!(!table.is_bitemporally_visible_at(100, 6, 5));
    assert!(table.is_bitemporally_visible_at(100, 4, 11));
}

#[test]
fn sigma_difference_constraint_3way_muc_preserves_innocent_premises() {
    let v_a = epoch_var_key(0x1001, 1);
    let v_b = epoch_var_key(0x1002, 1);
    let v_c = epoch_var_key(0x1003, 1);
    let v_d = epoch_var_key(0x1004, 1);

    // Policy 1: OlderEpochFirst (default)
    let mut table = BiTemporalEpochTable::new();
    // Epoch 1: x_A - x_B <= -10 (dense_id = 11, L3) and innocent connected edge x_D - x_A <= 5 (dense_id = 12)
    table
        .ingest_fact(
            1,
            EpochFactInput::new(11)
                .with_trust_tier(TrustTier::L3)
                .with_diff(DifferenceConstraint::unbounded(11, v_a, v_b, -10.0)),
        )
        .unwrap();
    table
        .ingest_fact(
            1,
            EpochFactInput::new(12)
                .with_trust_tier(TrustTier::L0)
                .with_diff(DifferenceConstraint::unbounded(12, v_d, v_a, 5.0)),
        )
        .unwrap();
    // Epoch 2: x_B - x_C <= -10 (dense_id = 22, L0)
    table
        .ingest_fact(
            2,
            EpochFactInput::new(22)
                .with_trust_tier(TrustTier::L0)
                .with_diff(DifferenceConstraint::unbounded(22, v_b, v_c, -10.0)),
        )
        .unwrap();

    // Epoch 4: x_C - x_A <= 15 (dense_id = 33, L2) -> completes negative cycle (-10 - 10 + 15 = -5 < 0)!
    // True 1-minimal MUC is [11, 22, 33] (12 is connected to v_A, yet NOT part of the negative cycle!).
    let outcome = table
        .ingest_fact(
            4,
            EpochFactInput::new(33)
                .with_trust_tier(TrustTier::L2)
                .with_diff(DifferenceConstraint::unbounded(33, v_c, v_a, 15.0)),
        )
        .unwrap();

    // Exactly ONE victim (#11, oldest epoch=1) is invalidated to break the 3-edge MUC!
    assert_eq!(outcome.receipts.len(), 1);
    assert_eq!(
        outcome.receipts[0],
        InvalidationReceipt {
            victim_id: 11,
            killer_id: 33,
            epoch: 4,
            muc_fact_ids: vec![11, 22, 33],
        }
    );
    assert_eq!(
        outcome.receipts[0].format_muc_trace(),
        "[UNSAT #s11 vs #s22 vs #s33]"
    );
    assert_eq!(table.active_dense_ids_at(4), vec![12, 22, 33]);
    assert!(table.verify_active_satisfiability_at(4).is_sat());

    // Policy 2: LowerTrustFirst -> picks #22 (TrustTier::L0 at epoch 2) instead of #11 (TrustTier::L3 at epoch 1)!
    let mut trust_table = BiTemporalEpochTable::with_config(
        DecayConfig::default(),
        VictimSelectionPolicy::LowerTrustFirst,
    )
    .unwrap();
    trust_table
        .ingest_fact(
            1,
            EpochFactInput::new(11)
                .with_trust_tier(TrustTier::L3)
                .with_diff(DifferenceConstraint::unbounded(11, v_a, v_b, -10.0)),
        )
        .unwrap();
    trust_table
        .ingest_fact(
            2,
            EpochFactInput::new(22)
                .with_trust_tier(TrustTier::L0)
                .with_diff(DifferenceConstraint::unbounded(22, v_b, v_c, -10.0)),
        )
        .unwrap();
    let trust_out = trust_table
        .ingest_fact(
            4,
            EpochFactInput::new(33)
                .with_trust_tier(TrustTier::L2)
                .with_diff(DifferenceConstraint::unbounded(33, v_c, v_a, 15.0)),
        )
        .unwrap();
    assert_eq!(trust_out.receipts.len(), 1);
    assert_eq!(trust_out.receipts[0].victim_id, 22);
    assert_eq!(trust_out.receipts[0].killer_id, 33);
    assert_eq!(trust_table.active_dense_ids_at(4), vec![11, 33]);
    assert!(trust_table.verify_active_satisfiability_at(4).is_sat());

    // Policy 3: StrictBiba -> incoming L0 assertion attempting to contradict active L3 invariant is rejected!
    let mut biba_table = BiTemporalEpochTable::with_config(
        DecayConfig::default(),
        VictimSelectionPolicy::StrictBiba,
    )
    .unwrap();
    biba_table
        .ingest_fact(
            1,
            EpochFactInput::new(1)
                .with_trust_tier(TrustTier::L3)
                .with_polarity(0x9999, 1, true),
        )
        .unwrap();
    let biba_out = biba_table
        .ingest_fact(
            2,
            EpochFactInput::new(2)
                .with_trust_tier(TrustTier::L0)
                .with_polarity(0x9999, 1, false),
        )
        .unwrap();
    assert_eq!(biba_out.receipts.len(), 1);
    assert_eq!(biba_out.receipts[0].victim_id, 2);
    assert_eq!(biba_out.receipts[0].killer_id, 1);
    assert_eq!(biba_table.active_dense_ids_at(2), vec![1]);
}

#[test]
fn tie_breaking_self_unsat_and_large_neighborhood_beyond_256_atoms() {
    let mut table = BiTemporalEpochTable::new();

    // Populate 300 independent active facts (> MAX_NEIGHBORHOOD_ATOMS = 256) so neighborhood
    // pruning and component-wise SAT verification are exercised above the 256-atom micro-solver window.
    for i in 0..300u32 {
        table
            .ingest_fact(
                1,
                EpochFactInput::new(1_000 + i).with_numeric_eq(
                    0x20000 + i,
                    1,
                    UnitDimension::Dimensionless,
                    i as f32,
                ),
            )
            .unwrap();
    }
    assert_eq!(table.len(), 300);
    assert!(table.verify_active_satisfiability_at(1).is_sat());

    // Add two same-epoch, same-trust facts forming a 3-way point squeeze when combined with a 3rd fact:
    // #50 (`x <= 10`, epoch 2, L1) and #40 (`x >= 10`, epoch 2, L1) -> SAT (`x == 10`).
    let squeeze_subj = 0xDEAD_BEEF;
    table
        .ingest_fact(
            2,
            EpochFactInput::new(50)
                .with_trust_tier(TrustTier::L1)
                .with_numeric_range(
                    squeeze_subj,
                    1,
                    ConstraintOp::Le,
                    UnitDimension::Dimensionless,
                    f32::NEG_INFINITY,
                    10.0,
                ),
        )
        .unwrap();
    table
        .ingest_fact(
            2,
            EpochFactInput::new(40)
                .with_trust_tier(TrustTier::L1)
                .with_numeric_range(
                    squeeze_subj,
                    1,
                    ConstraintOp::Ge,
                    UnitDimension::Dimensionless,
                    10.0,
                    f32::INFINITY,
                ),
        )
        .unwrap();
    assert!(table.verify_active_satisfiability_at(2).is_sat());

    // Epoch 3: #60 asserts `x != 10` -> 3-atom MUC [40, 50, 60]. Both 40 and 50 share epoch=2 and L1,
    // so lowest dense_id (#40) MUST be picked deterministically!
    let squeeze_out = table
        .ingest_fact(
            3,
            EpochFactInput::new(60)
                .with_trust_tier(TrustTier::L1)
                .with_numeric_range(
                    squeeze_subj,
                    1,
                    ConstraintOp::Ne,
                    UnitDimension::Dimensionless,
                    10.0,
                    10.0,
                ),
        )
        .unwrap();
    assert_eq!(squeeze_out.receipts.len(), 1);
    assert_eq!(squeeze_out.receipts[0].muc_fact_ids, vec![40, 50, 60]);
    assert_eq!(squeeze_out.receipts[0].victim_id, 40);
    assert!(table.is_active_at(50, 3));
    assert!(!table.is_active_at(40, 3));
    assert!(table.verify_active_satisfiability_at(3).is_sat());

    // Self-contradictory incoming fact (`x >= 20` and `x <= 5` on the same dense_id #77)
    // is auto-invalidated immediately (`[3, 3)`) without poisoning active facts!
    let self_unsat = table
        .ingest_fact(
            3,
            EpochFactInput::new(77)
                .with_numeric_range(
                    squeeze_subj,
                    2,
                    ConstraintOp::Ge,
                    UnitDimension::Dimensionless,
                    20.0,
                    f32::INFINITY,
                )
                .with_numeric_range(
                    squeeze_subj,
                    2,
                    ConstraintOp::Le,
                    UnitDimension::Dimensionless,
                    f32::NEG_INFINITY,
                    5.0,
                ),
        )
        .unwrap();
    assert_eq!(self_unsat.receipts.len(), 1);
    assert_eq!(self_unsat.receipts[0].victim_id, 77);
    assert_eq!(self_unsat.receipts[0].muc_fact_ids, vec![77]);
    assert!(!table.is_active_at(77, 3));
    assert!(table.verify_active_satisfiability_at(3).is_sat());
}

#[test]
fn q16_fixed_point_survival_ordering_boundedness_and_bit_exact_golden_vectors() {
    let cfg = DecayConfig::default(); // base_half_life_epochs = 16, eta_q16 = 32_768

    let sig_cold =
        SurvivalSignals::from_token_counts(2, 20, OperationalCues::NONE, TrustTier::ColdArchive);
    let sig_l0 =
        SurvivalSignals::from_token_counts(6, 20, OperationalCues::PREFERENCE, TrustTier::L0);
    let sig_l2 = SurvivalSignals::from_token_counts(
        14,
        20,
        OperationalCues::CONSTRAINT | OperationalCues::CORRECTION,
        TrustTier::L2,
    );
    let sig_l3 = SurvivalSignals::from_token_counts(
        20,
        20,
        OperationalCues::CONSTRAINT | OperationalCues::STATE_OVERRIDE,
        TrustTier::L3,
    );

    let o_cold = compute_survival_omega_q16(&sig_cold);
    let o_l0 = compute_survival_omega_q16(&sig_l0);
    let o_l2 = compute_survival_omega_q16(&sig_l2);
    let o_l3 = compute_survival_omega_q16(&sig_l3);

    // Strict static score ordering and [0, 65536] boundedness
    assert!(o_cold < o_l0 && o_l0 < o_l2 && o_l2 < o_l3);
    assert!(o_l3 <= Q16_ONE);

    // Inertia mu ordering: higher Omega -> lower decay rate mu -> longer half-life
    let mu_cold = compute_inertia_mu_q16(o_cold, cfg.eta_q16);
    let mu_l0 = compute_inertia_mu_q16(o_l0, cfg.eta_q16);
    let mu_l2 = compute_inertia_mu_q16(o_l2, cfg.eta_q16);
    let mu_l3 = compute_inertia_mu_q16(o_l3, cfg.eta_q16);
    assert!(mu_cold > mu_l0 && mu_l0 > mu_l2 && mu_l2 > mu_l3);
    assert!(mu_l3 > 0);

    // Half-life extension check (~1.5x-2.0x between high-scoring and low-scoring entries)
    let hl_cold = effective_half_life_q16(o_cold, cfg);
    let hl_l2 = effective_half_life_q16(o_l2, cfg);
    let hl_l3 = effective_half_life_q16(o_l3, cfg);
    let ratio_l2_vs_cold_q16 = (hl_l2 << 16) / hl_cold;
    let ratio_l3_vs_cold_q16 = (hl_l3 << 16) / hl_cold;
    assert!(
        (98_304..=131_072).contains(&ratio_l2_vs_cold_q16),
        "L2 vs ColdArchive half-life ratio should lie in [1.5x, 2.0x], got {ratio_l2_vs_cold_q16}/65536"
    );
    assert!(
        (98_304..=131_072).contains(&ratio_l3_vs_cold_q16),
        "L3 vs ColdArchive half-life ratio should lie in [1.5x, 2.0x], got {ratio_l3_vs_cold_q16}/65536"
    );

    // Cross-OS / WASM32 bit-exact golden regression vectors (pure integer arithmetic)
    assert_eq!(o_cold, 4_751);
    assert_eq!(o_l3, 65_536);
    assert_eq!(pow2_neg_q16(0), 65_536);
    assert_eq!(pow2_neg_q16(16_384), 55_109); // 2^(-0.25)
    assert_eq!(pow2_neg_q16(32_768), 46_341); // 2^(-0.50)
    assert_eq!(pow2_neg_q16(49_152), 38_968); // 2^(-0.75)
    assert_eq!(pow2_neg_q16(65_536), 32_768); // 2^(-1.00)
    assert_eq!(evaluate_decayed_omega_q16(65_536, 16, cfg), 46_341);
    assert_eq!(evaluate_decayed_omega_q16(65_536, 32, cfg), 32_768);

    // Table ranking & post-invalidation zeroing
    let mut table = BiTemporalEpochTable::new();
    table
        .ingest_fact(10, EpochFactInput::new(1).with_signals(sig_cold))
        .unwrap();
    table
        .ingest_fact(10, EpochFactInput::new(2).with_signals(sig_l3))
        .unwrap();

    let ranked = table.ranked_active_at(26);
    assert_eq!(ranked.len(), 2);
    assert_eq!(ranked[0].0, 2); // High-inertia fact ranks first
    assert_eq!(ranked[1].0, 1);
    assert_eq!(table.effective_survival_q16(2, 9), 0); // before valid_from=10 -> 0
    assert_eq!(table.effective_survival_q16(2, 5_000), 0); // decays cleanly to 0 (no immortality)
}

#[test]
fn corrupt_binary_wire_fail_closed_rejection_and_ledger_error_guards() {
    // 1. Ledger input validation guards
    assert_eq!(
        DecayConfig::try_new(0, 10_000),
        Err(BiTemporalError::InvalidDecayConfig {
            base_half_life_epochs: 0,
            eta_q16: 10_000
        })
    );
    assert_eq!(
        DecayConfig::try_new(16, Q16_ONE),
        Err(BiTemporalError::InvalidDecayConfig {
            base_half_life_epochs: 16,
            eta_q16: Q16_ONE
        })
    );
    assert!(matches!(
        BiTemporalWindow::closed(9, 4),
        Err(BiTemporalError::InvertedValidityWindow {
            valid_from: 9,
            invalid_at: 4
        })
    ));

    let mut table = BiTemporalEpochTable::new();
    table
        .ingest_fact(
            2,
            EpochFactInput::new(10)
                .with_trust_tier(TrustTier::L3)
                .with_cues(OperationalCues::CONSTRAINT | OperationalCues::STATE_OVERRIDE)
                .with_info_density_q16(Q16_ONE)
                .with_polarity(0xABCD, 1, true),
        )
        .unwrap();
    // Duplicate dense_id rejected
    assert_eq!(
        table.ingest_fact(2, EpochFactInput::new(10)),
        Err(BiTemporalError::DuplicateDenseId { dense_id: 10 })
    );
    // Non-monotonic epoch rejected
    assert_eq!(
        table.ingest_fact(1, EpochFactInput::new(11)),
        Err(BiTemporalError::NonMonotonicEpoch {
            latest_epoch: 2,
            attempted_epoch: 1
        })
    );
    // Reserved EPOCH_ACTIVE sentinel rejected
    assert_eq!(
        table.ingest_fact(EPOCH_ACTIVE, EpochFactInput::new(11)),
        Err(BiTemporalError::ReservedSentinelEpoch {
            epoch: EPOCH_ACTIVE
        })
    );

    // Trigger an MUC receipt at epoch 5 so the wire buffer contains rows + CSR receipts.
    table
        .ingest_fact(
            5,
            EpochFactInput::new(20)
                .with_trust_tier(TrustTier::L3)
                .with_polarity(0xABCD, 1, false),
        )
        .unwrap();

    let valid_wire = encode_bitemporal_epoch_section(&table);
    let roundtrip = decode_bitemporal_epoch_section(&valid_wire).unwrap();
    assert_eq!(roundtrip.rows(), table.rows());
    assert_eq!(roundtrip.receipts(), table.receipts());
    assert_eq!(roundtrip.row(10).unwrap().survival_omega_q16, Q16_ONE);

    // 2. Truncation at EVERY byte prefix 0..valid_wire.len() must fail closed without panicking
    for cut in 0..valid_wire.len() {
        assert!(
            decode_bitemporal_epoch_section(&valid_wire[..cut]).is_err(),
            "truncation at {cut} bytes unexpectedly succeeded"
        );
    }

    // 3. Single-byte bit-flip across EVERY byte position must fail closed without panicking
    for pos in 0..valid_wire.len() {
        let mut flipped = valid_wire.clone();
        flipped[pos] ^= 0x01;
        assert!(
            decode_bitemporal_epoch_section(&flipped).is_err(),
            "bit flip at byte {pos} unexpectedly succeeded"
        );
    }

    // 4. Bad magic, bad version, unknown flags, unexpected section tag
    let mut bad_magic = valid_wire.clone();
    bad_magic[0..4].copy_from_slice(b"NOPE");
    resign_crc32(&mut bad_magic);
    assert_eq!(
        decode_bitemporal_epoch_section(&bad_magic),
        Err(BiTemporalCodecError::BadMagic(*b"NOPE"))
    );

    let mut bad_ver = valid_wire.clone();
    bad_ver[4..6].copy_from_slice(&(BITEMPORAL_WIRE_VERSION + 1).to_le_bytes());
    resign_crc32(&mut bad_ver);
    assert_eq!(
        decode_bitemporal_epoch_section(&bad_ver),
        Err(BiTemporalCodecError::UnsupportedVersion(
            BITEMPORAL_WIRE_VERSION + 1
        ))
    );

    let mut bad_flags = valid_wire.clone();
    bad_flags[6..8].copy_from_slice(&1u16.to_le_bytes());
    resign_crc32(&mut bad_flags);
    assert_eq!(
        decode_bitemporal_epoch_section(&bad_flags),
        Err(BiTemporalCodecError::UnknownHeaderFlags(1))
    );

    let mut bad_tag = valid_wire.clone();
    bad_tag[8..12].copy_from_slice(&(TAG_BITEMPORAL_EPOCH + 1).to_le_bytes());
    resign_crc32(&mut bad_tag);
    assert_eq!(
        decode_bitemporal_epoch_section(&bad_tag),
        Err(BiTemporalCodecError::UnexpectedTag(
            TAG_BITEMPORAL_EPOCH + 1
        ))
    );

    // 5. Crafted CRC-valid semantic invariant violations:
    // 5a. valid_from > invalid_at on row 0 (offset 32: dense_id, +4 ingested, +8 valid_from, +12 invalid_at)
    let mut inverted = valid_wire.clone();
    inverted[32 + 8..32 + 12].copy_from_slice(&5u32.to_le_bytes()); // valid_from = 5
    inverted[32 + 12..32 + 16].copy_from_slice(&3u32.to_le_bytes()); // invalid_at = 3 (< 5!)
    resign_crc32(&mut inverted);
    assert_eq!(
        decode_bitemporal_epoch_section(&inverted),
        Err(BiTemporalCodecError::InvertedValidityWindow {
            dense_id: 10,
            valid_from: 5,
            invalid_at: 3,
        })
    );

    // 5b. survival_omega_q16 > 65536 (17-bit field set to 65537)
    let mut bad_omega = valid_wire.clone();
    bad_omega[32 + 20..32 + 24].copy_from_slice(&65_537u32.to_le_bytes());
    resign_crc32(&mut bad_omega);
    assert_eq!(
        decode_bitemporal_epoch_section(&bad_omega),
        Err(BiTemporalCodecError::OmegaOutOfRange {
            dense_id: 10,
            omega_q16: 65_537,
        })
    );

    // 5c. Active row (row 1 at offset 32 + 24 = 56) illegally carrying superseded_by != u32::MAX
    let mut active_with_sup = valid_wire.clone();
    active_with_sup[56 + 16..56 + 20].copy_from_slice(&99u32.to_le_bytes());
    resign_crc32(&mut active_with_sup);
    assert_eq!(
        decode_bitemporal_epoch_section(&active_with_sup),
        Err(BiTemporalCodecError::ActiveRowHasSuperseder {
            dense_id: 20,
            superseded_by: 99,
        })
    );

    // 5d. Duplicate dense_id across row 0 and row 1
    let mut dup_id = valid_wire.clone();
    dup_id[56..60].copy_from_slice(&10u32.to_le_bytes());
    resign_crc32(&mut dup_id);
    assert_eq!(
        decode_bitemporal_epoch_section(&dup_id),
        Err(BiTemporalCodecError::DuplicateDenseId { dense_id: 10 })
    );

    // 5e. Crafted OOM header attack (`num_rows = u32::MAX`) with valid CRC32 must fail closed cleanly
    let mut oom_bomb = Vec::new();
    oom_bomb.extend_from_slice(&BITEMPORAL_MAGIC);
    oom_bomb.extend_from_slice(&BITEMPORAL_WIRE_VERSION.to_le_bytes());
    oom_bomb.extend_from_slice(&0u16.to_le_bytes());
    oom_bomb.extend_from_slice(&TAG_BITEMPORAL_EPOCH.to_le_bytes());
    oom_bomb.extend_from_slice(&u32::MAX.to_le_bytes()); // num_rows = 4,294,967,295
    oom_bomb.extend_from_slice(&0u32.to_le_bytes());
    oom_bomb.extend_from_slice(&1u32.to_le_bytes());
    oom_bomb.extend_from_slice(&16u32.to_le_bytes());
    oom_bomb.extend_from_slice(&32_768u32.to_le_bytes());
    oom_bomb.extend_from_slice(&0u32.to_le_bytes()); // 1 CSR offset
    oom_bomb.extend_from_slice(&0u32.to_le_bytes()); // placeholder CRC
    resign_crc32(&mut oom_bomb);
    assert!(decode_bitemporal_epoch_section(&oom_bomb).is_err());

    // 5f. Trailing garbage byte with recomputed CRC32 must fail LengthMismatch
    let mut trailing = valid_wire.clone();
    let insert_pos = trailing.len() - 4;
    trailing.insert(insert_pos, 0xAA);
    resign_crc32(&mut trailing);
    assert!(matches!(
        decode_bitemporal_epoch_section(&trailing),
        Err(BiTemporalCodecError::LengthMismatch { .. })
    ));
}

#[test]
fn future_scheduled_and_retroactive_bitemporal_epochs_reconcile_cleanly() {
    let mut table = BiTemporalEpochTable::new();
    let subj = 0x5555_6666;
    let prop = 3u16;

    // Ingested at epoch 2 with retroactive valid_from = 0
    table
        .ingest_fact(
            2,
            EpochFactInput::new(10)
                .with_valid_from(0)
                .with_trust_tier(TrustTier::L1)
                .with_key_value(subj, prop, 0x0000_0001),
        )
        .unwrap();

    // Valid-time query sees #10 active at epoch 1, while 2D bi-temporal query knows it was
    // NOT yet ingested at observed_ingested_epoch = 1!
    assert!(table.is_active_at(10, 1));
    assert!(!table.is_bitemporally_visible_at(10, 1, 1));
    assert!(table.is_bitemporally_visible_at(10, 1, 2));

    // Ingested at epoch 2, scheduled for future valid_from = 6 (contradicts #10 once epoch >= 6!)
    let scheduled = table
        .ingest_fact(
            2,
            EpochFactInput::new(20)
                .with_valid_from(6)
                .with_trust_tier(TrustTier::L2)
                .with_key_value(subj, prop, 0x0000_0002),
        )
        .unwrap();
    // Not active yet at epoch 2 -> #10 remains active through epochs 2..=5!
    assert!(scheduled.receipts.is_empty());
    assert_eq!(table.active_dense_ids_at(5), vec![10]);

    // Advancing to epoch 7 via a new unrelated ingestion triggers auto-reconciliation at epoch 6!
    table
        .ingest_fact(
            7,
            EpochFactInput::new(30).with_polarity(0x8888_9999, 1, true),
        )
        .unwrap();

    assert_eq!(table.row(10).unwrap().invalid_at, 6);
    assert_eq!(table.row(10).unwrap().superseded_by, Some(20));
    assert_eq!(table.active_dense_ids_at(5), vec![10]);
    assert_eq!(table.active_dense_ids_at(6), vec![20]);
    assert_eq!(table.active_dense_ids_at(7), vec![20, 30]);

    let csr = table.build_csr();
    assert_eq!(csr.receipt_muc_slice(0), Some(&[10u32, 20u32][..]));
    assert_eq!(csr.receipt_muc_slice(99), None);
}

#[test]
fn wire_decoder_rejects_crafted_csr_offset_epoch_and_receipt_anomalies() {
    let mut table = BiTemporalEpochTable::new();
    table
        .ingest_fact(1, EpochFactInput::new(1).with_polarity(0x1234, 1, true))
        .unwrap();
    table
        .ingest_fact(3, EpochFactInput::new(2).with_polarity(0x1234, 1, false))
        .unwrap();
    let valid_wire = table.encode_wire();

    // 1. Header DecayConfig with base_half_life_epochs == 0 (offset 24..28)
    let mut zero_hl = valid_wire.clone();
    zero_hl[24..28].copy_from_slice(&0u32.to_le_bytes());
    resign_crc32(&mut zero_hl);
    assert!(matches!(
        decode_bitemporal_epoch_section(&zero_hl),
        Err(BiTemporalCodecError::InvalidDecayConfig {
            base_half_life_epochs: 0,
            ..
        })
    ));

    // 2. Row ingested_epoch > header latest_epoch (row 0 ingested_epoch at offset 32 + 4 = 36)
    let mut future_ingest = valid_wire.clone();
    future_ingest[36..40].copy_from_slice(&99u32.to_le_bytes());
    resign_crc32(&mut future_ingest);
    assert_eq!(
        decode_bitemporal_epoch_section(&future_ingest),
        Err(BiTemporalCodecError::EpochExceedsHeaderLatest {
            dense_id: 1,
            epoch: 99,
            latest_epoch: 3,
        })
    );

    // 3. Non-zero initial receipt CSR offset (2 rows = 48 bytes -> offsets_start = 32 + 48 = 80)
    let mut bad_csr_start = valid_wire.clone();
    bad_csr_start[80..84].copy_from_slice(&1u32.to_le_bytes());
    resign_crc32(&mut bad_csr_start);
    assert_eq!(
        decode_bitemporal_epoch_section(&bad_csr_start),
        Err(BiTemporalCodecError::InvalidCsrOffsets)
    );

    // 4. Receipt referencing unknown victim_id (receipt_hdr_start = 80 + 8 = 88)
    let mut bad_victim = valid_wire.clone();
    bad_victim[88..92].copy_from_slice(&999u32.to_le_bytes());
    resign_crc32(&mut bad_victim);
    assert_eq!(
        decode_bitemporal_epoch_section(&bad_victim),
        Err(BiTemporalCodecError::InvalidReceipt { receipt_index: 0 })
    );
}

#[test]
fn devin_finding_1_wire_v2_persists_all_constraints_and_policy_and_v1_readonly_guard() {
    // 1. Exact Devin Finding 1 repro: `timeout = 30` -> encode_wire -> decode_wire -> `timeout = 10`
    let subj = 0xCAFE_0001;
    let prop_timeout = 42u16;

    let mut table = BiTemporalEpochTable::with_config(
        DecayConfig::default(),
        VictimSelectionPolicy::StrictBiba,
    )
    .unwrap();
    table
        .ingest_fact(
            1,
            EpochFactInput::new(10)
                .with_trust_tier(TrustTier::L1)
                .with_numeric_eq(subj, prop_timeout, UnitDimension::DurationSec, 30.0)
                .with_key_value(subj, 100, 0xABCD_EF01)
                .with_polarity(subj, 101, true)
                .with_diff(DifferenceConstraint::unbounded(
                    10,
                    epoch_var_key(subj, 10),
                    epoch_var_key(subj, 11),
                    -5.0,
                )),
        )
        .unwrap();

    let wire = table.encode_wire();
    let mut restored = BiTemporalEpochTable::decode_wire(&wire).unwrap();
    assert!(!restored.is_read_only_legacy_v1());
    assert_eq!(restored.victim_policy(), VictimSelectionPolicy::StrictBiba);
    assert_eq!(restored, table);

    // Restored StrictBiba policy MUST reject lower-trust L0 `timeout = 99`!
    let rejected = restored
        .ingest_fact(
            2,
            EpochFactInput::new(15)
                .with_trust_tier(TrustTier::L0)
                .with_numeric_eq(subj, prop_timeout, UnitDimension::DurationSec, 99.0),
        )
        .unwrap();
    assert_eq!(rejected.receipts.len(), 1);
    assert_eq!(rejected.receipts[0].victim_id, 15);
    assert_eq!(rejected.receipts[0].killer_id, 10);
    assert!(restored.is_active_at(10, 2));
    assert!(!restored.is_active_at(15, 2));

    // Higher-trust L2 `timeout = 10` MUST invalidate restored `timeout = 30` (#10)!
    let superseded = restored
        .ingest_fact(
            3,
            EpochFactInput::new(20)
                .with_trust_tier(TrustTier::L2)
                .with_numeric_eq(subj, prop_timeout, UnitDimension::DurationSec, 10.0),
        )
        .unwrap();
    assert_eq!(superseded.receipts.len(), 1);
    assert_eq!(
        superseded.receipts[0],
        InvalidationReceipt {
            victim_id: 10,
            killer_id: 20,
            epoch: 3,
            muc_fact_ids: vec![10, 20],
        }
    );
    assert!(!restored.is_active_at(10, 3));
    assert!(restored.is_active_at(20, 3));
    assert_eq!(restored.row(10).unwrap().superseded_by, Some(20));

    // Also verify LowerTrustFirst policy round-trips through wire
    let mut ltf_table = BiTemporalEpochTable::with_config(
        DecayConfig::default(),
        VictimSelectionPolicy::LowerTrustFirst,
    )
    .unwrap();
    ltf_table
        .ingest_fact(
            1,
            EpochFactInput::new(1)
                .with_trust_tier(TrustTier::L3)
                .with_key_value(0x9000, 1, 0x1111),
        )
        .unwrap();
    let mut ltf_decoded = BiTemporalEpochTable::decode_wire(&ltf_table.encode_wire()).unwrap();
    assert_eq!(
        ltf_decoded.victim_policy(),
        VictimSelectionPolicy::LowerTrustFirst
    );
    let kv_out = ltf_decoded
        .ingest_fact(
            2,
            EpochFactInput::new(2)
                .with_trust_tier(TrustTier::L1)
                .with_key_value(0x9000, 1, 0x2222),
        )
        .unwrap();
    assert_eq!(kv_out.receipts[0].victim_id, 1);
    assert_eq!(kv_out.receipts[0].killer_id, 2);

    // 2. Legacy v1 wire payload decodes cleanly as read-only and blocks mutation/audit fail-closed!
    let mut legacy_v1 = Vec::new();
    legacy_v1.extend_from_slice(&BITEMPORAL_MAGIC);
    legacy_v1.extend_from_slice(&BITEMPORAL_WIRE_VERSION_V1.to_le_bytes());
    legacy_v1.extend_from_slice(&0u16.to_le_bytes());
    legacy_v1.extend_from_slice(&TAG_BITEMPORAL_EPOCH.to_le_bytes());
    legacy_v1.extend_from_slice(&1u32.to_le_bytes()); // num_rows = 1
    legacy_v1.extend_from_slice(&0u32.to_le_bytes()); // num_receipts = 0
    legacy_v1.extend_from_slice(&1u32.to_le_bytes()); // latest_epoch = 1
    legacy_v1.extend_from_slice(&16u32.to_le_bytes()); // base_half_life_epochs
    legacy_v1.extend_from_slice(&32_768u32.to_le_bytes()); // eta_q16
                                                           // 1 row (24 bytes)
    legacy_v1.extend_from_slice(&10u32.to_le_bytes()); // dense_id = 10
    legacy_v1.extend_from_slice(&1u32.to_le_bytes()); // ingested_epoch = 1
    legacy_v1.extend_from_slice(&1u32.to_le_bytes()); // valid_from = 1
    legacy_v1.extend_from_slice(&EPOCH_ACTIVE.to_le_bytes()); // invalid_at = active
    legacy_v1.extend_from_slice(&NO_FACT_SENTINEL.to_le_bytes()); // superseded_by = None
    legacy_v1.extend_from_slice(&32_768u32.to_le_bytes()); // packed meta
                                                           // 1 receipt CSR offset = 0
    legacy_v1.extend_from_slice(&0u32.to_le_bytes());
    legacy_v1.extend_from_slice(&0u32.to_le_bytes()); // placeholder CRC
    resign_crc32(&mut legacy_v1);

    let mut v1_decoded = BiTemporalEpochTable::decode_wire(&legacy_v1).unwrap();
    assert!(v1_decoded.is_read_only_legacy_v1());
    assert!(v1_decoded.is_active_at(10, 1));
    assert_eq!(
        v1_decoded.ingest_fact(2, EpochFactInput::new(20)),
        Err(BiTemporalError::ReadOnlyLegacyV1Ledger)
    );
    assert_eq!(
        v1_decoded.audit_active_consistency(1),
        Err(BiTemporalError::ReadOnlyLegacyV1Ledger)
    );

    // 3. Invalid victim policy byte in v2 wire fails closed
    let empty_table = BiTemporalEpochTable::new();
    let mut bad_policy_wire = empty_table.encode_wire();
    // Header (32) + 0 rows + 1 receipt CSR offset (4) = offset 36 is v2 policy byte
    bad_policy_wire[36] = 99;
    resign_crc32(&mut bad_policy_wire);
    assert_eq!(
        decode_bitemporal_epoch_section(&bad_policy_wire),
        Err(BiTemporalCodecError::InvalidVictimPolicy(99))
    );
}

#[test]
fn devin_finding_2_strict_biba_rejected_fact_aborts_staged_lower_trust_invalidations() {
    let subj_x = 0x1000_0001;
    let subj_y = 0x2000_0002;
    let subj_z = 0x3000_0003;

    // Order A: x (L0) processed before y (L3)
    for swap_subjects in [false, true] {
        let (sx, sy) = if swap_subjects {
            (subj_y, subj_x)
        } else {
            (subj_x, subj_y)
        };
        let mut table = BiTemporalEpochTable::with_config(
            DecayConfig::default(),
            VictimSelectionPolicy::StrictBiba,
        )
        .unwrap();

        // L0(x = 1) and L3(y = 1)
        table
            .ingest_fact(
                1,
                EpochFactInput::new(1)
                    .with_trust_tier(TrustTier::L0)
                    .with_numeric_eq(sx, 1, UnitDimension::Dimensionless, 1.0),
            )
            .unwrap();
        table
            .ingest_fact(
                1,
                EpochFactInput::new(2)
                    .with_trust_tier(TrustTier::L3)
                    .with_numeric_eq(sy, 1, UnitDimension::Dimensionless, 1.0),
            )
            .unwrap();

        // Incoming L1(x = 2, y = 2) -> rejected against L3(y = 1), L0(x = 1) MUST remain active!
        let out = table
            .ingest_fact(
                2,
                EpochFactInput::new(3)
                    .with_trust_tier(TrustTier::L1)
                    .with_numeric_eq(sx, 1, UnitDimension::Dimensionless, 2.0)
                    .with_numeric_eq(sy, 1, UnitDimension::Dimensionless, 2.0),
            )
            .unwrap();

        assert_eq!(
            out.receipts,
            vec![InvalidationReceipt {
                victim_id: 3,
                killer_id: 2,
                epoch: 2,
                muc_fact_ids: vec![2, 3],
            }]
        );
        assert!(table.is_active_at(1, 2), "L0(x=1) must remain active");
        assert_eq!(table.row(1).unwrap().invalid_at, EPOCH_ACTIVE);
        assert_eq!(table.row(1).unwrap().superseded_by, None);
        assert!(table.receipts_for_victim(1).is_empty());
        assert!(table.is_active_at(2, 2));
        assert!(!table.is_active_at(3, 2));
        assert_eq!(table.active_dense_ids_at(2), vec![1, 2]);
        assert!(table.audit_active_consistency(2).unwrap().is_sat());
    }

    // Mixed symbolic + numeric multi-conflict rollback vs commit under StrictBiba
    let mut mixed = BiTemporalEpochTable::with_config(
        DecayConfig::default(),
        VictimSelectionPolicy::StrictBiba,
    )
    .unwrap();
    mixed
        .ingest_fact(
            1,
            EpochFactInput::new(10)
                .with_trust_tier(TrustTier::L0)
                .with_polarity(subj_x, 1, true),
        )
        .unwrap();
    mixed
        .ingest_fact(
            1,
            EpochFactInput::new(11)
                .with_trust_tier(TrustTier::L0)
                .with_key_value(subj_z, 1, 0xAAAA),
        )
        .unwrap();
    mixed
        .ingest_fact(
            1,
            EpochFactInput::new(12)
                .with_trust_tier(TrustTier::L3)
                .with_numeric_eq(subj_y, 1, UnitDimension::Dimensionless, 1.0),
        )
        .unwrap();

    // L1 conflicts with both L0 symbolic facts AND L3 numeric fact -> rejected, both L0s untouched!
    let rej = mixed
        .ingest_fact(
            2,
            EpochFactInput::new(20)
                .with_trust_tier(TrustTier::L1)
                .with_polarity(subj_x, 1, false)
                .with_key_value(subj_z, 1, 0xBBBB)
                .with_numeric_eq(subj_y, 1, UnitDimension::Dimensionless, 2.0),
        )
        .unwrap();
    assert_eq!(rej.receipts.len(), 1);
    assert_eq!(rej.receipts[0].victim_id, 20);
    assert_eq!(rej.receipts[0].killer_id, 12);
    assert_eq!(mixed.active_dense_ids_at(2), vec![10, 11, 12]);

    // L1 conflicts ONLY with the two L0 symbolic facts and agrees with L3 numeric -> commits both!
    let acc = mixed
        .ingest_fact(
            3,
            EpochFactInput::new(21)
                .with_trust_tier(TrustTier::L1)
                .with_polarity(subj_x, 1, false)
                .with_key_value(subj_z, 1, 0xBBBB)
                .with_numeric_eq(subj_y, 1, UnitDimension::Dimensionless, 1.0),
        )
        .unwrap();
    assert_eq!(acc.receipts.len(), 2);
    assert_eq!(mixed.active_dense_ids_at(3), vec![12, 21]);
    assert!(mixed.audit_active_consistency(3).unwrap().is_sat());
}

#[test]
fn devin_finding_3_unbounded_solver_catches_connected_components_above_256_in_ingest_and_audit() {
    let v_a = epoch_var_key(0x5000, 1);
    let v_b = epoch_var_key(0x5001, 1);
    let v_c = epoch_var_key(0x5002, 1);

    let mut table = BiTemporalEpochTable::new();

    // 254 harmless difference constraints connected to A: `A - X_i <= 5` (IDs 1..=254)
    for i in 1..=254u32 {
        let v_xi = epoch_var_key(0x6000 + i, 1);
        table
            .ingest_fact(
                1,
                EpochFactInput::new(i)
                    .with_diff(DifferenceConstraint::unbounded(i, v_a, v_xi, 5.0)),
            )
            .unwrap();
    }
    // ID 901 (epoch 1): `A - B <= -10`
    table
        .ingest_fact(
            1,
            EpochFactInput::new(901)
                .with_trust_tier(TrustTier::L1)
                .with_diff(DifferenceConstraint::unbounded(901, v_a, v_b, -10.0)),
        )
        .unwrap();
    // ID 902 (epoch 2): `B - C <= -10` (total active connected edges = 256)
    table
        .ingest_fact(
            2,
            EpochFactInput::new(902)
                .with_trust_tier(TrustTier::L2)
                .with_diff(DifferenceConstraint::unbounded(902, v_b, v_c, -10.0)),
        )
        .unwrap();
    assert!(table.audit_active_consistency(2).unwrap().is_sat());
    assert!(table.verify_active_satisfiability_at(2).is_sat());

    // 1. Test `audit_active_consistency` & `verify_active_satisfiability_at` on > 256 connected
    //    constraints by scheduling `C - A <= 15` (ID 903) for future `valid_from = 5` at epoch 2.
    let mut audit_table = table.clone();
    audit_table
        .ingest_fact(
            2,
            EpochFactInput::new(903)
                .with_valid_from(5)
                .with_trust_tier(TrustTier::L3)
                .with_diff(DifferenceConstraint::unbounded(903, v_c, v_a, 15.0)),
        )
        .unwrap();
    // At epoch 2, only 256 edges are active -> SAT.
    assert!(audit_table.audit_active_consistency(2).unwrap().is_sat());
    // At as_of_epoch = 5 (prior to advancing ledger epoch to 5), all 257 connected edges are active
    // and form negative cycle (-10 - 10 + 15 = -5 < 0) across >256 boundary -> MUST be UNSAT!
    assert!(audit_table.audit_active_consistency(5).unwrap().is_unsat());
    assert!(audit_table.verify_active_satisfiability_at(5).is_unsat());

    // Advancing `audit_table` to epoch 5 triggers scheduled reconciliation & restores SAT!
    audit_table
        .ingest_fact(5, EpochFactInput::new(999))
        .unwrap();
    assert!(!audit_table.is_active_at(901, 5));
    assert!(audit_table.is_active_at(902, 5));
    assert!(audit_table.is_active_at(903, 5));
    assert!(audit_table.audit_active_consistency(5).unwrap().is_sat());

    // 2. Test direct ingest at epoch 3 on `table` (257 connected edges in single component):
    let ingest_out = table
        .ingest_fact(
            3,
            EpochFactInput::new(903)
                .with_trust_tier(TrustTier::L3)
                .with_diff(DifferenceConstraint::unbounded(903, v_c, v_a, 15.0)),
        )
        .unwrap();
    assert_eq!(
        ingest_out.receipts,
        vec![InvalidationReceipt {
            victim_id: 901,
            killer_id: 903,
            epoch: 3,
            muc_fact_ids: vec![901, 902, 903],
        }]
    );
    // All 254 innocent connected facts remain active!
    for i in 1..=254u32 {
        assert!(table.is_active_at(i, 3));
    }
    assert!(table.audit_active_consistency(3).unwrap().is_sat());

    // 3. Single-fact self-contradiction beyond 256 constraints (at indices 258 & 259)
    let mut big_self_unsat = EpochFactInput::new(1500);
    for i in 0..258u32 {
        big_self_unsat =
            big_self_unsat.with_numeric_eq(0x80000 + i, 1, UnitDimension::Dimensionless, i as f32);
    }
    big_self_unsat = big_self_unsat
        .with_numeric_eq(0x99999, 1, UnitDimension::Dimensionless, 10.0)
        .with_numeric_eq(0x99999, 1, UnitDimension::Dimensionless, 20.0);

    let self_out = table.ingest_fact(4, big_self_unsat).unwrap();
    assert_eq!(self_out.receipts.len(), 1);
    assert_eq!(self_out.receipts[0].victim_id, 1500);
    assert_eq!(self_out.receipts[0].muc_fact_ids, vec![1500]);
    assert!(!table.is_active_at(1500, 4));

    // 4. ComponentTooLarge fail-closed guard (> MAX_COMPONENT_CONSTRAINTS = 65_536) with zero mutation
    let prev_len = table.len();
    let prev_epoch = table.latest_epoch();
    let mut oversized = EpochFactInput::new(2000);
    oversized.diffs_reserve_or_fill_for_test();
    let mut huge_diffs = Vec::with_capacity(MAX_COMPONENT_CONSTRAINTS + 1);
    for i in 0..=(MAX_COMPONENT_CONSTRAINTS as u32) {
        huge_diffs.push(DifferenceConstraint::unbounded(
            2000,
            v_a,
            epoch_var_key(0x10_0000 + i, 1),
            1.0,
        ));
    }
    oversized = oversized.with_diffs(&huge_diffs);
    assert_eq!(
        table.ingest_fact(10, oversized),
        Err(BiTemporalError::ComponentTooLarge {
            constraint_count: MAX_COMPONENT_CONSTRAINTS + 1,
            max_allowed: MAX_COMPONENT_CONSTRAINTS,
        })
    );
    assert_eq!(table.len(), prev_len);
    assert_eq!(table.latest_epoch(), prev_epoch);
}

trait OversizedTestHelper {
    fn diffs_reserve_or_fill_for_test(&mut self) {}
}
impl OversizedTestHelper for EpochFactInput {}

#[test]
fn devin_finding_4_same_valid_from_batch_excludes_unprocessed_siblings_and_validates_killer_in_muc()
{
    let subj = 0x7777_0001;
    let prop_x = 1u16;

    // Case A: Immediate same-epoch batch `[ID1: x >= 0, ID2: x = 2, ID3: x = 3]`
    let mut immediate = BiTemporalEpochTable::new();
    let outcomes = immediate
        .ingest_epoch_batch(
            5,
            &[
                EpochFactInput::new(1).with_numeric_range(
                    subj,
                    prop_x,
                    ConstraintOp::Ge,
                    UnitDimension::Dimensionless,
                    0.0,
                    f32::INFINITY,
                ),
                EpochFactInput::new(2).with_numeric_eq(
                    subj,
                    prop_x,
                    UnitDimension::Dimensionless,
                    2.0,
                ),
                EpochFactInput::new(3).with_numeric_eq(
                    subj,
                    prop_x,
                    UnitDimension::Dimensionless,
                    3.0,
                ),
            ],
        )
        .unwrap();

    assert!(outcomes[0].receipts.is_empty());
    assert!(outcomes[1].receipts.is_empty());
    assert_eq!(
        outcomes[2].receipts,
        vec![InvalidationReceipt {
            victim_id: 2,
            killer_id: 3,
            epoch: 5,
            muc_fact_ids: vec![2, 3],
        }]
    );
    assert!(outcomes[2].receipts[0].muc_fact_ids.contains(&3));
    assert!(immediate.is_active_at(1, 5), "ID1 (x >= 0) must stay valid");
    assert_eq!(immediate.row(1).unwrap().superseded_by, None);
    assert!(!immediate.is_active_at(2, 5));
    assert_eq!(
        immediate.row(2).unwrap().superseded_by,
        Some(3),
        "ID2 must be superseded by ID3, not ID1"
    );
    assert!(immediate.is_active_at(3, 5));
    assert_eq!(immediate.active_dense_ids_at(5), vec![1, 3]);

    // Case B: Scheduled batch at epoch 1 all targeting future `valid_from = 5`, reconciled at epoch 5
    let mut scheduled = BiTemporalEpochTable::new();
    scheduled
        .ingest_epoch_batch(
            1,
            &[
                EpochFactInput::new(1)
                    .with_valid_from(5)
                    .with_numeric_range(
                        subj,
                        prop_x,
                        ConstraintOp::Ge,
                        UnitDimension::Dimensionless,
                        0.0,
                        f32::INFINITY,
                    ),
                EpochFactInput::new(2).with_valid_from(5).with_numeric_eq(
                    subj,
                    prop_x,
                    UnitDimension::Dimensionless,
                    2.0,
                ),
                EpochFactInput::new(3).with_valid_from(5).with_numeric_eq(
                    subj,
                    prop_x,
                    UnitDimension::Dimensionless,
                    3.0,
                ),
            ],
        )
        .unwrap();
    assert!(scheduled.receipts().is_empty());

    // Advance ledger to epoch 5 -> sequential activation of scheduled siblings!
    scheduled.ingest_fact(5, EpochFactInput::new(99)).unwrap();

    assert!(scheduled.is_active_at(1, 5), "ID1 (x >= 0) must stay valid");
    assert_eq!(scheduled.row(1).unwrap().superseded_by, None);
    assert!(!scheduled.is_active_at(2, 5));
    assert_eq!(
        scheduled.row(2).unwrap().superseded_by,
        Some(3),
        "ID2 must be superseded by ID3, never ID1"
    );
    assert_eq!(
        scheduled.receipts(),
        &[InvalidationReceipt {
            victim_id: 2,
            killer_id: 3,
            epoch: 5,
            muc_fact_ids: vec![2, 3],
        }]
    );
    assert_eq!(scheduled.active_dense_ids_at(5), vec![1, 3, 99]);
    assert!(scheduled.audit_active_consistency(5).unwrap().is_sat());
}

#[test]
fn devin_finding_5_disjoint_symbolic_and_numeric_domains_have_zero_xor_collisions() {
    let mut table = BiTemporalEpochTable::new();
    let s: u32 = 0x1357_9BDF;
    let prop: u16 = 1;

    // Legacy XOR masks that previously collided across domains:
    let xor_polarity: u32 = 0x5A5A_A5A5;
    let xor_kv_lo: u32 = 0x3C6E_F372;
    let xor_kv_hi: u32 = 0xA5A5_5A5A;

    // 1. Exact Devin Finding 5 test: Bool(s, prop=1, true) alongside Numeric(s ^ 0x5A5A_A5A5, prop=1, 2)
    let out1 = table
        .ingest_fact(1, EpochFactInput::new(1).with_polarity(s, prop, true))
        .unwrap();
    let out2 = table
        .ingest_fact(
            2,
            EpochFactInput::new(2).with_numeric_eq(
                s ^ xor_polarity,
                prop,
                UnitDimension::Dimensionless,
                2.0,
            ),
        )
        .unwrap();
    assert!(out1.receipts.is_empty());
    assert!(
        out2.receipts.is_empty(),
        "Boolean polarity and numeric constraint on XOR-shifted subject must never collide"
    );

    // 2. Also add KeyValue on `s`, Numeric on `s`, Numeric on `s ^ xor_kv_lo`, Numeric on `s ^ xor_kv_hi`,
    //    Polarity on `s ^ xor_kv_lo ^ xor_polarity`, and KeyValue on `s ^ xor_kv_lo ^ xor_kv_hi`!
    let cross_domain_facts = [
        EpochFactInput::new(3).with_key_value(s, prop, 0xDEAD_BEEF),
        EpochFactInput::new(4).with_numeric_eq(s, prop, UnitDimension::Dimensionless, 42.0),
        EpochFactInput::new(5).with_numeric_eq(
            s ^ xor_kv_lo,
            prop,
            UnitDimension::Dimensionless,
            999.0,
        ),
        EpochFactInput::new(6).with_numeric_eq(
            s ^ xor_kv_hi,
            prop,
            UnitDimension::Dimensionless,
            777.0,
        ),
        EpochFactInput::new(7).with_polarity(s ^ xor_kv_lo ^ xor_polarity, prop, false),
        EpochFactInput::new(8).with_key_value(s ^ xor_kv_lo ^ xor_kv_hi, prop, 0x1111_2222),
    ];
    let batch_outs = table.ingest_epoch_batch(3, &cross_domain_facts).unwrap();
    assert!(batch_outs.iter().all(|o| o.receipts.is_empty()));
    assert_eq!(table.active_dense_ids_at(3), vec![1, 2, 3, 4, 5, 6, 7, 8]);
    assert!(table.audit_active_consistency(3).unwrap().is_sat());

    // 3. Genuine same-domain symbolic contradictions still trigger exact 2-element MUCs!
    let pol_flip = table
        .ingest_fact(4, EpochFactInput::new(9).with_polarity(s, prop, false))
        .unwrap();
    assert_eq!(pol_flip.receipts.len(), 1);
    assert_eq!(pol_flip.receipts[0].victim_id, 1);
    assert_eq!(pol_flip.receipts[0].killer_id, 9);
    // Numeric(s, 1, 42.0) (#4), KeyValue(s, 1, 0xDEAD_BEEF) (#3), and Numeric(s ^ xor, 1, 2.0) (#2) remain active!
    assert_eq!(table.active_dense_ids_at(4), vec![2, 3, 4, 5, 6, 7, 8, 9]);
}

#[test]
fn devin_finding_6_no_fact_sentinel_u32_max_rejected_fail_closed_in_single_and_batch_ingest() {
    let mut table = BiTemporalEpochTable::new();

    // 1. Single ingest with dense_id == u32::MAX rejected before mutating state
    assert_eq!(
        table.ingest_fact(1, EpochFactInput::new(u32::MAX)),
        Err(BiTemporalError::ReservedSentinelFactId {
            dense_id: NO_FACT_SENTINEL,
        })
    );
    assert!(table.is_empty());
    assert_eq!(table.latest_epoch(), 0);

    // Seed one valid fact at epoch 2
    table.ingest_fact(2, EpochFactInput::new(10)).unwrap();
    assert_eq!(table.len(), 1);
    assert_eq!(table.latest_epoch(), 2);

    // 2. Batch ingest where 2nd element has dense_id == u32::MAX fails closed atomically
    assert_eq!(
        table.ingest_epoch_batch(
            5,
            &[
                EpochFactInput::new(20),
                EpochFactInput::new(NO_FACT_SENTINEL),
            ]
        ),
        Err(BiTemporalError::ReservedSentinelFactId {
            dense_id: NO_FACT_SENTINEL,
        })
    );
    assert_eq!(table.len(), 1);
    assert_eq!(table.latest_epoch(), 2);
    assert!(table.row(20).is_none());

    // Roundtrip wire of valid table succeeds cleanly
    let decoded = BiTemporalEpochTable::decode_wire(&table.encode_wire()).unwrap();
    assert_eq!(decoded, table);
}

#[test]
fn devin_finding_7_malformed_32bit_boundary_lengths_fail_closed_without_overflow() {
    // 1. Craft CRC-valid v1 & v2 headers whose section end lands at `0xFFFF_FFFC..=0xFFFF_FFFF`
    //    (where `expected_end + 4` would overflow 32-bit `usize` on `wasm32-unknown-unknown`!).
    //    With `num_rows = 178_956_969` (`178_956_969 * 24 = 4_294_967_256`),
    //    `HEADER_BYTES (32) + rows_bytes (4_294_967_256) + offsets_bytes (4) = 4_294_967_292 = 0xFFFF_FFFC`!
    //    Adding 4 bytes for CRC32 reaches `0x1_0000_0000` (exact 32-bit `usize` wrap to 0 if unchecked!).
    for ver in [BITEMPORAL_WIRE_VERSION_V1, BITEMPORAL_WIRE_VERSION] {
        for num_rows in [178_956_968u32, 178_956_969u32, 178_956_970u32] {
            let mut crafted = Vec::new();
            crafted.extend_from_slice(&BITEMPORAL_MAGIC);
            crafted.extend_from_slice(&ver.to_le_bytes());
            crafted.extend_from_slice(&0u16.to_le_bytes());
            crafted.extend_from_slice(&TAG_BITEMPORAL_EPOCH.to_le_bytes());
            crafted.extend_from_slice(&num_rows.to_le_bytes());
            crafted.extend_from_slice(&0u32.to_le_bytes()); // num_receipts = 0
            crafted.extend_from_slice(&1u32.to_le_bytes());
            crafted.extend_from_slice(&16u32.to_le_bytes());
            crafted.extend_from_slice(&32_768u32.to_le_bytes());
            crafted.extend_from_slice(&0u32.to_le_bytes()); // 1 CSR offset
            crafted.extend_from_slice(&0u32.to_le_bytes()); // CRC placeholder
            resign_crc32(&mut crafted);

            assert!(matches!(
                decode_bitemporal_epoch_section(&crafted),
                Err(BiTemporalCodecError::Truncated { .. })
                    | Err(BiTemporalCodecError::LengthMismatch { .. })
            ));
        }
    }

    // 2. Craft `num_rows = 0, num_receipts = 1` with `receipt_offsets[1] = 1_073_741_811`
    //    so `muc_flat_start (32 + 0 + 8 + 12 = 52) + 1_073_741_811 * 4 = 4_294_967_296` / `4_294_967_292`!
    for total_muc_ids in [1_073_741_810u32, 1_073_741_811u32, u32::MAX] {
        let mut crafted = Vec::new();
        crafted.extend_from_slice(&BITEMPORAL_MAGIC);
        crafted.extend_from_slice(&BITEMPORAL_WIRE_VERSION_V1.to_le_bytes());
        crafted.extend_from_slice(&0u16.to_le_bytes());
        crafted.extend_from_slice(&TAG_BITEMPORAL_EPOCH.to_le_bytes());
        crafted.extend_from_slice(&0u32.to_le_bytes()); // num_rows = 0
        crafted.extend_from_slice(&1u32.to_le_bytes()); // num_receipts = 1
        crafted.extend_from_slice(&1u32.to_le_bytes());
        crafted.extend_from_slice(&16u32.to_le_bytes());
        crafted.extend_from_slice(&32_768u32.to_le_bytes());
        // receipt_offsets: [0, total_muc_ids]
        crafted.extend_from_slice(&0u32.to_le_bytes());
        crafted.extend_from_slice(&total_muc_ids.to_le_bytes());
        // 1 receipt header (12 bytes)
        crafted.extend_from_slice(&0u32.to_le_bytes());
        crafted.extend_from_slice(&0u32.to_le_bytes());
        crafted.extend_from_slice(&1u32.to_le_bytes());
        crafted.extend_from_slice(&0u32.to_le_bytes()); // CRC placeholder
        resign_crc32(&mut crafted);

        assert!(decode_bitemporal_epoch_section(&crafted).is_err());
    }
}

#[test]
fn devin_finding_8_retroactive_same_valid_from_prioritizes_trust_tier_ahead_of_ingested_epoch() {
    let subj = 0xBEEF_1234;
    let prop = 1u16;

    for policy in [
        VictimSelectionPolicy::OlderEpochFirst,
        VictimSelectionPolicy::LowerTrustFirst,
    ] {
        let mut table = BiTemporalEpochTable::with_config(DecayConfig::default(), policy).unwrap();

        // Epoch 1: L3 `x <= 10` (valid_from = 1, ingested_epoch = 1, dense_id = 10)
        table
            .ingest_fact(
                1,
                EpochFactInput::new(10)
                    .with_trust_tier(TrustTier::L3)
                    .with_numeric_range(
                        subj,
                        prop,
                        ConstraintOp::Le,
                        UnitDimension::Dimensionless,
                        f32::NEG_INFINITY,
                        10.0,
                    ),
            )
            .unwrap();

        // Epoch 2: Retroactive `valid_from = 1` L0 `x >= 10` (ingested_epoch = 2, dense_id = 20)
        table
            .ingest_fact(
                2,
                EpochFactInput::new(20)
                    .with_valid_from(1)
                    .with_trust_tier(TrustTier::L0)
                    .with_numeric_range(
                        subj,
                        prop,
                        ConstraintOp::Ge,
                        UnitDimension::Dimensionless,
                        10.0,
                        f32::INFINITY,
                    ),
            )
            .unwrap();
        assert!(table.audit_active_consistency(2).unwrap().is_sat());

        // Epoch 3: `x != 10` (dense_id = 30) -> 3-way MUC [10, 20, 30].
        // Both #10 and #20 have `valid_from == 1`, so L0 (#20) MUST be evicted and L3 (#10) MUST survive!
        let out = table
            .ingest_fact(
                3,
                EpochFactInput::new(30)
                    .with_trust_tier(TrustTier::L2)
                    .with_numeric_range(
                        subj,
                        prop,
                        ConstraintOp::Ne,
                        UnitDimension::Dimensionless,
                        10.0,
                        10.0,
                    ),
            )
            .unwrap();

        assert_eq!(
            out.receipts,
            vec![InvalidationReceipt {
                victim_id: 20,
                killer_id: 30,
                epoch: 3,
                muc_fact_ids: vec![10, 20, 30],
            }],
            "failed under policy {policy:?}"
        );
        assert!(
            table.is_active_at(10, 3),
            "L3 must survive under {policy:?}"
        );
        assert!(
            !table.is_active_at(20, 3),
            "L0 must be evicted under {policy:?}"
        );

        // Equal `valid_from` AND equal `trust_tier` tie-breaker must use `dense_id` (not `ingested_epoch`)
        let mut tie_table =
            BiTemporalEpochTable::with_config(DecayConfig::default(), policy).unwrap();
        tie_table
            .ingest_fact(
                1,
                EpochFactInput::new(50)
                    .with_trust_tier(TrustTier::L1)
                    .with_numeric_range(
                        subj,
                        prop,
                        ConstraintOp::Le,
                        UnitDimension::Dimensionless,
                        f32::NEG_INFINITY,
                        10.0,
                    ),
            )
            .unwrap();
        tie_table
            .ingest_fact(
                2,
                EpochFactInput::new(40)
                    .with_valid_from(1)
                    .with_trust_tier(TrustTier::L1)
                    .with_numeric_range(
                        subj,
                        prop,
                        ConstraintOp::Ge,
                        UnitDimension::Dimensionless,
                        10.0,
                        f32::INFINITY,
                    ),
            )
            .unwrap();
        let tie_out = tie_table
            .ingest_fact(
                3,
                EpochFactInput::new(60)
                    .with_trust_tier(TrustTier::L1)
                    .with_numeric_range(
                        subj,
                        prop,
                        ConstraintOp::Ne,
                        UnitDimension::Dimensionless,
                        10.0,
                        10.0,
                    ),
            )
            .unwrap();
        assert_eq!(tie_out.receipts[0].victim_id, 40);
        assert!(tie_table.is_active_at(50, 3));
    }
}

#[test]
fn round2_finding_1_scheduled_capacity_preflight_non_wedging_activation_and_cancellation() {
    let subj = 0xABCD_1111;
    let prop = 7u16;

    // 1. Pre-flight rejection when scheduling two 32,769-constraint facts for epoch 5 at epoch 1:
    let mut table = BiTemporalEpochTable::new();
    let mut f1 = EpochFactInput::new(10).with_valid_from(5);
    let mut f2 = EpochFactInput::new(11).with_valid_from(5);
    for _ in 0..32_769 {
        f1 = f1.with_key_value(subj, prop, 0x1234_5678);
        f2 = f2.with_key_value(subj, prop, 0x1234_5678);
    }
    table.ingest_fact(1, f1).unwrap();
    assert_eq!(
        table.ingest_fact(1, f2),
        Err(BiTemporalError::ComponentTooLarge {
            constraint_count: 65_538,
            max_allowed: MAX_COMPONENT_CONSTRAINTS,
        })
    );
    assert!(table.row(11).is_none());

    // Epoch 5 and Epoch 6 remain 100% usable for unrelated facts!
    table
        .ingest_fact(5, EpochFactInput::new(12).with_polarity(0x9999, 1, true))
        .unwrap();
    assert!(table.is_active_at(10, 5));
    assert!(table.is_active_at(12, 5));
    table
        .ingest_fact(6, EpochFactInput::new(13).with_polarity(0x9998, 1, false))
        .unwrap();
    assert!(table.is_active_at(13, 6));

    // 2. Dynamic overlap across epochs:
    //    - Epoch 1: schedule 25,000 constraints for epoch 5 (#101, Ok) and 25,000 for epoch 6 (#102, Ok)
    //    - Epoch 2: ingest active open-ended 25,000-constraint fact (#103, [2, +inf), Ok)
    //    - Epoch 6: ingest unrelated fact (#200) -> #101 activates at 5 (50,000 <= 65,536),
    //               #102 would push total to 75,000 > 65,536 at 6 and MUST be neutralized in place
    //               (`valid_from == invalid_at == 6`) WITHOUT mutating active facts or wedging!
    let mut dyn_table = BiTemporalEpochTable::new();
    let mut s_e5 = EpochFactInput::new(101).with_valid_from(5);
    let mut s_e6 = EpochFactInput::new(102).with_valid_from(6);
    let mut act_e2 = EpochFactInput::new(103);
    for _ in 0..25_000 {
        s_e5 = s_e5.with_key_value(subj, prop, 0x7777);
        s_e6 = s_e6.with_key_value(subj, prop, 0x7777);
        act_e2 = act_e2.with_key_value(subj, prop, 0x7777);
    }
    dyn_table.ingest_fact(1, s_e5).unwrap();
    dyn_table.ingest_fact(1, s_e6).unwrap();
    dyn_table.ingest_fact(2, act_e2).unwrap();

    let e6_out = dyn_table
        .ingest_fact(
            6,
            EpochFactInput::new(200).with_polarity(0x4444_5555, 2, true),
        )
        .unwrap();
    assert!(e6_out.receipts.is_empty());
    assert_eq!(dyn_table.latest_epoch(), 6);

    // #103 (epoch 2) and #101 (epoch 5) and #200 (epoch 6) are all active and untouched!
    assert!(dyn_table.is_active_at(103, 6));
    assert!(dyn_table.is_active_at(101, 6));
    assert!(dyn_table.is_active_at(200, 6));

    // Offending scheduled #102 was neutralized at activation (`[6, 6)`) without activating!
    let r102 = dyn_table.row(102).unwrap();
    assert_eq!(r102.valid_from, 6);
    assert_eq!(r102.invalid_at, 6);
    assert!(!dyn_table.is_active_at(102, 6));
    assert!(!dyn_table.is_bitemporally_visible_at(102, 6, 6));
    assert!(dyn_table.audit_active_consistency(6).unwrap().is_sat());

    // Wire round-trip preserves neutralized scheduled row cleanly
    let dyn_wire = dyn_table.encode_wire();
    let dyn_decoded = BiTemporalEpochTable::decode_wire(&dyn_wire).unwrap();
    assert_eq!(dyn_decoded, dyn_table);

    // 3. Public `cancel_scheduled_fact` API:
    let mut cancel_table = BiTemporalEpochTable::new();
    cancel_table
        .ingest_fact(1, EpochFactInput::new(10).with_polarity(0x3333, 1, true))
        .unwrap();
    cancel_table
        .ingest_fact(
            1,
            EpochFactInput::new(50)
                .with_valid_from(8)
                .with_polarity(0x3333, 1, false),
        )
        .unwrap();

    // Cancel #50 at epoch 3 (prior to valid_from = 8)
    assert_eq!(cancel_table.cancel_scheduled_fact(3, 50), Ok(true));
    assert_eq!(cancel_table.latest_epoch(), 3);
    assert_eq!(cancel_table.row(50).unwrap().valid_from, 8);
    assert_eq!(cancel_table.row(50).unwrap().invalid_at, 8);
    assert_eq!(cancel_table.row(50).unwrap().superseded_by, None);
    // Cancelling again, cancelling already-active #10, or cancelling unknown #999 returns Ok(false)
    assert_eq!(cancel_table.cancel_scheduled_fact(3, 50), Ok(false));
    assert_eq!(cancel_table.cancel_scheduled_fact(3, 10), Ok(false));
    assert_eq!(cancel_table.cancel_scheduled_fact(3, 999), Ok(false));

    // Wire round-trip while `latest_epoch (3) < cancelled valid_from (8)` MUST succeed!
    let cancel_wire = cancel_table.encode_wire();
    let mut cancel_decoded = BiTemporalEpochTable::decode_wire(&cancel_wire).unwrap();
    assert_eq!(cancel_decoded, cancel_table);

    // Advancing past epoch 8 never activates cancelled #50; #10 stays active!
    cancel_decoded
        .ingest_fact(10, EpochFactInput::new(60))
        .unwrap();
    assert!(cancel_decoded.is_active_at(10, 10));
    assert!(!cancel_decoded.is_active_at(50, 8));
    assert!(!cancel_decoded.is_active_at(50, 10));
}

#[test]
fn round2_finding_2_large_compatible_ne_and_bound_groups_run_in_sub_50ms_n_log_n() {
    use std::time::Instant;

    let subj = 0xDEAD_1024;
    let prop = 1u16;

    // 1. Exact Devin Round-2 repro: 1,024 `x != 10` + 1,024 `x <= 10` (compatible, e.g. x = 9)
    let t0 = Instant::now();
    let mut single_fact_atoms = Vec::with_capacity(2_048);
    for _ in 0..1_024 {
        single_fact_atoms.push(TypedConstraintAtom::new(
            1,
            subj,
            prop,
            ConstraintOp::Ne,
            UnitDimension::Dimensionless,
            10.0,
            10.0,
            i16::MIN,
            i16::MAX,
        ));
        single_fact_atoms.push(TypedConstraintAtom::new(
            1,
            subj,
            prop,
            ConstraintOp::Le,
            UnitDimension::Dimensionless,
            f32::NEG_INFINITY,
            10.0,
            i16::MIN,
            i16::MAX,
        ));
    }
    let mut table1 = BiTemporalEpochTable::new();
    let out1 = table1
        .ingest_fact(1, EpochFactInput::new(1).with_atoms(&single_fact_atoms))
        .unwrap();
    assert!(out1.receipts.is_empty());
    assert!(table1.audit_active_consistency(1).unwrap().is_sat());
    let elapsed1 = t0.elapsed();
    assert!(
        elapsed1.as_millis() < 50,
        "1,024 Ne + 1,024 Le took {} ms (expected < 50 ms)",
        elapsed1.as_millis()
    );

    // 2. All 3 buckets (`Ne`, `Upper`, `Lower`) populated with 1,024 distinct day windows, yet disjoint!
    //    - 1,024 `x != 10` on days `1..=2000`
    //    - 1,024 `x <= 10` on days `i..=i` for `i in 1..=1024`
    //    - 1,024 `x >= 10` on days `(1025 + i)..=(1025 + i)` for `i in 1..=1024`
    let t1 = Instant::now();
    let mut disjoint_3bucket_atoms = Vec::with_capacity(3_072);
    for i in 1..=1_024i16 {
        disjoint_3bucket_atoms.push(TypedConstraintAtom::new(
            1,
            subj,
            prop,
            ConstraintOp::Ne,
            UnitDimension::Dimensionless,
            10.0,
            10.0,
            1,
            2_000,
        ));
        disjoint_3bucket_atoms.push(TypedConstraintAtom::new(
            1,
            subj,
            prop,
            ConstraintOp::Le,
            UnitDimension::Dimensionless,
            f32::NEG_INFINITY,
            10.0,
            i,
            i,
        ));
        disjoint_3bucket_atoms.push(TypedConstraintAtom::new(
            1,
            subj,
            prop,
            ConstraintOp::Ge,
            UnitDimension::Dimensionless,
            10.0,
            f32::INFINITY,
            1_025 + i,
            1_025 + i,
        ));
    }
    let mut table2 = BiTemporalEpochTable::new();
    let out2 = table2
        .ingest_fact(
            1,
            EpochFactInput::new(1).with_atoms(&disjoint_3bucket_atoms),
        )
        .unwrap();
    assert!(out2.receipts.is_empty());
    assert!(table2.audit_active_consistency(1).unwrap().is_sat());
    let elapsed2 = t1.elapsed();
    assert!(
        elapsed2.as_millis() < 50,
        "3,072-atom 3-bucket disjoint day sweep took {} ms (expected < 50 ms)",
        elapsed2.as_millis()
    );

    // 3. Overlapping `!= 10`, `<= 10`, `>= 10` at day 500 inside a >256-atom group returns exact
    //    3-witness `Unsat` and extracts exact 3-element MUC `[10, 20, 30]`!
    let mut background_atoms = Vec::with_capacity(300);
    for i in 1..=150i16 {
        background_atoms.push(TypedConstraintAtom::new(
            1,
            subj,
            prop,
            ConstraintOp::Le,
            UnitDimension::DurationSec,
            f32::NEG_INFINITY,
            10.0,
            i,
            i,
        ));
        background_atoms.push(TypedConstraintAtom::new(
            1,
            subj,
            prop,
            ConstraintOp::Ge,
            UnitDimension::DurationSec,
            10.0,
            f32::INFINITY,
            1_000 + i,
            1_000 + i,
        ));
    }
    let mut pinch_table = BiTemporalEpochTable::new();
    pinch_table
        .ingest_fact(1, EpochFactInput::new(1).with_atoms(&background_atoms))
        .unwrap();
    // #10: `x <= 10s` on days `400..=500`
    pinch_table
        .ingest_fact(
            1,
            EpochFactInput::new(10).with_atom(TypedConstraintAtom::new(
                10,
                subj,
                prop,
                ConstraintOp::Le,
                UnitDimension::DurationSec,
                f32::NEG_INFINITY,
                10.0,
                400,
                500,
            )),
        )
        .unwrap();
    // #20: `x >= 10s` on days `500..=600`
    pinch_table
        .ingest_fact(
            2,
            EpochFactInput::new(20).with_atom(TypedConstraintAtom::new(
                20,
                subj,
                prop,
                ConstraintOp::Ge,
                UnitDimension::DurationSec,
                10.0,
                f32::INFINITY,
                500,
                600,
            )),
        )
        .unwrap();
    assert!(pinch_table.audit_active_consistency(2).unwrap().is_sat());

    // #30: Dimensionless `x != 10` on days `1..=2000` (overlaps both #10 and #20 at exact day 500!)
    let pinch_out = pinch_table
        .ingest_fact(
            3,
            EpochFactInput::new(30).with_atom(TypedConstraintAtom::new(
                30,
                subj,
                prop,
                ConstraintOp::Ne,
                UnitDimension::Dimensionless,
                10.0,
                10.0,
                1,
                2_000,
            )),
        )
        .unwrap();
    assert_eq!(
        pinch_out.receipts,
        vec![InvalidationReceipt {
            victim_id: 10,
            killer_id: 30,
            epoch: 3,
            muc_fact_ids: vec![10, 20, 30],
        }]
    );
    assert!(pinch_table.is_active_at(1, 3));
    assert!(!pinch_table.is_active_at(10, 3));
    assert!(pinch_table.is_active_at(20, 3));
    assert!(pinch_table.is_active_at(30, 3));
    assert!(pinch_table.audit_active_consistency(3).unwrap().is_sat());

    // Also verify `-0.0` vs `+0.0` canonicalization in >256-atom 3-way point pinch!
    let mut zero_table = BiTemporalEpochTable::new();
    let mut zero_bg = Vec::with_capacity(260);
    for i in 1..=260i16 {
        zero_bg.push(TypedConstraintAtom::new(
            1,
            subj,
            2,
            ConstraintOp::Ne,
            UnitDimension::Dimensionless,
            99.0,
            99.0,
            i,
            i,
        ));
    }
    zero_table
        .ingest_fact(1, EpochFactInput::new(1).with_atoms(&zero_bg))
        .unwrap();
    zero_table
        .ingest_fact(
            1,
            EpochFactInput::new(2).with_numeric_range(
                subj,
                2,
                ConstraintOp::Le,
                UnitDimension::Dimensionless,
                f32::NEG_INFINITY,
                -0.0,
            ),
        )
        .unwrap();
    zero_table
        .ingest_fact(
            2,
            EpochFactInput::new(3).with_numeric_range(
                subj,
                2,
                ConstraintOp::Ge,
                UnitDimension::Dimensionless,
                0.0,
                f32::INFINITY,
            ),
        )
        .unwrap();
    let zero_out = zero_table
        .ingest_fact(
            3,
            EpochFactInput::new(4).with_numeric_range(
                subj,
                2,
                ConstraintOp::Ne,
                UnitDimension::Dimensionless,
                -0.0,
                -0.0,
            ),
        )
        .unwrap();
    assert_eq!(zero_out.receipts[0].muc_fact_ids, vec![2, 3, 4]);
}

#[test]
fn round2_item_3_empty_legacy_v1_wire_is_unconditionally_read_only() {
    let mut empty_v1 = Vec::new();
    empty_v1.extend_from_slice(&BITEMPORAL_MAGIC);
    empty_v1.extend_from_slice(&BITEMPORAL_WIRE_VERSION_V1.to_le_bytes());
    empty_v1.extend_from_slice(&0u16.to_le_bytes());
    empty_v1.extend_from_slice(&TAG_BITEMPORAL_EPOCH.to_le_bytes());
    empty_v1.extend_from_slice(&0u32.to_le_bytes()); // num_rows = 0
    empty_v1.extend_from_slice(&0u32.to_le_bytes()); // num_receipts = 0
    empty_v1.extend_from_slice(&0u32.to_le_bytes()); // latest_epoch = 0
    empty_v1.extend_from_slice(&16u32.to_le_bytes());
    empty_v1.extend_from_slice(&32_768u32.to_le_bytes());
    empty_v1.extend_from_slice(&0u32.to_le_bytes()); // 1 receipt CSR offset = 0
    empty_v1.extend_from_slice(&0u32.to_le_bytes()); // CRC placeholder
    resign_crc32(&mut empty_v1);

    let mut decoded_empty_v1 = BiTemporalEpochTable::decode_wire(&empty_v1).unwrap();
    assert!(decoded_empty_v1.is_empty());
    assert!(decoded_empty_v1.is_read_only_legacy_v1());
    assert_eq!(
        decoded_empty_v1.ingest_fact(1, EpochFactInput::new(1)),
        Err(BiTemporalError::ReadOnlyLegacyV1Ledger)
    );
    assert_eq!(
        decoded_empty_v1.ingest_epoch_batch(1, &[EpochFactInput::new(1)]),
        Err(BiTemporalError::ReadOnlyLegacyV1Ledger)
    );
    assert_eq!(
        decoded_empty_v1.cancel_scheduled_fact(1, 1),
        Err(BiTemporalError::ReadOnlyLegacyV1Ledger)
    );
    assert_eq!(
        decoded_empty_v1.audit_active_consistency(0),
        Err(BiTemporalError::ReadOnlyLegacyV1Ledger)
    );
}

#[test]
fn round3_finding_1_cancelled_and_skipped_scheduled_facts_preserve_historical_tx_visibility_across_wire(
) {
    // 1. Explicit pre-activation cancellation (`tx = 1` scheduled for `valid_from = 8`, cancelled at `tx = 3`)
    let mut table = BiTemporalEpochTable::new();
    table
        .ingest_fact(
            1,
            EpochFactInput::new(50)
                .with_valid_from(8)
                .with_polarity(0x4242, 1, true),
        )
        .unwrap();

    // Before cancellation: visible at `(valid_epoch >= 8, observed_tx >= 1)`
    assert!(!table.is_bitemporally_visible_at(50, 8, 0));
    assert!(!table.is_bitemporally_visible_at(50, 7, 2));
    assert!(table.is_bitemporally_visible_at(50, 8, 1));
    assert!(table.is_bitemporally_visible_at(50, 8, 2));
    assert!(table.is_bitemporally_visible_at(50, 12, 2));

    // Cancel at `tx = 3`
    assert_eq!(table.cancel_scheduled_fact(3, 50), Ok(true));
    let r50 = table.row(50).unwrap();
    assert_eq!(r50.valid_from, 8);
    assert_eq!(r50.invalid_at, 8);
    assert_eq!(r50.invalidated_tx_epoch, 3);
    assert_eq!(r50.superseded_by, None);

    // Historical `observed_tx < 3` MUST still see #50 as scheduled for `[8, +inf)`!
    for check_tbl in [
        &table,
        &BiTemporalEpochTable::decode_wire(&table.encode_wire()).unwrap(),
    ] {
        assert!(!check_tbl.is_bitemporally_visible_at(50, 8, 0));
        assert!(!check_tbl.is_bitemporally_visible_at(50, 7, 2));
        assert!(
            check_tbl.is_bitemporally_visible_at(50, 8, 1),
            "tx=1 (<3) historical visibility must survive cancellation & wire roundtrip"
        );
        assert!(
            check_tbl.is_bitemporally_visible_at(50, 8, 2),
            "tx=2 (<3) historical visibility must survive cancellation & wire roundtrip"
        );
        assert!(check_tbl.is_bitemporally_visible_at(50, 12, 2));
        // At or after `tx = 3`, cancellation is known -> invisible!
        assert!(!check_tbl.is_bitemporally_visible_at(50, 8, 3));
        assert!(!check_tbl.is_bitemporally_visible_at(50, 8, 10));
        assert!(!check_tbl.is_active_at(50, 8));
    }

    // Advance past `valid_from = 8` to `tx = 10` and re-verify wire parity
    table.ingest_fact(10, EpochFactInput::new(60)).unwrap();
    let decoded_at_10 = BiTemporalEpochTable::decode_wire(&table.encode_wire()).unwrap();
    assert!(decoded_at_10.is_bitemporally_visible_at(50, 8, 2));
    assert!(!decoded_at_10.is_bitemporally_visible_at(50, 8, 3));
    assert!(!decoded_at_10.is_bitemporally_visible_at(50, 8, 10));
}

#[test]
fn round3_finding_2_capacity_skipped_scheduled_fact_emits_skip_record_without_bogus_muc_receipt() {
    let subj = 0x5150_9999;
    let prop = 3u16;

    let mut table = BiTemporalEpochTable::new();
    let mut s_e5 = EpochFactInput::new(101).with_valid_from(5);
    let mut s_e6 = EpochFactInput::new(102).with_valid_from(6);
    let mut act_e2 = EpochFactInput::new(103);
    for _ in 0..25_000 {
        // All 3 facts assert the exact same compatible value `0x7777` (zero logical contradiction!)
        s_e5 = s_e5.with_key_value(subj, prop, 0x7777);
        s_e6 = s_e6.with_key_value(subj, prop, 0x7777);
        act_e2 = act_e2.with_key_value(subj, prop, 0x7777);
    }
    table.ingest_fact(1, s_e5).unwrap();
    table.ingest_fact(1, s_e6).unwrap();
    table.ingest_fact(2, act_e2).unwrap();

    // Advance to epoch 6 -> #102 is skipped due to 75,000 > 65,536 combined constraints
    table.ingest_fact(6, EpochFactInput::new(200)).unwrap();

    // 1. ZERO bogus logical MUC `InvalidationReceipt`s and `superseded_by == None`!
    assert!(
        table.receipts().is_empty(),
        "capacity skip of satisfiable scheduled fact must NOT emit a logical MUC receipt"
    );
    let r102 = table.row(102).unwrap();
    assert_eq!(r102.valid_from, 6);
    assert_eq!(r102.invalid_at, 6);
    assert_eq!(r102.invalidated_tx_epoch, 6);
    assert_eq!(r102.superseded_by, None);

    // 2. Recorded in `scheduled_activation_skips` AND preserves pre-skip historical tx visibility!
    let expected_skip = ScheduledActivationSkip {
        dense_id: 102,
        epoch: 6,
        reason: ScheduledSkipReason::ComponentTooLarge {
            constraint_count: 75_000,
            max_allowed: MAX_COMPONENT_CONSTRAINTS,
        },
    };
    assert_eq!(table.scheduled_activation_skips(), &[expected_skip]);
    assert_eq!(table.scheduled_skips_for_fact(102), vec![&expected_skip]);
    assert!(table.is_bitemporally_visible_at(102, 6, 2));
    assert!(table.is_bitemporally_visible_at(102, 6, 5));
    assert!(!table.is_bitemporally_visible_at(102, 6, 6));

    // 3. Full wire round-trip preserves `scheduled_activation_skips`, empty `receipts`, and 2D visibility!
    let decoded = BiTemporalEpochTable::decode_wire(&table.encode_wire()).unwrap();
    assert_eq!(decoded, table);
    assert!(decoded.receipts().is_empty());
    assert_eq!(decoded.scheduled_activation_skips(), &[expected_skip]);
    assert!(decoded.is_bitemporally_visible_at(102, 6, 2));
    assert!(!decoded.is_bitemporally_visible_at(102, 6, 6));

    // 4. Contrast: a genuinely self-contradictory scheduled fact DOES emit a real MUC receipt
    //    and ZERO `ScheduledActivationSkip` entries!
    let mut mut_decoded = decoded;
    mut_decoded
        .ingest_fact(
            6,
            EpochFactInput::new(300)
                .with_valid_from(7)
                .with_polarity(0x9090, 1, true)
                .with_polarity(0x9090, 1, false),
        )
        .unwrap();
    mut_decoded
        .ingest_fact(7, EpochFactInput::new(301))
        .unwrap();
    assert_eq!(mut_decoded.scheduled_activation_skips(), &[expected_skip]);
    assert_eq!(
        mut_decoded.receipts(),
        &[InvalidationReceipt {
            victim_id: 300,
            killer_id: 300,
            epoch: 7,
            muc_fact_ids: vec![300],
        }]
    );
    assert_eq!(mut_decoded.row(300).unwrap().superseded_by, Some(300));
    assert!(mut_decoded.is_bitemporally_visible_at(300, 7, 6));
    assert!(!mut_decoded.is_bitemporally_visible_at(300, 7, 7));
}
